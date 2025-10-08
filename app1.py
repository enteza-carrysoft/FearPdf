# streamlit_app.py
# -*- coding: utf-8 -*-
import re
from io import BytesIO
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st
import fitz  # PyMuPDF

st.set_page_config(page_title="FEAR PDF → Tabla limpia", layout="wide")

HEADERS = {
    "Listado de Valores", "Periodo", "Clave Obj.", "Contribuyente",
    "Padron", "Direccion", "Estado", "Pendiente", "Num Fijo",
}

# ---------- Detectores ----------
def is_int(s: str) -> bool:
    return re.fullmatch(r"\d{1,4}", s) is not None

def is_cif_line(s: str) -> bool:
    return re.fullmatch(r"P\d{7}[A-Z]\s*-\s*.+", s) is not None

def is_periodo(s: str) -> bool:
    return re.fullmatch(r"\d{4}/\d+", s) is not None

def is_codigo(s: str) -> bool:
    return s.startswith("P") and "FEAR" in s

def is_pendiente_marker(s: str) -> bool:
    return "Pendiente - Imp.Prin.:" in s

def is_importe(s: str) -> bool:
    return re.fullmatch(r"\d{1,3}(?:\.\d{3})*,\d{2}", s) is not None

def is_codigo_continuacion(s: str) -> bool:
    return (
        re.fullmatch(r"DPS[IVX]+-?", s) is not None
        or re.fullmatch(r"L\d(\.\d+)?", s) is not None
        or re.fullmatch(r"[A-Z]+L\d(\.\d+)?", s) is not None
    )

def to_float(s: Optional[str]) -> Optional[float]:
    """Convierte '1.234,56' → 1234.56 con 2 decimales."""
    if not isinstance(s, str):
        return np.nan
    try:
        s = s.replace(".", "").replace(",", ".")
        return round(float(s), 2)
    except Exception:
        return np.nan

# ---------- Derivados de codigo_fear ----------
def normaliza_codigo(c: Optional[str]) -> Optional[str]:
    if not isinstance(c, str):
        return None
    c = re.sub(r"\s*-\s*", "-", c.strip())
    c = re.sub(r"\s+", " ", c)
    return c

def extrae_anualidad(c: Optional[str]) -> Optional[str]:
    if not isinstance(c, str):
        return None
    m = re.search(r"^[^-]+-(\d{4})-", c)
    return m.group(1) if m else None

def extrae_fear(c: Optional[str]) -> Optional[str]:
    if not isinstance(c, str):
        return None
    m = re.search(r"^[^-]+-\d{4}-([A-Z0-9\- ]+)", c)
    if not m:
        return None
    tail = m.group(1)
    tail = tail.split(".", 1)[0]
    tail = re.sub(r"\s*-\s*", "-", tail).strip("- ").strip()
    return tail or None

def recorta_al_punto(c: Optional[str]) -> Optional[str]:
    if not isinstance(c, str):
        return None
    base = c.split(".", 1)[0]
    base = re.sub(r"\s*-\s*", "-", base).strip("- ").strip()
    return base or None

# ---------- Parser principal ----------
def parse_pdf_bytes(pdf_bytes: bytes) -> pd.DataFrame:
    """
    Abre el PDF desde bytes, IGNORA la primera página y parsea el resto.
    Reconstruye 'contribuyente' si se parte en varias líneas.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        lines: List[str] = []
        for page_index in range(1, doc.page_count):  # Ignorar la primera página
            page = doc.load_page(page_index)
            for ln in page.get_text("text").splitlines():
                ln = (ln or "").strip()
                if ln:
                    lines.append(ln)
    finally:
        doc.close()

    # Quitar encabezados
    lines = [ln for ln in lines if ln not in HEADERS]

    records: List[Dict] = []
    i, n = 0, len(lines)

    while i < n:
        if not is_int(lines[i]):
            i += 1
            continue

        i += 1  # saltamos el número

        # Literal "PRESTAMOS FEAR DIPUTACION..."
        if i < n and lines[i].startswith("PRESTAMOS FEAR DIPUTACION"):
            i += 1

        # CIF - Contribuyente (puede estar dividido)
        cif, entidad = None, None
        if i < n and is_cif_line(lines[i]):
            parts = lines[i].split(" - ", 1)
            cif = parts[0].strip()
            entidad_parts = [parts[1].strip()]
            i += 1
            # concatenar si sigue en varias líneas
            while i < n and not is_periodo(lines[i]) and not is_codigo(lines[i]) and not is_pendiente_marker(lines[i]) and not is_int(lines[i]):
                entidad_parts.append(lines[i].strip())
                i += 1
            entidad = re.sub(r"\s+", " ", " ".join(entidad_parts)).strip(" ,")

        # Periodo (para avanzar)
        if i < n and is_periodo(lines[i]):
            i += 1

        # Código FEAR (posiblemente multilínea)
        codigo = None
        if i < n and is_codigo(lines[i]):
            codigo = lines[i].strip()
            i += 1
            while i < n and is_codigo_continuacion(lines[i]):
                seg = lines[i].strip()
                if codigo.endswith("-") or seg.startswith("-"):
                    codigo += seg
                else:
                    codigo += "-" + seg
                i += 1

        # Saltar dirección hasta “Pendiente - Imp.Prin.:”
        while i < n and not is_pendiente_marker(lines[i]):
            if is_int(lines[i]):  # evitar consumir nuevo registro
                break
            i += 1

        # Importe
        importe_raw = None
        if i < n and is_pendiente_marker(lines[i]):
            i += 1
            while i < n and not is_importe(lines[i]):
                i += 1
            if i < n and is_importe(lines[i]):
                importe_raw = lines[i].strip()
                i += 1
                if i < n and is_importe(lines[i]):  # duplicado
                    i += 1

        records.append(
            {
                "cif": cif,
                "contribuyente": entidad,
                "codigo_fear": codigo,
                "importe": to_float(importe_raw),  # ✅ ya convertido a float con 2 decimales
            }
        )

    df = pd.DataFrame(records)

    # Normalizaciones y derivados
    df["codigo_fear"] = df["codigo_fear"].apply(normaliza_codigo).apply(recorta_al_punto)
    df["anualidad"] = df["codigo_fear"].apply(extrae_anualidad)
    df["fear"] = df["codigo_fear"].apply(extrae_fear)

    # Ordenar por anualidad y contribuyente
    df = df.sort_values(by=["anualidad", "contribuyente"], kind="stable").reset_index(drop=True)

    # Columnas finales
    df = df[["anualidad", "contribuyente", "cif", "codigo_fear", "fear", "importe"]]

    return df

# ---------- UI ----------
st.title("FEAR PDF ➜ Tabla (importe numérico)")
st.caption("Ignora la primera página. Reconstruye 'contribuyente' multilínea y convierte 'importe' a número (2 decimales).")

uploaded = st.file_uploader("PDF de entrada", type=["pdf"])

if uploaded:
    with st.spinner("Procesando..."):
        df = parse_pdf_bytes(uploaded.read())

    st.success(f"Registros detectados: {len(df)}")
    st.dataframe(df, use_container_width=True, height=500)

    # Descarga CSV
    csv_bytes = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button("⬇️ Descargar CSV", data=csv_bytes, file_name="FEAR_tabla.csv", mime="text/csv")

    # Descarga Excel
    xlsx_io = BytesIO()
    with pd.ExcelWriter(xlsx_io, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="FEAR")
    xlsx_io.seek(0)
    st.download_button(
        "⬇️ Descargar Excel (XLSX)",
        data=xlsx_io,
        file_name="FEAR_tabla.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    with st.expander("📋 Especificación aplicada"):
        st.markdown("""
- **Importe:** convertido a número flotante con 2 decimales.
- **Columnas finales:** `anualidad`, `contribuyente`, `cif`, `codigo_fear`, `fear`, `importe`.
- **Ordenación:** `anualidad` → `contribuyente`.
""")
else:
    st.info("Sube un PDF para comenzar.")
