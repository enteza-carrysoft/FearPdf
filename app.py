#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Extrae un listado FEAR desde un PDF con formato irregular y genera CSV/XLSX.

- Parser basado en PyMuPDF (fitz) por su mejor preservación de líneas.
- Reconstruye códigos FEAR partidos en varias líneas (p.ej., '...-DPSIII-' + 'L1').
- Quita encabezados, líneas en blanco y duplicados del importe.
- Normaliza importes (coma decimal -> punto).

Uso:
    python app.py --pdf "FEAR AGOSTO 25_DOC.pdf" --out "FEAR_AGOSTO_25_limpio"

Salidas:
    FEAR_AGOSTO_25_limpio.csv
    FEAR_AGOSTO_25_limpio.xlsx
"""

import re
import argparse
from pathlib import Path
from typing import List, Dict, Optional

import fitz  # PyMuPDF
import pandas as pd
import numpy as np


HEADERS = {
    "Listado de Valores",
    "Periodo",
    "Clave Obj.",
    "Contribuyente",
    "Padron",
    "Direccion",
    "Estado",
    "Pendiente",
    "Num Fijo",
}


# --------- Detectores de patrón por línea ---------
def is_int(s: str) -> bool:
    return re.fullmatch(r"\d{1,4}", s) is not None


def is_cif_line(s: str) -> bool:
    # Ej: "P4109000B - AYUNTAMIENTO DE SAUCEJO, EL"
    return re.fullmatch(r"P\d{7}[A-Z]\s*-\s*.+", s) is not None


def is_periodo(s: str) -> bool:
    return re.fullmatch(r"\d{4}/\d+", s) is not None


def is_codigo(s: str) -> bool:
    # El código siempre contiene 'FEAR' y empieza por un CIF
    return s.startswith("P") and "FEAR" in s


def is_pendiente_marker(s: str) -> bool:
    return "Pendiente - Imp.Prin.:" in s


def is_importe(s: str) -> bool:
    # 1.234,56 o 123,45
    return re.fullmatch(r"\d{1,3}(?:\.\d{3})*,\d{2}", s) is not None


def is_codigo_continuacion(s: str) -> bool:
    # Continuaciones posibles del código: "DPSIII-" "L1" "L1.2" etc.
    return (
        re.fullmatch(r"DPS[IVX]+-?", s) is not None
        or re.fullmatch(r"L\d(\.\d+)?", s) is not None
        or re.fullmatch(r"[A-Z]+L\d(\.\d+)?", s) is not None
    )


def to_float(s: Optional[str]) -> float:
    if not isinstance(s, str):
        return np.nan
    try:
        return float(s.replace(".", "").replace(",", "."))
    except Exception:
        return np.nan


# --------- Parser principal ---------
def parse_pdf(pdf_path: Path) -> pd.DataFrame:
    if not pdf_path.exists():
        raise FileNotFoundError(f"No existe el PDF: {pdf_path}")

    # Extraer todas las líneas de texto
    doc = fitz.open(pdf_path.as_posix())
    lines: List[str] = []
    for page in doc:
        for ln in page.get_text("text").splitlines():
            ln = (ln or "").strip()
            if ln:
                lines.append(ln)
    doc.close()

    # Quitar encabezados repetidos
    lines = [ln for ln in lines if ln not in HEADERS]

    # Recorrer secuencialmente
    records: List[Dict] = []
    i, n = 0, len(lines)
    while i < n:
        if not is_int(lines[i]):
            i += 1
            continue

        num = lines[i].strip()
        i += 1

        # Literal "PRESTAMOS FEAR DIPUTACION..."
        if i < n and lines[i].startswith("PRESTAMOS FEAR DIPUTACION"):
            i += 1

        # CIF - Entidad
        cif, entidad = None, None
        if i < n and is_cif_line(lines[i]):
            parts = lines[i].split(" - ", 1)
            cif = parts[0].strip()
            entidad = parts[1].strip()
            i += 1

        # Periodo
        periodo = None
        if i < n and is_periodo(lines[i]):
            periodo = lines[i].strip()
            i += 1

        # Código FEAR (puede tener continuaciones)
        codigo = None
        if i < n and is_codigo(lines[i]):
            codigo = lines[i].strip()
            i += 1
            # Unir posibles continuaciones (DPSIII-, L1, L1.2, etc.)
            while i < n and is_codigo_continuacion(lines[i]):
                seg = lines[i].strip()
                if codigo.endswith("-") or seg.startswith("-"):
                    codigo += seg
                else:
                    codigo += "-" + seg
                i += 1

        # Dirección: desde aquí hasta que aparezca el marcador "Pendiente - Imp.Prin.:"
        direccion_parts: List[str] = []
        while i < n and not is_pendiente_marker(lines[i]):
            direccion_parts.append(lines[i].strip())
            i += 1
        direccion = " ".join(direccion_parts).strip(" ,")

        # Buscar el importe: puede venir en la(s) siguiente(s) línea(s)
        importe_raw = None
        if i < n and is_pendiente_marker(lines[i]):
            i += 1
            # Saltar posibles líneas no numéricas (algunos PDFs traen "..." o espacios)
            while i < n and not is_importe(lines[i]):
                i += 1
            if i < n and is_importe(lines[i]):
                importe_raw = lines[i].strip()
                i += 1
                # A veces repiten el importe en la línea siguiente -> saltarlo si está repetido
                if i < n and is_importe(lines[i]):
                    i += 1

        records.append(
            {
                "num": num,
                "periodo": periodo,
                "cif": cif,
                "contribuyente": entidad,
                "codigo_fear": codigo,
                "direccion": direccion,
                "estado": "Pendiente - Imp.Prin.",
                "importe_raw": importe_raw,
            }
        )

    df = pd.DataFrame(records)

    # Normalización de campos
    for col in ("contribuyente", "direccion", "codigo_fear"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip(" ,")

    # Importe numérico
    if "importe_raw" in df.columns:
        df["importe"] = df["importe_raw"].apply(to_float)

    # Orden de columnas
    cols = [
        "num",
        "periodo",
        "cif",
        "contribuyente",
        "codigo_fear",
        "direccion",
        "estado",
        "importe_raw",
        "importe",
    ]
    df = df.reindex(columns=cols)

    # Eliminar filas totalmente vacías (por si algún bloque no casó)
    df = df.dropna(how="all")

    return df


def main():
    parser = argparse.ArgumentParser(description="Convierte PDF FEAR a CSV/XLSX limpio.")
    parser.add_argument("--pdf", required=True, help="Ruta del PDF de entrada.")
    parser.add_argument(
        "--out",
        default="FEAR_AGOSTO_25_limpio",
        help="Prefijo de salida (sin extensión).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    out_prefix = Path(args.out)

    print(f"[i] Leyendo PDF: {pdf_path}")
    df = parse_pdf(pdf_path)
    print(f"[i] Registros detectados: {len(df)}")

    csv_path = out_prefix.with_suffix(".csv")
    xlsx_path = out_prefix.with_suffix(".xlsx")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    df.to_excel(xlsx_path, index=False)

    print(f"[✓] CSV:  {csv_path}")
    print(f"[✓] XLSX: {xlsx_path}")


if __name__ == "__main__":
    main()
