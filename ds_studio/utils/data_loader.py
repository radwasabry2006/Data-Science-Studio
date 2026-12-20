"""Dataset loading and basic profiling (dataset independent)."""
import io
import os
import re
import warnings

import pandas as pd

SUPPORTED = (".csv", ".txt", ".tsv", ".xlsx", ".xls")


def _name(f):
    return getattr(f, "name", None) or os.path.basename(str(f))


def _read_bytes(f):
    if isinstance(f, (str, os.PathLike)):
        with open(f, "rb") as h:
            return h.read()
    f.seek(0)
    data = f.read()
    f.seek(0)
    return data


def list_sheets(f):
    """Return the sheet names of an Excel file, or [] for text files."""
    if not _name(f).lower().endswith((".xlsx", ".xls")):
        return []
    try:
        return pd.ExcelFile(io.BytesIO(_read_bytes(f))).sheet_names
    except Exception as e:
        raise ValueError(f"Not a valid Excel file: {e}")


def _clean_columns(df):
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        c = re.sub(r"\s+", " ", str(c)).strip() or f"column_{i}"
        if c.lower().startswith("unnamed:"):
            c = f"column_{i}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        cols.append(c)
    df.columns = cols
    return df


def _parse_dates(df):
    """Convert text columns that are (almost) entirely dates into datetime."""
    for c in df.select_dtypes(include=["object", "string"]).columns:
        s = df[c].dropna().astype(str)
        if len(s) == 0 or s.str.len().max() > 40 or s.str.len().min() < 6:
            continue
        if not s.str.contains(r"[-/.:]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", case=False, regex=True).mean() > .9:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(df[c], errors="coerce")
        if parsed.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().sum() > 0:
            df[c] = parsed
    return df


def load_file(f, sheet=0):
    """Load CSV/TXT/TSV/Excel. Returns (DataFrame, name). Raises ValueError with a readable message."""
    name = _name(f)
    low = name.lower()
    if not low.endswith(SUPPORTED):
        raise ValueError(f"Unsupported file type '{os.path.splitext(name)[1]}'. Use CSV or Excel.")
    data = _read_bytes(f)
    if not data or not data.strip():
        raise ValueError("The file is empty.")
    try:
        if low.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet)
        else:
            df = None
            for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise ValueError("Could not decode the text file.")
    except pd.errors.EmptyDataError:
        raise ValueError("The file has no readable table.")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not parse the file: {e}")
    df = df.dropna(how="all").dropna(axis=1, how="all") if len(df) else df
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ValueError("The file contains no data rows.")
    df = _parse_dates(_clean_columns(df)).reset_index(drop=True)
    return df, os.path.splitext(name)[0]


def column_groups(df):
    dt = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    num = [c for c in df.select_dtypes(include="number").columns if c not in dt]
    boolc = df.select_dtypes(include="bool").columns.tolist()
    cat = [c for c in df.columns if c not in num and c not in dt]
    return {"numeric": num, "categorical": cat, "datetime": dt, "bool": boolc}


def column_info(df):
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append({"column": c, "dtype": str(s.dtype), "non_null": int(s.notna().sum()),
                     "missing": int(s.isna().sum()), "missing_%": round(100 * s.isna().mean(), 2),
                     "unique": int(s.nunique(dropna=True)),
                     "example": str(s.dropna().iloc[0])[:40] if s.notna().any() else ""})
    return pd.DataFrame(rows)


def dataset_overview(df):
    g = column_groups(df)
    miss = int(df.isna().sum().sum())
    return {"rows": len(df), "columns": df.shape[1], "numeric_cols": len(g["numeric"]),
            "categorical_cols": len(g["categorical"]), "datetime_cols": len(g["datetime"]),
            "missing_cells": miss, "missing_pct": round(100 * miss / max(df.size, 1), 2),
            "duplicates": int(df.duplicated().sum()),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 3)}


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(sheets):
    """sheets: DataFrame or {sheet_name: DataFrame}."""
    if isinstance(sheets, pd.DataFrame):
        sheets = {"Data": sheets}
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for n, d in sheets.items():
            d = d.copy()
            for c in d.select_dtypes(include=["datetimetz"]).columns:
                d[c] = d[c].dt.tz_localize(None)
            d.to_excel(w, sheet_name=str(n)[:31], index=not isinstance(d.index, pd.RangeIndex))
    return buf.getvalue()
