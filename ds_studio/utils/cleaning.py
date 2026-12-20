"""Data cleaning operations. Every operation returns (new_df, message) and never mutates its input."""
import numpy as np
import pandas as pd

from .data_loader import column_groups


# ------------------------------------------------------------------ inspection
def outlier_bounds(s, method="iqr", thr=None):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) < 4:
        return None
    if method == "zscore":
        thr = thr or 3.0
        sd = s.std()
        if not sd or np.isnan(sd):
            return None
        return s.mean() - thr * sd, s.mean() + thr * sd
    thr = thr or 1.5
    q1, q3 = s.quantile(.25), s.quantile(.75)
    i = q3 - q1
    if i == 0:
        return None
    return q1 - thr * i, q3 + thr * i


def detect_outliers(df, cols=None, method="iqr", thr=None):
    cols = cols or column_groups(df)["numeric"]
    rows = []
    for c in cols:
        b = outlier_bounds(df[c], method, thr)
        n = 0
        if b:
            s = df[c]
            n = int(((s < b[0]) | (s > b[1])).sum())
        rows.append({"column": c, "lower": None if not b else round(b[0], 4), "upper": None if not b else round(b[1], 4),
                     "outliers": n, "outliers_%": round(100 * n / max(df[c].notna().sum(), 1), 2)})
    return pd.DataFrame(rows)


def missing_summary(df):
    m = df.isna().sum()
    m = m[m > 0]
    return pd.DataFrame({"column": m.index, "missing": m.values,
                         "missing_%": (100 * m.values / max(len(df), 1)).round(2),
                         "dtype": [str(df[c].dtype) for c in m.index]}).reset_index(drop=True)


def quality_snapshot(df):
    out = int(detect_outliers(df)["outliers"].sum()) if column_groups(df)["numeric"] else 0
    return {"rows": len(df), "columns": df.shape[1], "missing_cells": int(df.isna().sum().sum()),
            "duplicates": int(df.duplicated().sum()), "outliers_iqr": out,
            "constant_columns": int((df.nunique(dropna=True) <= 1).sum())}


def quality_score(df):
    """0-100 score: penalises missing cells, duplicates, outliers and constant columns."""
    if df.empty:
        return 0
    s = quality_snapshot(df)
    miss = s["missing_cells"] / max(df.size, 1)
    dup = s["duplicates"] / max(len(df), 1)
    nn = max(len(df) * max(len(column_groups(df)["numeric"]), 1), 1)
    out = s["outliers_iqr"] / nn
    const = s["constant_columns"] / max(df.shape[1], 1)
    return round(max(0, 100 - 100 * (1.0 * miss + 1.0 * dup + 0.5 * out + 0.5 * const)), 1)


def find_inconsistencies(df):
    """Detect suspicious values without assuming column names."""
    rows = []
    for c in df.select_dtypes(include=["object", "string"]).columns:
        s = df[c].dropna().astype(str)
        if s.empty:
            continue
        if (s != s.str.strip()).any():
            rows.append((c, "Leading/trailing whitespace", int((s != s.str.strip()).sum())))
        norm = s.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
        groups = s.groupby(norm).nunique()
        bad = groups[groups > 1]
        if len(bad):
            rows.append((c, "Same value written in different case/spacing", int(bad.sum())))
        num = pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
        share = num.notna().mean()
        if 0.8 <= share < 1:
            rows.append((c, "Mostly numeric text with non-numeric entries", int(num.isna().sum())))
        elif share == 1 and s.nunique() > 10:
            rows.append((c, "Numbers stored as text (convert to numeric)", len(s)))
        if s.str.lower().isin(["n/a", "na", "null", "none", "unknown", "?", "-", "missing", ""]).any():
            rows.append((c, "Placeholder for missing (N/A, ?, unknown ...)", int(s.str.lower().isin(["n/a", "na", "null", "none", "unknown", "?", "-", "missing", ""]).sum())))
    for c in column_groups(df)["numeric"]:
        s = df[c].dropna()
        if len(s) > 10 and (s < 0).any() and (s >= 0).mean() > .97 and s.nunique() > 5:
            rows.append((c, "A few negative values in an otherwise non-negative column", int((s < 0).sum())))
        if np.isinf(s).any():
            rows.append((c, "Infinite values", int(np.isinf(s).sum())))
    return pd.DataFrame(rows, columns=["column", "issue", "affected"])


def impact(old, new):
    """Rows/cols/missing/duplicates before -> after (used for the preview before applying)."""
    a, b = quality_snapshot(old), quality_snapshot(new)
    return pd.DataFrame({"before": a, "after": b}).assign(change=lambda d: d["after"] - d["before"])


# ------------------------------------------------------------------ operations
def handle_missing(df, strategy, cols, const=None):
    new = df.copy()
    cols = [c for c in cols if c in new.columns]
    if not cols:
        return new, "No columns selected."
    before = int(new[cols].isna().sum().sum())
    if strategy == "drop_rows":
        new = new.dropna(subset=cols)
    elif strategy == "drop_columns":
        new = new.drop(columns=cols)
    else:
        for c in cols:
            s = new[c]
            num = pd.api.types.is_numeric_dtype(s)
            if strategy in ("mean", "median"):
                if not num:
                    continue
                v = s.mean() if strategy == "mean" else s.median()
                new[c] = s.fillna(v)
            elif strategy == "mode":
                m = s.mode(dropna=True)
                if len(m):
                    new[c] = s.fillna(m.iloc[0])
            elif strategy == "constant":
                v = const
                if num:
                    try:
                        v = float(const)
                    except (TypeError, ValueError):
                        continue
                new[c] = s.fillna(v)
            elif strategy == "ffill":
                new[c] = s.ffill()
            elif strategy == "bfill":
                new[c] = s.bfill()
    new = new.reset_index(drop=True)
    after = int(new[[c for c in cols if c in new.columns]].isna().sum().sum())
    return new, f"Missing values ({strategy}) on {len(cols)} column(s): {before - after} cell(s) filled/removed, {len(df) - len(new)} row(s) dropped."


def drop_duplicates(df, subset=None, keep="first"):
    new = df.drop_duplicates(subset=subset or None, keep=keep).reset_index(drop=True)
    return new, f"Removed {len(df) - len(new)} duplicate row(s)."


def handle_outliers(df, cols, method="iqr", thr=None, action="cap"):
    new = df.copy()
    touched = 0
    for c in cols:
        b = outlier_bounds(new[c], method, thr)
        if not b:
            continue
        mask = (new[c] < b[0]) | (new[c] > b[1])
        touched += int(mask.sum())
        if action == "cap":
            new[c] = new[c].clip(b[0], b[1])
    if action == "remove":
        keep = pd.Series(True, index=new.index)
        for c in cols:
            b = outlier_bounds(df[c], method, thr)
            if b:
                keep &= ~((df[c] < b[0]) | (df[c] > b[1]))
        new = new[keep].reset_index(drop=True)
    return new, f"Outliers ({method}, {action}) on {len(cols)} column(s): {touched} value(s) affected, {len(df) - len(new)} row(s) removed."


def convert_type(df, col, target):
    new = df.copy()
    s = new[col]
    try:
        if target == "numeric":
            conv = pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")
            conv[s.isna()] = np.nan
        elif target == "datetime":
            conv = pd.to_datetime(s, errors="coerce")
        elif target == "category":
            conv = s.astype("category")
        elif target == "text":
            conv = s.astype("object").where(s.isna(), s.astype(str))
        elif target == "boolean":
            conv = s.astype(str).str.lower().map({"true": True, "yes": True, "1": True, "y": True,
                                                  "false": False, "no": False, "0": False, "n": False})
        else:
            raise ValueError(target)
    except Exception as e:
        return df, f"Conversion failed: {e}"
    lost = int(conv.isna().sum() - s.isna().sum())
    new[col] = conv
    return new, f"Converted '{col}' to {target}" + (f" ({lost} value(s) could not be converted and became missing)." if lost > 0 else ".")


def standardize_text(df, cols, strip=True, case="lower", placeholders=True):
    new = df.copy()
    ph = {"n/a", "na", "null", "none", "unknown", "?", "-", "missing", ""}
    for c in cols:
        s = new[c]
        mask = s.notna()
        t = s.astype(str)
        if strip:
            t = t.str.strip().str.replace(r"\s+", " ", regex=True)
        if case == "lower":
            t = t.str.lower()
        elif case == "upper":
            t = t.str.upper()
        elif case == "title":
            t = t.str.title()
        out = t.where(mask)
        if placeholders:
            out = out.mask(out.str.lower().isin(ph))
        new[c] = out
    return new, f"Standardised text in {len(cols)} column(s) (strip={strip}, case={case}, placeholders->missing={placeholders})."


def replace_values(df, col, old, new_value):
    new = df.copy()
    n = int((new[col].astype(str) == str(old)).sum())
    new[col] = new[col].where(new[col].astype(str) != str(old), new_value)
    return new, f"Replaced {n} occurrence(s) of '{old}' by '{new_value}' in '{col}'."


def drop_columns(df, cols):
    return df.drop(columns=cols), f"Dropped column(s): {', '.join(cols)}."


def suggest_missing(df):
    rows = []
    for c in df.columns[df.isna().any()]:
        s = df[c]
        pct = 100 * s.isna().mean()
        if pct > 50:
            strat, why = "drop_columns", f"{pct:.0f}% missing: too little information to impute reliably"
        elif pd.api.types.is_numeric_dtype(s):
            skew = abs(s.skew()) if s.notna().sum() > 2 else 0
            strat, why = ("median", "skewed distribution: the median is robust") if skew > 1 else ("mean", "roughly symmetric: the mean keeps the distribution centre")
        elif pd.api.types.is_datetime64_any_dtype(s):
            strat, why = "ffill", "datetime: carry the previous value forward"
        else:
            strat, why = "mode", "categorical: most frequent value"
        rows.append({"column": c, "missing_%": round(pct, 2), "suggested": strat, "why": why})
    return pd.DataFrame(rows, columns=["column", "missing_%", "suggested", "why"])
