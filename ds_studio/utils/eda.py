"""Exploratory analysis helpers with plain-language interpretation."""
import numpy as np
import pandas as pd
from scipy import stats

from .data_loader import column_groups
from .cleaning import outlier_bounds


def numeric_describe(df):
    num = column_groups(df)["numeric"]
    if not num:
        return pd.DataFrame()
    d = df[num].agg(["count", "mean", "median", "std", "min", "max"]).T
    d["mode"] = [df[c].mode().iloc[0] if df[c].notna().any() else np.nan for c in num]
    d["q1"], d["q3"] = df[num].quantile(.25), df[num].quantile(.75)
    d["skew"] = df[num].skew()
    d["kurtosis"] = df[num].kurt()
    return d[["count", "mean", "median", "mode", "std", "min", "q1", "q3", "max", "skew", "kurtosis"]].round(4)


def categorical_describe(df):
    cat = column_groups(df)["categorical"]
    rows = []
    for c in cat:
        s = df[c].dropna()
        vc = s.astype(str).value_counts()
        rows.append({"column": c, "unique": int(s.nunique()), "top": vc.index[0] if len(vc) else "",
                     "top_freq": int(vc.iloc[0]) if len(vc) else 0,
                     "top_%": round(100 * vc.iloc[0] / max(len(s), 1), 2) if len(vc) else 0})
    return pd.DataFrame(rows)


def interpret_skew(sk):
    if abs(sk) < .5:
        return "approximately symmetric"
    side = "right (a few unusually large values)" if sk > 0 else "left (a few unusually small values)"
    return ("moderately" if abs(sk) < 1 else "strongly") + f" skewed to the {side}"


def describe_column(df, col):
    """One-paragraph interpretation of a single column (univariate)."""
    s = df[col].dropna()
    if s.empty:
        return "The column has no values."
    if pd.api.types.is_numeric_dtype(s):
        txt = (f"`{col}` ranges from {s.min():.4g} to {s.max():.4g} (mean {s.mean():.4g}, median {s.median():.4g}); "
               f"the distribution is {interpret_skew(s.skew())}.")
        b = outlier_bounds(s)
        if b:
            n = int(((s < b[0]) | (s > b[1])).sum())
            if n:
                txt += f" {n} value(s) ({100 * n / len(s):.1f}%) fall outside the IQR fences and may distort the mean."
        return txt
    vc = s.astype(str).value_counts(normalize=True)
    txt = f"`{col}` has {s.nunique()} distinct values; the most frequent is '{vc.index[0]}' ({100 * vc.iloc[0]:.1f}%)."
    if len(vc) > 1 and vc.iloc[0] > .8:
        txt += " The column is dominated by one category."
    return txt


def correlation_matrix(df, method="pearson", cols=None):
    cols = cols or column_groups(df)["numeric"]
    cols = [c for c in cols if df[c].nunique() > 1]
    if len(cols) < 2:
        return pd.DataFrame()
    return df[cols].corr(method=method)


def top_correlations(df, method="pearson", n=10):
    cm = correlation_matrix(df, method)
    if cm.empty:
        return pd.DataFrame(columns=["feature_1", "feature_2", "correlation", "strength"])
    iu = np.triu_indices_from(cm, 1)
    out = pd.DataFrame({"feature_1": cm.index[iu[0]], "feature_2": cm.columns[iu[1]], "correlation": cm.values[iu]})
    out["abs"] = out["correlation"].abs()
    out = out.sort_values("abs", ascending=False).head(n).drop(columns="abs")
    out["strength"] = out["correlation"].abs().map(lambda r: "very strong" if r >= .8 else "strong" if r >= .6 else "moderate" if r >= .4 else "weak")
    out["correlation"] = out["correlation"].round(3)
    return out.reset_index(drop=True)


def groupby_agg(df, by, value_cols, aggs):
    if not by or not value_cols or not aggs:
        return pd.DataFrame()
    return df.groupby(by, dropna=False)[value_cols].agg(aggs).round(4).reset_index()


def relationship_test(df, a, b):
    """Pick a suitable test for two columns. Returns (test name, statistic, p-value, interpretation)."""
    d = df[[a, b]].dropna()
    if len(d) < 8:
        return None
    na, nb = pd.api.types.is_numeric_dtype(d[a]), pd.api.types.is_numeric_dtype(d[b])
    try:
        if na and nb:
            r, p = stats.pearsonr(d[a], d[b])
            rho, p2 = stats.spearmanr(d[a], d[b])
            return ("Pearson / Spearman correlation", round(r, 4), p,
                    f"Pearson r = {r:.3f} (p = {p:.3g}), Spearman rho = {rho:.3f}. " + ("The relationship is statistically significant." if p < .05 else "No significant linear relationship."))
        if na != nb:
            num, cat = (a, b) if na else (b, a)
            groups = [g[num].values for _, g in d.groupby(cat) if len(g) > 1]
            if len(groups) < 2 or d[cat].nunique() > 30:
                return None
            f, p = stats.f_oneway(*groups)
            return ("One-way ANOVA", round(f, 4), p,
                    f"Mean of `{num}` {'differs significantly' if p < .05 else 'does not differ significantly'} across `{cat}` groups (F = {f:.2f}, p = {p:.3g}).")
        if d[a].nunique() > 30 or d[b].nunique() > 30:
            return None
        ct = pd.crosstab(d[a], d[b])
        chi, p, _, _ = stats.chi2_contingency(ct)
        n = ct.values.sum()
        v = np.sqrt(chi / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else 0
        return ("Chi-square test of independence", round(chi, 4), p,
                f"The two categorical variables are {'associated' if p < .05 else 'not significantly associated'} (chi2 = {chi:.2f}, p = {p:.3g}, Cramer's V = {v:.2f}).")
    except Exception:
        return None


def normality_table(df, max_n=5000):
    rows = []
    for c in column_groups(df)["numeric"]:
        s = df[c].dropna()
        if len(s) < 8 or s.nunique() < 3:
            continue
        sample = s.sample(min(len(s), max_n), random_state=0)
        w, p = stats.shapiro(sample)
        rows.append({"column": c, "shapiro_W": round(w, 4), "p_value": float(p), "skew": round(s.skew(), 3),
                     "looks_normal": bool(p > .05)})
    return pd.DataFrame(rows)


def outlier_impact(df, cols=None, method="iqr"):
    """Compare mean/median/std with and without outliers."""
    rows = []
    for c in cols or column_groups(df)["numeric"]:
        s = df[c].dropna()
        b = outlier_bounds(s, method)
        if not b:
            continue
        keep = s[(s >= b[0]) & (s <= b[1])]
        n_out = len(s) - len(keep)
        if n_out == 0:
            continue
        rows.append({"column": c, "outliers": n_out, "mean_with": round(s.mean(), 4), "mean_without": round(keep.mean(), 4),
                     "mean_shift_%": round(100 * (s.mean() - keep.mean()) / (abs(keep.mean()) or 1), 2),
                     "std_with": round(s.std(), 4), "std_without": round(keep.std(), 4),
                     "skew_with": round(s.skew(), 3), "skew_without": round(keep.skew(), 3)})
    return pd.DataFrame(rows)


def auto_insights(df):
    out = []
    g = column_groups(df)
    miss = df.isna().mean()
    if miss.max() > .2:
        out.append(f"`{miss.idxmax()}` has {100 * miss.max():.0f}% missing values - consider imputing or dropping it.")
    d = int(df.duplicated().sum())
    if d:
        out.append(f"{d} duplicated row(s) ({100 * d / len(df):.1f}%) found.")
    tc = top_correlations(df, n=1)
    if len(tc):
        r = tc.iloc[0]
        out.append(f"Strongest numeric relationship: `{r.feature_1}` and `{r.feature_2}` (r = {r.correlation}, {r.strength}).")
    if g["numeric"]:
        sk = df[g["numeric"]].skew().abs().dropna()
        if len(sk) and sk.max() > 1.5:
            out.append(f"`{sk.idxmax()}` is strongly skewed (skew = {df[sk.idxmax()].skew():.2f}); a log transform may help.")
    for c in g["categorical"]:
        s = df[c].dropna()
        if len(s) and 1 < s.nunique() <= 30 and s.value_counts(normalize=True).iloc[0] > .8:
            out.append(f"`{c}` is dominated by one category ({100 * s.value_counts(normalize=True).iloc[0]:.0f}%).")
            break
    if not out:
        out.append("No major data-quality problems detected.")
    return out

def analysis_summary_text(df, name="dataset", ml_res=None, cluster=None):
    """Build a standalone plain-text / Markdown summary of EDA, clustering, and ML results."""
    ov = dataset_overview_summary = {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_cells": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }
    lines = [
        f"# Analysis Results Summary: {name}",
        "",
        "## 1. Dataset Overview",
        f"- Dimensions: {ov['rows']:,} rows x {ov['columns']} columns",
        f"- Missing cells: {ov['missing_cells']:,}",
        f"- Duplicate rows: {ov['duplicates']:,}",
        "",
        "## 2. Key EDA Insights",
    ]
    for item in auto_insights(df):
        lines.append(f"- {item}")

    tc = top_correlations(df, n=5)
    if not tc.empty:
        lines.append("\n## 3. Top Correlations")
        for _, r in tc.iterrows():
            lines.append(f"- {r['feature_1']} & {r['feature_2']}: r = {r['correlation']} ({r['strength']})")

    if cluster:
        sil = "n/a" if np.isnan(cluster.get("silhouette", np.nan)) else f"{cluster['silhouette']:.3f}"
        db = "n/a" if np.isnan(cluster.get("davies_bouldin", np.nan)) else f"{cluster['davies_bouldin']:.3f}"
        lines.extend([
            "\n## 4. Clustering Summary",
            f"- Algorithm: {cluster['algo']} | Clusters: {cluster['n_clusters']} | Noise points: {cluster['n_noise']}",
            f"- Silhouette: {sil} | Davies-Bouldin: {db}",
        ])

    if ml_res:
        best = ml_res["table"].iloc[0]
        p = ml_res["primary_metric"]
        lines.extend([
            "\n## 5. Machine Learning Results",
            f"- Problem: {ml_res['problem']} | Target: {ml_res['target']}",
            f"- Best model: {best['Model']} ({p} = {best[p]:.4f})",
        ])
        for line in ml_res["table"][["Rank", "Model", "Type", p, "CV mean"]].head(10).to_string(index=False).splitlines():
            lines.append(f"  {line}")

    return "\n".join(lines)
