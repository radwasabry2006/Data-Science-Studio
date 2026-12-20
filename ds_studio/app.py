"""Data Analysis & Machine Learning Studio  -  Streamlit application.

Run:  streamlit run app.py

The app is dataset independent: no page, chart or model depends on specific column names.
Whenever the data changes (cleaning, feature engineering, undo, reset, new upload) every result that was derived
from the old data (models, feature importance, clustering, PDF) is invalidated and the user is told to retrain.
"""
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import cleaning as C
from utils import eda, ml, viz
from utils.data_loader import (column_groups, column_info, dataset_overview, list_sheets, load_file,
                               to_csv_bytes, to_excel_bytes)
from utils.preprocessing import (DEFAULT_CFG, auto_feature_engineering, describe_cfg, preview_transform,
                                 suggest_exclusions)
from utils.report import ALL_SECTIONS, build_pdf

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(HERE, "sample_data")
MODEL_DIR = os.path.join(HERE, "models")

st.set_page_config(page_title="Data Analysis & ML Studio", page_icon=":bar_chart:", layout="wide")

PAGES = ["Dashboard", "Data Explorer", "Data Cleaning", "Exploratory Analysis", "Visualization",
         "Data Preprocessing", "Machine Learning", "Export & Report"]
SAMPLES = {
    "Iris (classification)": ("sk", "iris"),
    "Wine (classification)": ("sk", "wine"),
    "Breast cancer (classification)": ("sk", "breast_cancer"),
    "Diabetes (regression)": ("sk", "diabetes"),
    "Employee attrition - messy (classification)": ("file", "employee_attrition_sample.csv"),
    "House prices - messy Excel (regression)": ("file", "house_prices_sample.xlsx"),
    "NEW customer churn - unseen (classification)": ("file", "NEW_customer_churn_unseen.csv"),
}


# ============================================================================ state
def init_state():
    defaults = dict(raw_df=None, df=None, name=None, log=[], history=[], q_before=None, fe_created=[],
                    prep_cfg=dict(DEFAULT_CFG), ml=None, importance=None, cluster=None, charts=[], src_key=None,
                    flash=None, warn=None, pdf=None, data_version=0)
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def invalidate_models(reason):
    """Drop every result derived from the old data and tell the user."""
    ss = st.session_state
    had = bool(ss.ml or ss.cluster or ss.importance is not None or ss.get("prep_comp_df") is not None)
    ss.ml = ss.importance = ss.cluster = ss.pdf = None
    ss.pop("prep_comp_df", None)
    ss.data_version += 1
    if had:
        ss.warn = f"{reason} The previous model, feature-importance and clustering results were cleared because they no longer match the data. Please retrain."


def set_dataset(df, name, key=None):
    ss = st.session_state
    ss.raw_df, ss.df, ss.name = df, df.copy(), name
    ss.log, ss.history, ss.fe_created, ss.charts = [], [], [], []
    ss.q_before = C.quality_snapshot(df)
    ss.ml = ss.importance = ss.cluster = ss.pdf = None
    ss.prep_cfg = dict(DEFAULT_CFG)
    ss.src_key = key
    ss.data_version += 1
    ss.warn = None
    ss.pop("prep_comp_df", None)


def commit(new_df, msg):
    """Apply a data-changing operation (undo stack + log + invalidate dependent results)."""
    ss = st.session_state
    ss.history.append(dict(df=ss.df, fe=list(ss.fe_created), log=list(ss.log)))
    ss.history = ss.history[-15:]
    ss.df = new_df
    ss.log.append(msg)
    ss.flash = msg
    invalidate_models("The data changed.")
    st.rerun()


def undo():
    ss = st.session_state
    if ss.history:
        snap = ss.history.pop()
        ss.df, ss.fe_created, ss.log = snap["df"], snap["fe"], snap["log"]
        ss.flash = "Last operation undone."
        invalidate_models("The data was reverted by Undo.")
        st.rerun()


def reset_data():
    ss = st.session_state
    ss.df = ss.raw_df.copy()
    ss.log, ss.history, ss.fe_created = [], [], []
    ss.flash = "Dataset reset to the original upload."
    invalidate_models("The data was reset to the original upload.")
    st.rerun()


def need_data():
    if st.session_state.df is None:
        st.info("Upload a dataset (CSV / Excel) or load a sample from the sidebar to begin.")
        return True
    return False


def show_df(df, height=None, **kw):
    if height:
        kw["height"] = height
    try:
        st.dataframe(df, width="stretch", **kw)
    except Exception:
        st.dataframe(df.astype(str), width="stretch", **kw)


def plot(fig, key=None):
    st.plotly_chart(fig, width="stretch", key=key)


def sample_df(kind, ref):
    if kind == "sk":
        from sklearn import datasets
        return getattr(datasets, f"load_{ref}")(as_frame=True).frame, ref
    path = os.path.join(SAMPLE_DIR, ref)
    return load_file(path)


# ============================================================================ sidebar
def sidebar():
    ss = st.session_state
    st.sidebar.title("Data Analysis & ML Studio")
    up = st.sidebar.file_uploader("Upload dataset (CSV / Excel)", type=["csv", "txt", "tsv", "xlsx", "xls"])
    if up is not None:
        try:
            sheets = list_sheets(up)
            sheet = st.sidebar.selectbox("Excel sheet", sheets) if len(sheets) > 1 else (sheets[0] if sheets else 0)
            key = f"{up.name}-{up.size}-{sheet}"
            if key != ss.src_key:
                df, name = load_file(up, sheet)
                set_dataset(df, name, key)
                st.rerun()
        except Exception as e:
            st.sidebar.error(f"Could not read the file: {e}")
    with st.sidebar.expander("Or load a sample dataset"):
        choice = st.selectbox("Sample", list(SAMPLES), label_visibility="collapsed")
        if st.button("Load sample"):
            try:
                df, name = sample_df(*SAMPLES[choice])
                set_dataset(df, name, f"sample-{choice}")
                st.rerun()
            except Exception as e:
                st.error(f"Could not load the sample: {e}")
    st.sidebar.divider()
    page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
    if ss.df is not None:
        st.sidebar.divider()
        st.sidebar.caption(f"**{ss.name}**  \n{ss.df.shape[0]:,} rows x {ss.df.shape[1]} columns")
        c1, c2 = st.sidebar.columns(2)
        if c1.button("Undo", disabled=not ss.history, width="stretch"):
            undo()
        if c2.button("Reset", width="stretch"):
            reset_data()
    return page


# ============================================================================ dashboard
def page_dashboard():
    ss = st.session_state
    st.title("Dashboard")
    if ss.df is None:
        st.markdown("""
Welcome! This application lets you **explore, clean, visualise and model any tabular dataset** without touching the code.

1. **Upload** a CSV / Excel file in the sidebar (or load a sample).
2. **Data Explorer**: shape, types, statistics, first / last records.
3. **Data Cleaning**: missing values, duplicates, outliers, wrong types, inconsistent text (with a preview before applying).
4. **Exploratory Analysis / Visualization**: statistics, tests and interactive charts with interpretation.
5. **Data Preprocessing**: scaling, encoding, feature selection, feature engineering.
6. **Machine Learning**: individual and **ensemble** models, cross-validation, tuning, comparison, prediction, clustering.
7. **Export & Report**: cleaned data, models, charts and a full **PDF report**.
""")
        return
    df = ss.df
    ov = dataset_overview(df)
    c = st.columns(6)
    c[0].metric("Rows", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Numeric / Categorical", f"{ov['numeric_cols']} / {ov['categorical_cols']}")
    c[3].metric("Missing cells", f"{ov['missing_cells']:,}", f"{ov['missing_pct']}%", delta_color="inverse")
    c[4].metric("Duplicate rows", ov["duplicates"])
    c[5].metric("Data quality score", f"{C.quality_score(df)}/100")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Automatic insights")
        for t in eda.auto_insights(df):
            st.markdown(f"- {t}")
        st.subheader("Preview")
        show_df(df.head(8))
    with right:
        g = column_groups(df)
        types = pd.DataFrame({"type": ["Numeric", "Categorical", "Datetime"],
                              "columns": [len(g["numeric"]), len(g["categorical"]), len(g["datetime"])]})
        plot(px.pie(types[types["columns"] > 0], names="type", values="columns", hole=.45, title="Column types",
                    color_discrete_sequence=viz.PALETTE), key="dash_types")
        m = (100 * df.isna().mean()).sort_values(ascending=False)
        m = m[m > 0].head(10)
        if len(m):
            plot(px.bar(m[::-1], orientation="h", title="Missing values (%)", labels={"value": "% missing", "index": ""},
                        color_discrete_sequence=[viz.PALETTE[1]]).update_layout(showlegend=False, template="plotly_white"),
                 key="dash_missing")
        else:
            st.success("No missing values.")
    st.subheader("Project progress")
    p = st.columns(4)
    p[0].metric("Cleaning steps applied", len(ss.log))
    p[1].metric("Features engineered", len(ss.fe_created))
    p[2].metric("Best model", ss.ml["best_model"] if ss.ml else "not trained")
    p[3].metric("Charts saved for export", len(ss.charts))


# ============================================================================ explorer
def page_explorer():
    st.title("Data Explorer")
    if need_data():
        return
    df = st.session_state.df
    ov = dataset_overview(df)
    st.caption(f"**{ov['rows']:,} rows x {ov['columns']} columns**  |  memory {ov['memory_mb']} MB  |  "
               f"{ov['numeric_cols']} numeric, {ov['categorical_cols']} categorical, {ov['datetime_cols']} datetime")
    t1, t2, t3, t4 = st.tabs(["Preview", "Columns & types", "Descriptive statistics", "Search & filter"])
    with t1:
        n = st.slider("Rows to show", 1, min(100, max(len(df), 2)), min(10, len(df)))
        st.markdown("**First records**")
        show_df(df.head(n))
        st.markdown("**Last records**")
        show_df(df.tail(n))
    with t2:
        show_df(column_info(df))
        g = column_groups(df)
        a, b, c = st.columns(3)
        a.markdown("**Numeric**")
        a.write(", ".join(g["numeric"]) or "-")
        b.markdown("**Categorical**")
        b.write(", ".join(g["categorical"]) or "-")
        c.markdown("**Datetime**")
        c.write(", ".join(g["datetime"]) or "-")
    with t3:
        nd = eda.numeric_describe(df)
        if not nd.empty:
            st.markdown("**Numeric columns** (count, mean, median, mode, std, min, quartiles, max, skewness, kurtosis)")
            show_df(nd)
        cd = eda.categorical_describe(df)
        if not cd.empty:
            st.markdown("**Categorical columns**")
            show_df(cd)
    with t4:
        q = st.text_input("Search text in any column")
        view = df
        if q:
            mask = df.astype(str).apply(lambda s: s.str.contains(q, case=False, na=False, regex=False)).any(axis=1)
            view = df[mask]
        cols = st.multiselect("Columns to display", df.columns.tolist(), default=df.columns.tolist()[:12])
        st.caption(f"{len(view):,} matching rows")
        show_df(view[cols] if cols else view, height=420)


# ============================================================================ cleaning
def apply_block(op, label, key, df):
    """Compute the operation on a copy, show the impact (preview), then let the user apply it."""
    try:
        new, msg = op(df)
    except Exception as e:
        st.error(f"Cannot apply: {e}")
        return
    imp = C.impact(df, new)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.markdown("**Preview of the impact**")
        show_df(imp)
    with c2:
        st.info(msg)
        changed = ~(new.reindex(df.index).eq(df) | (new.reindex(df.index).isna() & df.isna())).all(axis=1) if new.shape == df.shape and len(new) == len(df) else None
        if changed is not None and changed.any():
            st.caption(f"{int(changed.sum())} row(s) would change. Example (before -> after):")
            ex = changed[changed].index[:5]
            show_df(pd.concat([df.loc[ex].add_suffix(" [before]"), new.loc[ex].add_suffix(" [after]")], axis=1).iloc[:, :12])
    if new.equals(df):
        st.caption("Nothing to change with these settings.")
    elif st.button(label, type="primary", key=key):
        commit(new, msg)


def page_cleaning():
    ss = st.session_state
    st.title("Data Cleaning")
    if need_data():
        return
    df = ss.df
    g = column_groups(df)
    tabs = st.tabs(["Quality inspection", "Missing values", "Duplicates", "Outliers", "Types & text", "Columns",
                    "History & comparison"])
    with tabs[0]:
        snap = C.quality_snapshot(df)
        c = st.columns(5)
        c[0].metric("Quality score", f"{C.quality_score(df)}/100")
        c[1].metric("Missing cells", snap["missing_cells"])
        c[2].metric("Duplicate rows", snap["duplicates"])
        c[3].metric("Outliers (IQR)", snap["outliers_iqr"])
        c[4].metric("Rows x cols", f"{snap['rows']} x {snap['columns']}")
        ms = C.missing_summary(df)
        st.markdown("**Missing values**")
        show_df(ms) if len(ms) else st.success("No missing values.")
        st.markdown("**Inconsistent / suspicious values**")
        inc = C.find_inconsistencies(df)
        show_df(inc) if len(inc) else st.success("No inconsistencies detected.")
        if g["numeric"]:
            st.markdown("**Outlier overview**")
            m = st.radio("Detection method", ["iqr", "zscore"], horizontal=True, key="inspect_out",
                         format_func=lambda x: {"iqr": "IQR (1.5 x IQR)", "zscore": "Z-score (|z| > 3)"}[x])
            show_df(C.detect_outliers(df, method=m))
    with tabs[1]:
        ms = C.missing_summary(df)
        if ms.empty:
            st.success("Nothing to do: the dataset has no missing values.")
        else:
            sug = C.suggest_missing(df)
            st.markdown("**Suggested strategy per column (with justification)**")
            show_df(sug)

            def all_sug(d):
                new, msgs = d, []
                for _, r in sug.iterrows():
                    if r["column"] in new.columns:
                        new, m = C.handle_missing(new, r["suggested"], [r["column"]])
                        msgs.append(m)
                return new, "Applied suggested missing-value strategies. " + " ".join(msgs)
            apply_block(all_sug, "Apply all suggestions", "miss_all", df)
            st.divider()
            st.markdown("**Or choose manually**")
            cols = st.multiselect("Columns", ms["column"].tolist(), default=ms["column"].tolist()[:1])
            strat = st.selectbox("Strategy", ["mean", "median", "mode", "constant", "ffill", "bfill", "drop_rows", "drop_columns"],
                                 help="mean/median: numeric only. mode: any type. drop_rows removes incomplete rows.")
            const = st.text_input("Constant value") if strat == "constant" else None
            if cols:
                apply_block(lambda d: C.handle_missing(d, strat, cols, const), "Apply selected strategy", "miss_manual", df)
    with tabs[2]:
        n_dup = int(df.duplicated().sum())
        st.metric("Fully duplicated rows", n_dup)
        subset = st.multiselect("Consider only these columns (empty = all columns)", df.columns.tolist())
        keep = st.radio("Keep", ["first", "last"], horizontal=True)
        dups = df[df.duplicated(subset=subset or None, keep=False)]
        if len(dups):
            show_df(dups.sort_values(by=subset or df.columns.tolist()).head(50))
        apply_block(lambda d: C.drop_duplicates(d, subset, keep), "Remove duplicates", "dup", df)
    with tabs[3]:
        if not g["numeric"]:
            st.info("No numeric columns.")
        else:
            cols = st.multiselect("Numeric columns", g["numeric"], default=g["numeric"][:3], key="out_cols")
            method = st.radio("Method", ["iqr", "zscore"], horizontal=True, key="out_method",
                              format_func=lambda x: {"iqr": "IQR", "zscore": "Z-score"}[x])
            thr = st.number_input("Threshold (IQR multiplier / z limit)", 0.5, 10.0, 1.5 if method == "iqr" else 3.0, 0.1)
            action = st.radio("Action", ["cap", "remove"], horizontal=True,
                              format_func=lambda x: {"cap": "Cap to bounds (winsorise)", "remove": "Remove rows"}[x])
            st.caption("Capping keeps all rows and limits extreme values; removing is appropriate only for clear data-entry errors.")
            if cols:
                show_df(C.detect_outliers(df, cols, method, thr))
                apply_block(lambda d: C.handle_outliers(d, cols, method, thr, action), "Apply outlier treatment", "out", df)
    with tabs[4]:
        st.markdown("**Convert a column's data type**")
        a, b = st.columns(2)
        col = a.selectbox("Column", df.columns.tolist(), key="cv_col")
        tgt = b.selectbox("Convert to", ["numeric", "datetime", "category", "text", "boolean"])
        apply_block(lambda d: C.convert_type(d, col, tgt), "Convert type", "conv", df)
        st.divider()
        st.markdown("**Standardise text** (trim spaces, unify case, turn N/A / ? / unknown into missing)")
        tcols = g["categorical"]
        if tcols:
            sel = st.multiselect("Text columns", tcols, default=[c for c in tcols if c in C.find_inconsistencies(df)["column"].tolist()][:3])
            c1, c2, c3 = st.columns(3)
            strip = c1.checkbox("Trim / collapse spaces", True)
            case = c2.selectbox("Case", ["lower", "upper", "title", "keep"])
            ph = c3.checkbox("Placeholders -> missing", True)
            if sel:
                apply_block(lambda d: C.standardize_text(d, sel, strip, case, ph), "Standardise text", "std", df)
            st.divider()
            st.markdown("**Replace a specific value**")
            r1, r2, r3 = st.columns(3)
            rc = r1.selectbox("Column", tcols, key="rep_col")
            old = r2.text_input("Old value")
            new_v = r3.text_input("New value")
            if old:
                apply_block(lambda d: C.replace_values(d, rc, old, new_v), "Replace value", "rep", df)
        else:
            st.info("No text columns.")
    with tabs[5]:
        cols = st.multiselect("Columns to drop", df.columns.tolist())
        if cols:
            apply_block(lambda d: C.drop_columns(d, cols), "Drop columns", "dropc", df)
    with tabs[6]:
        st.markdown("**Cleaning log**")
        if ss.log:
            for i, m in enumerate(ss.log, 1):
                st.markdown(f"{i}. {m}")
        else:
            st.caption("No operation yet.")
        st.markdown("**Original vs current data quality**")
        now = C.quality_snapshot(df)
        show_df(pd.DataFrame({"original": ss.q_before, "current": now}))
        st.caption("Undo / Reset restore the data and clear any model, importance or clustering result that depended on it.")
        cc = [c for c in df.columns if c in ss.raw_df.columns]
        if cc:
            col = st.selectbox("Compare distribution before vs after", cc, key="cmp_col")
            plot(viz.compare_distributions(ss.raw_df, df, col), key="cmp_fig")


# ============================================================================ EDA
def page_eda():
    st.title("Exploratory Data Analysis")
    if need_data():
        return
    df = st.session_state.df
    g = column_groups(df)
    t = st.tabs(["Univariate", "Bivariate", "Multivariate & correlation", "Group-by & aggregation",
                 "Outliers & distributions", "Insights"])
    with t[0]:
        col = st.selectbox("Column", df.columns.tolist(), key="uni_col")
        st.markdown(eda.describe_column(df, col))
        try:
            if col in g["numeric"]:
                fig, _ = viz.make_chart(df, "Histogram", x=col)
            else:
                fig, _ = viz.make_chart(df, "Count plot", x=col)
            plot(fig, key="uni_fig")
        except Exception as e:
            st.warning(str(e))
        if col in g["numeric"]:
            show_df(eda.numeric_describe(df[[col]]))
        else:
            vc = df[col].astype(str).value_counts().reset_index()
            vc.columns = [col, "frequency"]
            vc["%"] = (100 * vc["frequency"] / vc["frequency"].sum()).round(2)
            show_df(vc.head(30))
    with t[1]:
        if df.shape[1] < 2:
            st.info("Need at least two columns.")
        else:
            a, b = st.columns(2)
            c1 = a.selectbox("Variable 1", df.columns.tolist(), key="bi1")
            c2 = b.selectbox("Variable 2", [c for c in df.columns if c != c1], key="bi2")
            n1, n2 = c1 in g["numeric"], c2 in g["numeric"]
            try:
                if n1 and n2:
                    fig, ins = viz.make_chart(df, "Scatter plot", x=c1, y=c2, trend=True)
                elif n1 != n2:
                    num, cat = (c1, c2) if n1 else (c2, c1)
                    fig, ins = viz.make_chart(df, "Box plot", x=cat, y=num)
                else:
                    ct = pd.crosstab(df[c1].astype(str), df[c2].astype(str))
                    fig = viz._style(px.imshow(ct, text_auto=True, color_continuous_scale="Blues", aspect="auto"), f"{c1} x {c2} (counts)")
                    ins = "Cross-tabulation of the two categorical variables."
                plot(fig, key="bi_fig")
                st.caption(ins)
            except Exception as e:
                st.warning(str(e))
            r = eda.relationship_test(df, c1, c2)
            if r:
                st.markdown(f"**Statistical test - {r[0]}**: {r[3]}")
            else:
                st.caption("No suitable statistical test for this pair (too few rows or too many categories).")
    with t[2]:
        if len(g["numeric"]) < 2:
            st.info("Need at least two numeric columns.")
        else:
            m = st.radio("Method", ["pearson", "spearman", "kendall"], horizontal=True)
            cols = st.multiselect("Columns", g["numeric"], default=g["numeric"][:15], key="corr_cols")
            cm = eda.correlation_matrix(df, m, cols)
            if cm.empty:
                st.warning("Select at least two columns with variation.")
            else:
                plot(viz._style(px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"),
                                f"{m.title()} correlation"), key="corr_fig")
                st.markdown("**Strongest relationships**")
                show_df(eda.top_correlations(df[cols], m, 10))
            st.markdown("**Multivariate view (scatter matrix)**")
            sm = st.multiselect("Columns for the matrix (max 5)", g["numeric"], default=g["numeric"][:4], key="sm_cols", max_selections=5)
            colr = st.selectbox("Colour by", [None] + [c for c in g["categorical"] if df[c].nunique() <= 10], key="sm_col")
            if len(sm) >= 2:
                plot(px.scatter_matrix(df, dimensions=sm, color=colr, color_discrete_sequence=viz.PALETTE).update_layout(template="plotly_white", height=620), key="sm_fig")
    with t[3]:
        by = st.multiselect("Group by", [c for c in df.columns if df[c].nunique() <= 50], key="gb_by")
        vals = st.multiselect("Value columns", [c for c in g["numeric"] if c not in by], key="gb_vals")
        aggs = st.multiselect("Aggregations", ["mean", "median", "sum", "min", "max", "std", "count", "nunique"], default=["mean", "count"])
        if by and vals and aggs:
            res = eda.groupby_agg(df, by, vals, aggs)
            show_df(res)
            if len(by) == 1:
                y = res.columns[1]
                plot(viz._style(px.bar(res, x=by[0], y=y, text_auto=".3s"), f"{y[0]} ({y[1]}) by {by[0]}"), key="gb_fig")
        else:
            st.caption("Choose grouping columns, value columns and aggregations.")
    with t[4]:
        oi = eda.outlier_impact(df)
        if oi.empty:
            st.success("No outliers (IQR) in numeric columns, or no numeric columns.")
        else:
            st.markdown("**Impact of outliers on the distribution** (statistics with vs without values outside the IQR fences)")
            show_df(oi)
            worst = oi.reindex(oi["mean_shift_%"].abs().sort_values(ascending=False).index).iloc[0]
            st.caption(f"`{worst['column']}` is the most affected: its mean shifts by {worst['mean_shift_%']}% because of {int(worst['outliers'])} outlier(s).")
        nt = eda.normality_table(df)
        if len(nt):
            st.markdown("**Normality (Shapiro-Wilk)**")
            show_df(nt)
        ss = st.session_state
        cc = [c for c in g["numeric"] if c in ss.raw_df.columns]
        if cc:
            st.markdown("**Distribution before vs after cleaning**")
            plot(viz.compare_distributions(ss.raw_df, df, st.selectbox("Column", cc, key="eda_cmp")), key="eda_cmp_fig")
    with t[5]:
        for x in eda.auto_insights(df):
            st.markdown(f"- {x}")


# ============================================================================ visualization
def page_viz():
    ss = st.session_state
    st.title("Visualization")
    if need_data():
        return
    df = ss.df
    g = column_groups(df)
    with st.expander("Interactive filters", expanded=False):
        fcols = st.multiselect("Filter on columns", df.columns.tolist(), key="viz_fcols")
        view = df
        for c in fcols:
            if c in g["numeric"] and df[c].notna().any():
                lo, hi = float(df[c].min()), float(df[c].max())
                if lo < hi:
                    r = st.slider(c, lo, hi, (lo, hi), key=f"flt_{c}")
                    view = view[view[c].between(*r) | view[c].isna()]
            elif c in g["datetime"]:
                lo, hi = df[c].min().date(), df[c].max().date()
                if lo < hi:
                    r = st.slider(c, lo, hi, (lo, hi), key=f"flt_{c}")
                    view = view[(view[c].dt.date >= r[0]) & (view[c].dt.date <= r[1])]
            else:
                opts = df[c].dropna().astype(str).unique().tolist()[:200]
                sel = st.multiselect(c, opts, default=opts, key=f"flt_{c}")
                view = view[view[c].astype(str).isin(sel)]
        st.caption(f"{len(view):,} of {len(df):,} rows selected")
    kind = st.selectbox("Chart type", viz.CHART_TYPES)
    xl, yl = viz.NEEDS[kind]
    allc = df.columns.tolist()
    x = y = color = None
    cols = None
    a, b, c = st.columns(3)
    if xl:
        x = a.selectbox(xl, ([None] if "optional" in xl else []) + allc, key="viz_x")
    if yl:
        y_opts = ([None] if "optional" in yl else []) + allc
        y = b.selectbox(yl, y_opts, key="viz_y", index=min(1, len(y_opts) - 1))
    if kind != "Correlation heatmap":
        color = c.selectbox("Colour by (optional)", [None] + allc, key="viz_c")
    else:
        cols = st.multiselect("Columns", g["numeric"], default=g["numeric"][:15])
    agg, bins, trend = "mean", 30, False
    if kind == "Bar chart":
        agg = st.selectbox("Aggregation", ["mean", "median", "sum", "min", "max", "count"])
    if kind == "Histogram":
        bins = st.slider("Bins", 5, 100, 30)
    if kind == "Scatter plot":
        trend = st.checkbox("Add trend line", False)
    try:
        fig, ins = viz.make_chart(view, kind, x, y, color, agg, bins, trend, cols)
        plot(fig, key="viz_main")
        st.info(f"Insight: {ins}")
        title = f"{kind}: " + " / ".join(str(v) for v in (x, y) if v) if kind != "Correlation heatmap" else kind
        c1, c2 = st.columns(2)
        if c1.button("Save this chart for the report / export"):
            ss.charts.append(dict(title=title, fig=fig, insight=ins))
            ss.pdf = None
            st.success("Saved. Find it in Export & Report.")
        c2.download_button("Download chart (interactive HTML)", fig.to_html(include_plotlyjs="cdn"), f"{title[:40]}.html", "text/html")
    except Exception as e:
        st.warning(str(e))
    if ss.charts:
        with st.expander(f"Saved charts ({len(ss.charts)})"):
            for i, ch in enumerate(ss.charts):
                x1, x2 = st.columns([6, 1])
                x1.write(f"{i + 1}. {ch['title']}")
                if x2.button("Remove", key=f"rm_ch_{i}"):
                    ss.charts.pop(i)
                    st.rerun()


# ============================================================================ preprocessing
def page_preprocessing():
    ss = st.session_state
    st.title("Data Preprocessing")
    if need_data():
        return
    df = ss.df
    t1, t2, t3 = st.tabs(["Configuration", "Feature engineering", "Preview & excluded columns"])
    cfg = dict(ss.prep_cfg)
    with t1:
        st.caption("These settings are used when training. Every learned transformation is fitted on the training split only (no data leakage) and re-applied unchanged at prediction time.")
        a, b = st.columns(2)
        sc = ["standard", "minmax", "robust", "none"]
        cfg["scaler"] = a.selectbox("Feature scaling", sc, index=sc.index(cfg["scaler"]),
                                    format_func=lambda x: {"standard": "StandardScaler", "minmax": "MinMaxScaler", "robust": "RobustScaler", "none": "None"}[x])
        cfg["encoding"] = b.selectbox("Categorical encoding", ["onehot", "label"], index=["onehot", "label"].index(cfg["encoding"]),
                                      format_func=lambda x: {"onehot": "One-Hot Encoding (recommended)", "label": "Label / Ordinal Encoding (imposes an order)"}[x])
        if cfg["encoding"] == "label":
            st.warning("Label encoding gives categories numeric codes (0, 1, 2 ...) which linear/distance models read as a real order. Prefer One-Hot unless the column is truly ordinal or you use tree-based models.")
        ni = ["median", "mean", "most_frequent"]
        cfg["num_impute"] = a.selectbox("Numeric imputation (remaining missing)", ni, index=ni.index(cfg["num_impute"]))
        sl = ["none", "variance", "percentile"]
        cfg["selection"] = b.selectbox("Feature selection", sl, index=sl.index(cfg["selection"]),
                                       format_func=lambda x: {"none": "None", "variance": "Remove zero-variance", "percentile": "Keep top % (F-test)"}[x])
        if cfg["selection"] == "percentile":
            cfg["percentile"] = st.slider("Percentage of features to keep", 10, 100, int(cfg["percentile"]), 5)
        bl = ["none", "class_weight", "oversample"]
        cfg["balance"] = a.selectbox("Class imbalance (classification)", bl, index=bl.index(cfg["balance"]),
                                     format_func=lambda x: {"none": "None", "class_weight": "Balanced class weights", "oversample": "Random oversampling (train split only)"}[x])
        cfg["max_categories"] = b.number_input("Max categories per one-hot column (rarer -> 'infrequent')", 3, 100, int(cfg["max_categories"]))
        if cfg != ss.prep_cfg:
            ss.prep_cfg = cfg
            if ss.ml:
                ss.ml = ss.importance = ss.pdf = None
                st.warning("Preprocessing settings changed: the previous model results were cleared. Please retrain.")
        st.markdown("**Why these choices?**")
        for line in describe_cfg(cfg):
            st.markdown(f"- {line}")
    with t2:
        st.markdown("Create new features automatically (*automated feature engineering*).")
        dtp = st.checkbox("Extract year / month / weekday from datetime columns", True)
        logs = st.checkbox("Log-transform strongly skewed non-negative numeric columns", True)
        thr = st.slider("Skewness threshold", 0.5, 5.0, 1.5, 0.1)
        rat = st.checkbox("Add ratio features between positive numeric columns (max 4 columns)", False)
        target_hint = st.selectbox("Target column to protect (optional)", [None] + df.columns.tolist())
        new, created = auto_feature_engineering(df, target_hint, dtp, logs, thr, rat)
        if not created:
            st.caption("No new features would be generated with these settings.")
        else:
            st.info(f"Would add {len(created)} column(s): {', '.join(created)}")
            if st.button("Generate features", type="primary"):
                ss.fe_created = ss.fe_created + created
                commit(new, f"Feature engineering added {len(created)} column(s): {created}.")
        if ss.fe_created:
            st.caption("Already created: " + ", ".join(ss.fe_created))
    with t3:
        tgt = st.selectbox("Target (excluded from the preview)", [None] + df.columns.tolist(), key="pp_target")
        ex = suggest_exclusions(df, tgt)
        st.markdown("**Columns excluded automatically from models, and why**")
        if ex:
            show_df(pd.DataFrame(ex, columns=["column", "reason"]))
        else:
            st.success("No column needs to be excluded.")
        g = column_groups(df)
        hc = [(c, int(df[c].nunique())) for c in g["categorical"] if df[c].nunique() > cfg["max_categories"]]
        if hc:
            st.markdown("**High-cardinality columns** (only the most frequent categories are kept, the rest become 'infrequent')")
            show_df(pd.DataFrame(hc, columns=["column", "distinct values"]))
        if st.button("Preview transformed matrix"):
            try:
                prev, shape = preview_transform(df, tgt, cfg, ml.detect_problem_type(df[tgt]) if tgt else None)
                st.caption(f"Transformed feature matrix: {shape[0]} rows x {shape[1]} columns (fitted on all rows for this preview only; training fits on the training split).")
                show_df(prev.round(3))
            except Exception as e:
                st.error(f"Preview failed: {e}")


# ============================================================================ machine learning
def page_ml():
    ss = st.session_state
    st.title("Machine Learning")
    if need_data():
        return
    if ss.df.shape[1] < 2:
        st.error("The dataset has a single column: supervised models need a target and at least one feature. Clustering also needs numeric columns.")
    if ss.ml and ss.ml.get("data_version") != ss.data_version:   # safety net
        ss.ml = ss.importance = None
    t = st.tabs(["1. Setup & train", "2. Results & comparison", "3. Feature importance", "4. Predict", "5. Clustering", "6. Preprocessing impact"])
    with t[0]:
        ml_setup()
    with t[1]:
        ml_results()
    with t[2]:
        ml_importance()
    with t[3]:
        ml_predict()
    with t[4]:
        ml_cluster()
    with t[5]:
        ml_prep_compare()


def ml_setup():
    ss = st.session_state
    df = ss.df
    if df.shape[1] < 2:
        return
    a, b = st.columns(2)
    target = a.selectbox("Target variable", df.columns.tolist(), index=len(df.columns) - 1, key=f"tgt_{ss.data_version}")
    auto = ml.detect_problem_type(df[target])
    problem = b.radio("Problem type", ["classification", "regression"], index=0 if auto == "classification" else 1,
                      horizontal=True, help=f"Auto-detected: {auto}", key=f"prob_{ss.data_version}_{target}")
    excl = {c: r for c, r in suggest_exclusions(df, target)}
    default_feats = [c for c in df.columns if c != target and c not in excl]
    feats = st.multiselect("Features", [c for c in df.columns if c != target], default=default_feats, key=f"feats_{ss.data_version}_{target}")
    if excl:
        st.caption("Excluded by default: " + "; ".join(f"{c} ({r})" for c, r in excl.items()))
    if df[target].isna().any():
        st.warning(f"{int(df[target].isna().sum())} row(s) have a missing target and will be ignored.")
    problem_msg = None
    try:
        ml.validate_setup(df, target, feats, problem)
    except ValueError as e:
        problem_msg = str(e)
        st.error(problem_msg)
    if problem == "classification" and not problem_msg:
        vc = df[target].value_counts(normalize=True)
        if vc.iloc[-1] < 0.2 * vc.iloc[0]:
            st.info("Class imbalance detected - consider class weights or oversampling in Data Preprocessing. F1 (weighted) is used for ranking.")
    c1, c2, c3, c4 = st.columns(4)
    test_size = c1.slider("Test size", 0.1, 0.5, 0.2, 0.05)
    seed = c2.number_input("Random seed", 0, 9999, 42)
    tune = c3.checkbox("Hyper-parameter tuning (GridSearchCV)", False, help="Slower: searches a small grid per model, using the tuning folds below.")
    cv_folds = c4.selectbox("Cross-validation folds", [0, 3, 5, 10], index=2, help="0 = skip. Used to rank the models.")
    tune_cv = 3
    if tune:
        tune_cv = st.slider("Folds used inside the tuning grid search", 2, 5, 3)
    zoo = ml.get_models(problem, int(seed))
    default = [m for m in ml.default_model_selection(problem, len(df)) if m in zoo]
    chosen = st.multiselect("Models (ensemble methods are labelled)", list(zoo), default=default,
                            format_func=lambda m: f"{m}  [{zoo[m][1]}]", key=f"models_{problem}_{ss.data_version}")
    st.caption("Why these models? " + ("Classification: linear, tree, instance-based, margin-based and probabilistic models give diverse baselines; bagging (Random Forest, Bagging), boosting (AdaBoost, Gradient Boosting) and stacking are the ensemble comparison."
                                       if problem == "classification" else
                                       "Regression: linear, polynomial and regularised models are baselines; trees/KNN/SVR capture non-linearity; bagging, boosting and stacking are the ensemble comparison."))
    if len(df) > 8000:
        st.caption("Large dataset: slow models (SVM/SVR, KNN, Stacking) are not selected by default.")
    with st.expander("Preprocessing used for training"):
        for line in describe_cfg(ss.prep_cfg, problem):
            st.markdown(f"- {line}")
    if st.button("Train models", type="primary", disabled=bool(problem_msg) or not (feats and chosen)):
        bar = st.progress(0.0, text="Starting ...")
        try:
            res = ml.train_models(df, target, feats, problem, chosen, ss.prep_cfg, test_size, tune, tune_cv, cv_folds, int(seed),
                                  progress=lambda f, m: bar.progress(min(f, 0.99), text=m))
            res["data_version"] = ss.data_version
            ss.ml, ss.pdf, ss.warn = res, None, None
            bar.progress(0.99, text="Computing feature importance ...")
            try:
                ss.importance = ml.feature_importance(res)
            except Exception:
                ss.importance = None
            bar.progress(1.0, text="Done")
            st.success(f"Trained {len(res['table'])} model(s). Best: **{res['best_model']}** - see the next tab.")
            for k, v in res["errors"].items():
                st.warning(f"{k} failed: {v}")
            for n in res["notes"]:
                st.info(n)
            if res["dropped"]:
                st.info("Removed before training: " + "; ".join(f"{c} ({r})" for c, r in res["dropped"]))
        except Exception as e:
            bar.empty()
            st.error(f"Training failed: {e}")


def ml_results():
    ss = st.session_state
    res = ss.ml
    if not res:
        st.info("Train models first (tab 1).")
        return
    p, prob, tbl = res["primary_metric"], res["problem"], res["table"]
    st.markdown(f"**Problem:** {prob}  |  **Target:** `{res['target']}`  |  **Train/test:** {res['n_train']}/{res['n_test']}  |  "
                f"**CV folds:** {res['cv_folds_used'] or 'none'}" + (f" (requested {res['cv_folds_requested']})" if res["cv_folds_used"] != res["cv_folds_requested"] else "") +
                f"  |  **Tuning:** {'yes' if res['tuned'] else 'no'}")
    st.caption("Ranked by: " + res["rank_basis"])
    st.success(f"Best model: **{res['best_model']}**  ({p} on test = {tbl.iloc[0][p]:.4f})")
    cols = [c for c in tbl.columns if c != "Ranking score"]
    num_cols = [c for c in cols if c not in ("Rank", "Model", "Type")]
    st.dataframe(tbl[cols].style.format({c: "{:.4f}" for c in num_cols if c != "Fit time (s)"} | {"Fit time (s)": "{:.2f}"}, na_rep="-")
                 .background_gradient(subset=["CV mean"] if res["cv_folds_used"] else [p], cmap="Blues"), width="stretch", hide_index=True)
    metrics = [c for c in tbl.columns if c not in ("Rank", "Model", "Type", "Fit time (s)", "Ranking score") and tbl[c].notna().any()]
    m = st.selectbox("Compare models by", metrics, index=metrics.index("CV mean") if res["cv_folds_used"] else metrics.index(p))
    asc = m in ("MAE", "MSE", "RMSE")
    d = tbl.sort_values(m, ascending=asc)
    plot(px.bar(d, x=m, y="Model", color="Type", orientation="h", text_auto=".3f",
                title=f"Model comparison - {m}" + (" (lower is better)" if asc else "")).update_layout(
        template="plotly_white", yaxis=dict(autorange="reversed")), key="ml_cmp")
    es = ml.ensemble_summary(res)
    st.subheader("Ensemble learning vs individual models")
    if es:
        (st.success if es["improved"] else st.info)(es["text"])
    else:
        st.caption("Train at least one individual and one ensemble model to compare them.")
    st.subheader("Why this model?")
    for line in ml.explain_best(res):
        st.markdown(f"- {line}")
    if any(v for v in res["best_params"].values()):
        with st.expander("Best hyper-parameters found by tuning"):
            show_df(pd.DataFrame([(k, str(v)) for k, v in res["best_params"].items() if v], columns=["model", "best parameters"]))
    st.subheader("Model diagnostics")
    name = st.selectbox("Model", tbl["Model"].tolist(), key="diag_model")
    if prob == "classification":
        cm = res["cms"][name]
        labels = [str(c) for c in res["classes"]]
        plot(viz._style(px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                                  labels=dict(x="Predicted", y="Actual")), f"Confusion matrix - {name}"), key="ml_cm")
        roc = res["roc"].get(name)
        if roc:
            f = go.Figure()
            for k, (fpr, tpr) in roc.items():
                lab = k if k == "positive class" else f"class {res['classes'][k]}"
                f.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=lab))
            f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="chance"))
            auc = tbl.set_index("Model").loc[name, "AUC"]
            f.update_layout(template="plotly_white", title=f"ROC curve - {name}" + ("" if np.isnan(auc) else f" (AUC = {auc:.3f})"),
                            xaxis_title="False positive rate", yaxis_title="True positive rate")
            plot(f, key="ml_roc")
        else:
            st.caption("This model does not provide probabilities, so no ROC curve is available.")
    else:
        y, pr = res["y_test"], res["preds"][name]
        f = px.scatter(x=y, y=pr, labels={"x": "Actual", "y": "Predicted"}, title=f"Predicted vs actual - {name}", opacity=.7)
        lo, hi = float(min(y.min(), pr.min())), float(max(y.max(), pr.max()))
        f.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="grey"), name="perfect"))
        plot(f.update_layout(template="plotly_white"), key="ml_pa")
        plot(px.scatter(x=pr, y=y - pr, labels={"x": "Predicted", "y": "Residual"}, title="Residuals (should scatter around 0)",
                        opacity=.7).update_layout(template="plotly_white"), key="ml_res")
    st.subheader("Limitations and possible improvements")
    for line in ml.limitations(res):
        st.markdown(f"- {line}")


def ml_importance():
    ss = st.session_state
    res = ss.ml
    if not res:
        st.info("Train models first (tab 1).")
        return
    name = st.selectbox("Model", res["table"]["Model"].tolist(), key="imp_model")
    if st.button("Compute permutation importance") or (name == res["best_model"] and ss.importance is not None):
        if name != res["best_model"] or ss.importance is None:
            with st.spinner("Computing ..."):
                ss.importance = imp = ml.feature_importance(res, name)
        else:
            imp = ss.importance
        top = imp.head(20).iloc[::-1]
        plot(viz._style(px.bar(top, x="importance", y="feature", error_x="std", orientation="h"),
                        f"Permutation importance - {name} (drop in {res['primary_metric']} when shuffled)"), key="imp_fig")
        show_df(imp)
        st.caption("Interpretation: a larger drop means the model relies more on that feature. Values near 0 mean the feature adds little. Computed on the held-out test split, on the original columns.")


def _manual_form(res, df):
    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(res["features"]):
        box = cols[i % 3]
        s = df[f] if f in df.columns else pd.Series(dtype=object)
        if pd.api.types.is_datetime64_any_dtype(s):
            vals[f] = pd.Timestamp(box.date_input(f, value=s.dropna().iloc[len(s.dropna()) // 2].date() if s.notna().any() else None, key=f"pm_{f}"))
        elif res["feature_dtypes"].get(f):
            med = float(s.median()) if s.notna().any() else 0.0
            vals[f] = box.number_input(f, value=med, key=f"pm_{f}", format="%.4f")
        else:
            opts = s.dropna().astype(str).value_counts().index.tolist()[:100]
            vals[f] = box.selectbox(f, opts + ["(missing)"], key=f"pm_{f}") if opts else None
            if vals[f] == "(missing)":
                vals[f] = np.nan
    return pd.DataFrame([vals])


def ml_predict():
    ss = st.session_state
    res = ss.ml
    if not res:
        st.info("Train models first (tab 1).")
        return
    name = st.selectbox("Model used for prediction", res["table"]["Model"].tolist(), key="pred_model")
    st.caption("New data goes through the same fitted preprocessing pipeline used at training time (imputation, scaling, encoding).")
    m1, m2 = st.tabs(["Enter values", "Upload new data"])
    with m1:
        row = _manual_form(res, ss.df)
        if st.button("Predict", type="primary"):
            try:
                out = ml.predict(res, name, row)
                st.success(f"Prediction: **{out['prediction'].iloc[0]}**" + (f"  (confidence {out['confidence'].iloc[0]:.1%})" if "confidence" in out else ""))
                prob_cols = [c for c in out.columns if c.startswith("P(")]
                if prob_cols:
                    plot(viz._style(px.bar(x=prob_cols, y=out[prob_cols].iloc[0].values, labels={"x": "class", "y": "probability"}), "Class probabilities"), key="pred_prob")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
    with m2:
        st.caption("Required columns: " + ", ".join(res["features"]))
        up = st.file_uploader("New data (CSV / Excel)", type=["csv", "txt", "xlsx", "xls"], key="pred_up")
        if up is not None:
            try:
                new, _ = load_file(up)
                out = ml.predict(res, name, new)
                st.success(f"Predicted {len(out):,} row(s).")
                show_df(out.head(200))
                st.download_button("Download predictions (CSV)", to_csv_bytes(out), "predictions.csv")
            except Exception as e:
                st.error(f"Could not predict: {e}")


def ml_cluster():
    ss = st.session_state
    df = ss.df
    g = column_groups(df)
    st.markdown("Unsupervised analysis: find natural groups in the data (no target needed). Clustering uses numeric columns.")
    if not g["numeric"]:
        st.info("No numeric columns available for clustering.")
        return
    feats = st.multiselect("Features for clustering", g["numeric"], default=g["numeric"][:6], key=f"cl_feats_{ss.data_version}")
    a, b, c = st.columns(3)
    algo = a.selectbox("Algorithm", ["K-Means", "DBSCAN", "Hierarchical"])
    scaler = b.selectbox("Scaling", ["standard", "minmax", "robust", "none"], key="cl_scaler")
    if feats and algo != "DBSCAN" and st.button("Elbow / silhouette analysis"):
        try:
            with st.spinner("Evaluating k = 2 ... 10"):
                el = ml.elbow_analysis(df, feats, 2, 10, scaler)
            f = go.Figure()
            f.add_trace(go.Scatter(x=el["k"], y=el["inertia"], name="Inertia", mode="lines+markers"))
            f.add_trace(go.Scatter(x=el["k"], y=el["silhouette"], name="Silhouette", mode="lines+markers", yaxis="y2"))
            f.update_layout(template="plotly_white", title="Choosing k", xaxis_title="k", yaxis_title="Inertia",
                            yaxis2=dict(title="Silhouette", overlaying="y", side="right"))
            plot(f, key="cl_elbow")
            st.caption(f"Highest silhouette at k = {int(el.loc[el['silhouette'].idxmax(), 'k'])}.")
        except Exception as e:
            st.error(str(e))
    k, eps, ms, link = 3, 0.5, 5, "ward"
    if algo == "DBSCAN":
        ms = c.number_input("min_samples", 2, 50, 5)
        eps = st.number_input("eps", 0.05, 20.0, 0.5, 0.05)
        if feats and st.button("Suggest eps"):
            try:
                X, _, _ = ml._cluster_matrix(df, feats, scaler)
                st.info(f"Suggested eps (90th percentile of k-distance): {ml.suggest_eps(X, int(ms))}")
            except Exception as e:
                st.error(str(e))
    else:
        k = c.slider("Number of clusters", 2, 10, 3)
        if algo == "Hierarchical":
            link = st.selectbox("Linkage", ["ward", "complete", "average", "single"])
    if st.button("Run clustering", type="primary", disabled=not feats):
        try:
            with st.spinner("Clustering ..."):
                ss.cluster = ml.run_clustering(df, feats, algo, k, eps, int(ms), link, scaler)
            ss.pdf = None
        except Exception as e:
            st.error(f"Clustering failed: {e}")
    cl = ss.cluster
    if cl:
        x = st.columns(4)
        x[0].metric("Clusters", cl["n_clusters"])
        x[1].metric("Noise points", cl["n_noise"])
        x[2].metric("Silhouette (higher = better)", "n/a" if np.isnan(cl["silhouette"]) else f"{cl['silhouette']:.3f}")
        x[3].metric("Davies-Bouldin (lower = better)", "n/a" if np.isnan(cl["davies_bouldin"]) else f"{cl['davies_bouldin']:.3f}")
        plot(viz._style(px.scatter(cl["coords"], x="PC1", y="PC2", color="cluster", opacity=.8,
                                   labels={"PC1": f"PC1 ({100 * cl['explained'][0]:.0f}% var)", "PC2": "PC2"}), f"{cl['algo']} clusters (PCA projection)"), key="cl_fig")
        st.markdown("**Cluster profile (mean of each feature)**")
        show_df(cl["profile"])
        st.caption("Interpretation: compare the means across clusters; features whose means differ most describe what makes the groups different. "
                   "Silhouette close to 1 means compact, well-separated clusters; below ~0.25 the structure is weak.")
def ml_prep_compare():
    ss = st.session_state
    df = ss.df
    if df.shape[1] < 2:
        st.info("Need at least two columns.")
        return

    st.markdown("Compare how different preprocessing choices (**scaling, imputation, encoding, feature selection**) affect the same model on the **same train/test split**.")
    c1, c2 = st.columns(2)
    target = c1.selectbox("Target variable", df.columns.tolist(), index=len(df.columns) - 1, key=f"pc_tgt_{ss.data_version}")
    auto = ml.detect_problem_type(df[target])
    problem = c2.radio("Problem type", ["classification", "regression"], index=0 if auto == "classification" else 1,
                       horizontal=True, key=f"pc_prob_{ss.data_version}_{target}")

    excl = {c: r for c, r in suggest_exclusions(df, target)}
    default_feats = [c for c in df.columns if c != target and c not in excl]
    feats = st.multiselect("Features", [c for c in df.columns if c != target], default=default_feats, key=f"pc_feats_{ss.data_version}_{target}")

    zoo = ml.get_models(problem, 42)
    a, b, c = st.columns(3)
    model_name = a.selectbox("Model to benchmark", list(zoo), index=0, key=f"pc_model_{problem}")
    cv_folds = b.selectbox("CV folds", [0, 3, 5], index=2, key="pc_cv")
    test_size = c.slider("Test size", 0.1, 0.5, 0.2, 0.05, key="pc_ts")

    presets = {
        "Baseline (Median + Standard + OneHot)": dict(num_impute="median", scaler="standard", encoding="onehot", selection="none"),
        "Mean Impute + Standard + OneHot": dict(num_impute="mean", scaler="standard", encoding="onehot", selection="none"),
        "Median + MinMaxScaler + OneHot": dict(num_impute="median", scaler="minmax", encoding="onehot", selection="none"),
        "Median + RobustScaler + OneHot": dict(num_impute="median", scaler="robust", encoding="onehot", selection="none"),
        "Median + No Scaling + OneHot": dict(num_impute="median", scaler="none", encoding="onehot", selection="none"),
        "Median + Standard + Label Encoding": dict(num_impute="median", scaler="standard", encoding="label", selection="none"),
        "Median + Standard + Top 50% Features": dict(num_impute="median", scaler="standard", encoding="onehot", selection="percentile", percentile=50),
    }
    selected_labels = st.multiselect("Preprocessing setups to compare", list(presets), default=list(presets)[:4])

    if st.button("Run preprocessing comparison", type="primary", disabled=not (feats and selected_labels)):
        bar = st.progress(0.0, text="Comparing setups ...")
        configs = [{"label": lbl, "cfg": presets[lbl]} for lbl in selected_labels]
        try:
            comp_df = ml.compare_preprocessing(
                df, target, feats, problem, model_name, configs,
                test_size=test_size, cv_folds=cv_folds, seed=42,
                progress=lambda f, m: bar.progress(min(f, 0.99), text=m),
            )
            bar.progress(1.0, text="Done")
            ss["prep_comp_df"] = comp_df
            ss["prep_comp_metric"] = ml.PRIMARY[problem]
            ss["prep_comp_model"] = model_name
        except Exception as e:
            bar.empty()
            st.error(f"Comparison failed: {e}")

    if ss.get("prep_comp_df") is not None:
        comp_df = ss["prep_comp_df"]
        metric = ss.get("prep_comp_metric", "F1")
        st.subheader(f"Comparison results for {ss.get('prep_comp_model', '')}")
        show_df(comp_df)
        if metric in comp_df.columns:
            y_col = "CV mean" if comp_df["CV mean"].notna().any() else metric
            plot(
                px.bar(comp_df.sort_values(y_col, ascending=True), x=y_col, y="Preprocessing", orientation="h",
                       text_auto=".4f", title=f"Effect of preprocessing on {y_col}")
                .update_layout(template="plotly_white"),
                key="pc_bar"
            )
            st.download_button("Download comparison (CSV)", to_csv_bytes(comp_df), "preprocessing_comparison.csv")


# ============================================================================ export
def analysis_results_sheets():
    ss = st.session_state
    df = ss.df
    sheets = {"Dataset info": column_info(df), "Quality before vs after": pd.DataFrame({"original": ss.q_before, "current": C.quality_snapshot(df)}).reset_index(names="metric"),
              "Cleaning log": pd.DataFrame({"step": range(1, len(ss.log) + 1), "operation": ss.log})}
    nd = eda.numeric_describe(df)
    if not nd.empty:
        sheets["Numeric statistics"] = nd.reset_index(names="column")
    cd = eda.categorical_describe(df)
    if not cd.empty:
        sheets["Categorical statistics"] = cd
    cm = eda.correlation_matrix(df)
    if not cm.empty:
        sheets["Correlation"] = cm.reset_index(names="column")
    if ss.ml:
        sheets["Model results"] = ss.ml["table"]
    if ss.importance is not None:
        sheets["Feature importance"] = ss.importance
    if ss.cluster:
        sheets["Cluster profile"] = ss.cluster["profile"]
    return sheets


def charts_zip():
    ss = st.session_state
    buf = io.BytesIO()
    png_ok = True
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for i, ch in enumerate(ss.charts, 1):
            base = f"{i:02d}_" + "".join(c if c.isalnum() else "_" for c in ch["title"])[:40]
            z.writestr(base + ".html", ch["fig"].to_html(include_plotlyjs="cdn"))
            if png_ok:
                try:
                    z.writestr(base + ".png", ch["fig"].to_image(format="png", scale=2))
                except Exception:
                    png_ok = False
    return buf.getvalue(), png_ok


def page_export():
    ss = st.session_state
    st.title("Export & Report")
    if need_data():
        return
    df = ss.df
    st.subheader("Cleaned dataset")
    a, b = st.columns(2)
    a.download_button("Cleaned data (CSV)", to_csv_bytes(df), f"{ss.name}_cleaned.csv", width="stretch")
    b.download_button("Cleaned data (Excel)", to_excel_bytes(df), f"{ss.name}_cleaned.xlsx", width="stretch")

    st.subheader("Analysis results")
    a, b, c = st.columns(3)
    a.download_button(
        "Analysis results (Excel, several sheets)",
        to_excel_bytes(analysis_results_sheets()),
        f"{ss.name}_analysis.xlsx",
        width="stretch",
    )
    b.download_button(
        "Analysis summary (Markdown)",
        eda.analysis_summary_text(df, ss.name, ss.ml, ss.cluster).encode("utf-8"),
        f"{ss.name}_analysis_summary.md",
        "text/markdown",
        width="stretch",
    )
    c.download_button(
        "Cleaning log (JSON)",
        json.dumps(
            {
                "dataset": ss.name,
                "steps": ss.log,
                "quality_before": ss.q_before,
                "quality_after": C.quality_snapshot(df),
                "preprocessing": ss.prep_cfg,
            },
            indent=2,
            default=str,
        ),
        f"{ss.name}_cleaning_log.json",
        width="stretch",
    )

    st.subheader("Models and evaluation")
    if ss.ml:
        m = st.columns([1, 1, 2])
        m[0].download_button("Model evaluation (CSV)", to_csv_bytes(ss.ml["table"]), "model_evaluation.csv", width="stretch")
        name = m[2].selectbox("Model to save", ss.ml["table"]["Model"].tolist(), label_visibility="collapsed")
        bundle = ml.make_bundle(ss.ml, name)
        m[1].download_button("Download model (.joblib)", bundle, f"{name.replace(' ', '_').lower()}.joblib", width="stretch")
        if st.button("Also save this model to the server 'models/' folder"):
            os.makedirs(MODEL_DIR, exist_ok=True)
            path = os.path.join(MODEL_DIR, f"{ss.name}_{name.replace(' ', '_').lower()}.joblib")
            with open(path, "wb") as fh:
                fh.write(bundle)
            st.success(f"Saved to {path}")
        st.caption("The bundle contains the whole pipeline (preprocessing + model), the feature list and class labels. Load .joblib files only from sources you trust.")
    else:
        st.caption("Train models first to export them.")

    st.subheader("Visualizations")
    if ss.charts:
        data, png_ok = charts_zip()
        st.download_button(f"Download {len(ss.charts)} saved chart(s) (ZIP)", data, "charts.zip", width="stretch")
        if not png_ok:
            st.caption("PNG export needs the optional 'kaleido' package; interactive HTML versions are included.")
    else:
        st.caption("Save charts from the Visualization page to export them.")

    st.subheader("PDF analysis report")
    secs = st.multiselect("Sections to include", ALL_SECTIONS, default=ALL_SECTIONS)
    ttl = st.text_input("Report title", "Data Analysis & Machine Learning Report")
    if st.button("Generate PDF report", type="primary"):
        with st.spinner("Building report ..."):
            try:
                ss.pdf = build_pdf(ss.name, df, ss.raw_df, ss.q_before, ss.log, ss.prep_cfg, ss.ml, ss.importance, ss.cluster, secs, ttl)
            except Exception as e:
                st.error(f"Report generation failed: {e}")
    if ss.pdf:
        st.download_button("Download PDF report", ss.pdf, f"{ss.name}_report.pdf", "application/pdf", type="primary")



# ============================================================================ main
def main():
    init_state()
    page = sidebar()
    ss = st.session_state
    if ss.flash:
        st.success(ss.flash)
        ss.flash = None
    if ss.warn:
        st.warning(ss.warn)
        ss.warn = None
    {"Dashboard": page_dashboard, "Data Explorer": page_explorer, "Data Cleaning": page_cleaning,
     "Exploratory Analysis": page_eda, "Visualization": page_viz, "Data Preprocessing": page_preprocessing,
     "Machine Learning": page_ml, "Export & Report": page_export}[page]()


main()
