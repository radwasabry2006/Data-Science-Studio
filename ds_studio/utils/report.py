"""PDF analysis report (fpdf2 + matplotlib). Covers dataset, quality before/after, cleaning, EDA, preprocessing,
model comparison, best-model reasons, limitations and conclusion."""
import io
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fpdf import FPDF

from . import cleaning as C
from . import eda, ml
from .data_loader import column_groups, dataset_overview
from .preprocessing import describe_cfg

ALL_SECTIONS = ["Dataset information", "Data quality (before vs after cleaning)", "Cleaning steps", "Key EDA findings",
                "Preprocessing settings", "Model comparison", "Best model and reasons", "Feature importance",
                "Clustering", "Limitations and conclusion"]


def _t(x):
    """fpdf core fonts are latin-1 only: strip markdown and replace unsupported characters."""
    x = re.sub(r"\*\*|`", "", str(x))
    return x.encode("latin-1", "replace").decode("latin-1")


class _PDF(FPDF):
    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def _png(fig):
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    b.seek(0)
    return b


def build_pdf(name, df, raw_df, q_before, log, prep_cfg, ml_res, importance, cluster, sections=None, title=None):
    sections = sections or ALL_SECTIONS
    pdf = _PDF(format="A4")
    pdf.set_auto_page_break(True, 15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    W = pdf.w - 30

    def h1(txt):
        if pdf.get_y() > 245:
            pdf.add_page()
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(46, 117, 182)
        pdf.cell(0, 9, _t(txt), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(46, 117, 182)
        pdf.line(15, pdf.get_y(), pdf.w - 15, pdf.get_y())
        pdf.ln(2)
        pdf.set_text_color(0)

    def p(txt, size=10, bold=False):
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.multi_cell(W, 5.2, _t(txt), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(.8)

    def bullets(items):
        for i in items:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_x(18)
            pdf.multi_cell(W - 3, 5.2, "- " + _t(i), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def table(d, widths=None, maxrows=25, size=8):
        d = d.head(maxrows)
        cols = list(d.columns)
        widths = widths or [W / len(cols)] * len(cols)
        pdf.set_font("Helvetica", "B", size)
        pdf.set_fill_color(230, 238, 247)
        for c, w in zip(cols, widths):
            pdf.cell(w, 6, _t(str(c))[:int(w / 1.9)], border=1, fill=True)
        pdf.ln()
        pdf.set_font("Helvetica", "", size)
        for _, r in d.iterrows():
            for c, w in zip(cols, widths):
                v = r[c]
                v = f"{v:.4g}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v))
                pdf.cell(w, 5.5, _t(v)[:int(w / 1.7)], border=1)
            pdf.ln()
        pdf.ln(2)

    def img(fig, w=None):
        buf = _png(fig)
        if pdf.get_y() > 190:
            pdf.add_page()
        pdf.image(buf, x=15, w=w or W)
        pdf.ln(2)

    # ---- title
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(31, 56, 100)
    pdf.cell(0, 12, _t(title or "Data Analysis & Machine Learning Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90)
    pdf.cell(0, 6, _t(f"Dataset: {name}   |   Generated: {datetime.now():%Y-%m-%d %H:%M}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)

    if "Dataset information" in sections:
        h1("1. Dataset information")
        ov = dataset_overview(df)
        g = column_groups(df)
        p(f"The analysed dataset has {ov['rows']:,} rows and {ov['columns']} columns ({ov['numeric_cols']} numeric, "
          f"{ov['categorical_cols']} categorical, {ov['datetime_cols']} datetime). Original upload: {len(raw_df):,} rows x {raw_df.shape[1]} columns.")
        from .data_loader import column_info
        table(column_info(df)[["column", "dtype", "missing_%", "unique", "example"]], [48, 28, 25, 22, 57], maxrows=30)

    if "Data quality (before vs after cleaning)" in sections:
        h1("2. Data quality: before vs after cleaning")
        after = C.quality_snapshot(df)
        q = pd.DataFrame({"metric": list(after), "before": [q_before[k] for k in after], "after": [after[k] for k in after]})
        table(q, [70, 55, 55])
        p(f"Quality score: {C.quality_score(raw_df)}/100 before, {C.quality_score(df)}/100 after cleaning.", bold=True)
        mb, ma = raw_df.isna().sum(), df.isna().sum()
        mb = mb[mb > 0].sort_values(ascending=False).head(10)
        if len(mb):
            fig, ax = plt.subplots(figsize=(7, 2.8))
            x = np.arange(len(mb))
            ax.bar(x - .2, mb.values, .4, label="Before", color="#ED7D31")
            ax.bar(x + .2, [int(ma.get(c, 0)) for c in mb.index], .4, label="After", color="#2E75B6")
            ax.set_xticks(x)
            ax.set_xticklabels([str(c)[:14] for c in mb.index], rotation=30, ha="right", fontsize=7)
            ax.set_title("Missing values per column", fontsize=10)
            ax.legend(fontsize=8)
            img(fig, W * .85)

    if "Cleaning steps" in sections:
        h1("3. Cleaning steps and justification")
        if log:
            bullets(log)
        else:
            p("No cleaning operation was applied: the original data was used as uploaded.")

    if "Key EDA findings" in sections:
        h1("4. Key findings from exploratory analysis")
        bullets(eda.auto_insights(df))
        tc = eda.top_correlations(df, n=6)
        if len(tc):
            p("Strongest numeric correlations:", bold=True)
            table(tc, [55, 55, 35, 35])
            g = column_groups(df)
            if len(g["numeric"]) >= 2:
                cm = eda.correlation_matrix(df)
                if not cm.empty and cm.shape[0] <= 25:
                    fig, ax = plt.subplots(figsize=(5.5, 4.4))
                    im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
                    ax.set_xticks(range(len(cm)))
                    ax.set_yticks(range(len(cm)))
                    ax.set_xticklabels([c[:12] for c in cm.columns], rotation=60, ha="right", fontsize=6)
                    ax.set_yticklabels([c[:12] for c in cm.index], fontsize=6)
                    fig.colorbar(im, shrink=.8)
                    ax.set_title("Correlation heatmap", fontsize=10)
                    img(fig, W * .65)
        oi = eda.outlier_impact(df)
        if len(oi):
            p("Effect of outliers on the mean (IQR rule):", bold=True)
            table(oi[["column", "outliers", "mean_with", "mean_without", "mean_shift_%"]], maxrows=10)

    if "Preprocessing settings" in sections:
        h1("5. Preprocessing settings")
        bullets(describe_cfg(prep_cfg, ml_res["problem"] if ml_res else None))
        if ml_res and ml_res.get("dropped"):
            p("Columns removed automatically before training: " + "; ".join(f"{c} ({r})" for c, r in ml_res["dropped"]))

    if "Model comparison" in sections:
        h1("6. Model comparison")
        if not ml_res:
            p("No models were trained.")
        else:
            r = ml_res
            p(f"Problem: {r['problem']} | Target: {r['target']} | Train/test rows: {r['n_train']}/{r['n_test']} | "
              f"CV folds used: {r['cv_folds_used'] or 'none'} | Hyper-parameter tuning: {'yes' if r['tuned'] else 'no'}.")
            cols = ["Rank", "Model", "Type"] + [c for c in (["Accuracy", "Precision", "Recall", "F1", "AUC"] if r["problem"] == "classification" else ["MAE", "RMSE", "R2"])] + ["CV mean"]
            t = r["table"][cols]
            n = len(cols)
            table(t, [10, 34, 30] + [(W - 74) / (n - 3)] * (n - 3), size=7)
            fig, ax = plt.subplots(figsize=(7, max(2.5, .35 * len(r["table"]))))
            tt = r["table"].iloc[::-1]
            ax.barh(tt["Model"], tt["Ranking score"], color=["#ED7D31" if x != "Individual" else "#2E75B6" for x in tt["Type"]])
            ax.set_title(f"Ranking score ({r['primary_metric']}) - orange: ensemble, blue: individual", fontsize=9)
            img(fig, W * .85)
            es = ml.ensemble_summary(r)
            if es:
                p("Ensemble vs individual models: " + es["text"])

    if "Best model and reasons" in sections and ml_res:
        h1("7. Best model and reasons")
        bullets(ml.explain_best(ml_res))
        if ml_res["problem"] == "classification":
            cm = ml_res["cms"][ml_res["best_model"]]
            fig, ax = plt.subplots(figsize=(4, 3.4))
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, v, ha="center", va="center", fontsize=8)
            ax.set_xticks(range(len(cm)))
            ax.set_yticks(range(len(cm)))
            ax.set_xticklabels([str(c)[:8] for c in ml_res["classes"]], fontsize=7)
            ax.set_yticklabels([str(c)[:8] for c in ml_res["classes"]], fontsize=7)
            ax.set_xlabel("Predicted", fontsize=8)
            ax.set_ylabel("Actual", fontsize=8)
            ax.set_title(f"Confusion matrix - {ml_res['best_model']}", fontsize=9)
            img(fig, W * .5)

    if "Feature importance" in sections and ml_res and importance is not None and len(importance):
        h1("8. Feature importance (permutation, test split)")
        top = importance.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(top["feature"].astype(str).str[:25], top["importance"], xerr=top["std"], color="#70AD47")
        ax.set_title("Score drop when the feature is shuffled", fontsize=9)
        img(fig, W * .75)

    if "Clustering" in sections and cluster:
        h1("9. Clustering")
        sil = "n/a" if np.isnan(cluster["silhouette"]) else f"{cluster['silhouette']:.3f}"
        db = "n/a" if np.isnan(cluster["davies_bouldin"]) else f"{cluster['davies_bouldin']:.3f}"
        p(f"{cluster['algo']}: {cluster['n_clusters']} cluster(s), {cluster['n_noise']} noise point(s). Silhouette = {sil} (higher is better), "
          f"Davies-Bouldin = {db} (lower is better).")
        table(cluster["profile"], maxrows=12)

    if "Limitations and conclusion" in sections:
        h1("10. Limitations and conclusion")
        if ml_res:
            p("Limitations:", bold=True)
            bullets(ml.limitations(ml_res))
            b = ml_res["table"].iloc[0]
            p("Conclusion:", bold=True)
            p(f"After {len(log)} cleaning step(s), the best model for predicting '{ml_res['target']}' is {b['Model']} "
              f"({ml_res['primary_metric']} = {b[ml_res['primary_metric']]:.3f} on unseen test data). " +
              ("Ensemble methods were compared against individual models (see section 6)." if ml.ensemble_summary(ml_res) else ""))
        else:
            p("No model was trained, so no predictive conclusion is drawn. The analysis above describes the data and its quality.")
    return bytes(pdf.output())
