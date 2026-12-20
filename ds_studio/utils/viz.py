"""Interactive Plotly charts with an automatically generated insight sentence."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .data_loader import column_groups

PALETTE = ["#2E75B6", "#ED7D31", "#70AD47", "#7F5FBF", "#C0504D", "#4BACC6", "#F2B134", "#808080"]
CHART_TYPES = ["Histogram", "Bar chart", "Count plot", "Pie chart", "Box plot", "Violin plot", "Scatter plot",
               "Line chart", "Correlation heatmap"]
NEEDS = {  # chart -> (x label, y label or None, y numeric required)
    "Histogram": ("Numeric column", None), "Bar chart": ("Category (x)", "Value (y, aggregated)"),
    "Count plot": ("Category column", None), "Pie chart": ("Category column", "Value (optional, sum)"),
    "Box plot": ("Group (optional)", "Numeric column"), "Violin plot": ("Group (optional)", "Numeric column"),
    "Scatter plot": ("X (numeric)", "Y (numeric)"), "Line chart": ("X (date / ordered)", "Y (numeric)"),
    "Correlation heatmap": (None, None)}


def _style(fig, title):
    return fig.update_layout(template="plotly_white", title=title, colorway=PALETTE, margin=dict(t=60, l=40, r=20, b=40))


def make_chart(df, kind, x=None, y=None, color=None, agg="mean", bins=30, trend=False, cols=None):
    """Return (figure, insight). Raises ValueError for unsuitable column choices."""
    if df.empty:
        raise ValueError("No rows to plot (check the filters).")
    g = column_groups(df)
    color = color if color and color != x and color != y else None
    if kind == "Histogram":
        if x not in g["numeric"]:
            raise ValueError("Histogram needs a numeric column.")
        fig = _style(px.histogram(df, x=x, color=color, nbins=bins, marginal="box"), f"Distribution of {x}")
        s = df[x].dropna()
        ins = f"{x}: mean {s.mean():.4g} vs median {s.median():.4g}; distribution is {'roughly symmetric' if abs(s.skew()) < .5 else 'skewed (skew=%.2f)' % s.skew()}."
    elif kind in ("Bar chart", "Count plot"):
        if x is None:
            raise ValueError("Choose a column.")
        if kind == "Count plot" or y is None:
            vc = df[x].astype(str).value_counts().head(30).reset_index()
            vc.columns = [x, "count"]
            fig = _style(px.bar(vc, x=x, y="count", text_auto=True), f"Count of {x}")
            ins = f"'{vc.iloc[0][x]}' is the most common {x} ({100 * vc.iloc[0]['count'] / len(df):.1f}% of rows)."
        else:
            if y not in g["numeric"]:
                raise ValueError("The y column must be numeric for a bar chart.")
            d = df.groupby(x, dropna=False)[y].agg(agg).reset_index().sort_values(y, ascending=False).head(30)
            fig = _style(px.bar(d, x=x, y=y, text_auto=".3s"), f"{agg.title()} of {y} by {x}")
            ins = f"Highest {agg} {y}: '{d.iloc[0][x]}' ({d.iloc[0][y]:.4g}); lowest among shown: '{d.iloc[-1][x]}' ({d.iloc[-1][y]:.4g})."
    elif kind == "Pie chart":
        if y and y in g["numeric"]:
            d = df.groupby(x)[y].sum().reset_index()
            names, vals = x, y
        else:
            d = df[x].astype(str).value_counts().reset_index()
            d.columns = [x, "count"]
            names, vals = x, "count"
        d = d.sort_values(vals, ascending=False)
        if len(d) > 12:
            top = d.head(11)
            d = pd.concat([top, pd.DataFrame({names: ["Other"], vals: [d[vals].iloc[11:].sum()]})])
        fig = _style(px.pie(d, names=names, values=vals, hole=.35), f"Share by {x}")
        ins = f"'{d.iloc[0][names]}' holds the largest share ({100 * d.iloc[0][vals] / d[vals].sum():.1f}%)."
    elif kind in ("Box plot", "Violin plot"):
        if y not in g["numeric"]:
            raise ValueError("Choose a numeric column for y.")
        fn = px.box if kind == "Box plot" else px.violin
        kw = {"points": "outliers"} if kind == "Box plot" else {"box": True}
        fig = _style(fn(df, x=x, y=y, color=color or x, **kw), f"{y}" + (f" by {x}" if x else ""))
        if x:
            m = df.groupby(x)[y].median().sort_values()
            ins = f"Median {y} is highest for '{m.index[-1]}' ({m.iloc[-1]:.4g}) and lowest for '{m.index[0]}' ({m.iloc[0]:.4g})."
        else:
            ins = describe_short(df[y])
    elif kind == "Scatter plot":
        if x not in g["numeric"] or y not in g["numeric"]:
            raise ValueError("Scatter plot needs two numeric columns.")
        fig = _style(px.scatter(df, x=x, y=y, color=color, trendline="ols" if trend else None, opacity=.75), f"{y} vs {x}")
        d = df[[x, y]].dropna()
        r = d[x].corr(d[y]) if len(d) > 2 else np.nan
        ins = f"Pearson r = {r:.3f}: {'strong' if abs(r) >= .6 else 'moderate' if abs(r) >= .4 else 'weak'} {'positive' if r > 0 else 'negative'} linear relationship." if not np.isnan(r) else "Not enough points."
    elif kind == "Line chart":
        if y not in g["numeric"]:
            raise ValueError("Choose a numeric y column.")
        d = df[[x, y] + ([color] if color else [])].dropna().sort_values(x)
        fig = _style(px.line(d, x=x, y=y, color=color, markers=len(d) < 80), f"{y} over {x}")
        ins = f"{y} goes from {d[y].iloc[0]:.4g} to {d[y].iloc[-1]:.4g} (overall {'increase' if d[y].iloc[-1] > d[y].iloc[0] else 'decrease'})." if len(d) > 1 else "Not enough points."
    elif kind == "Correlation heatmap":
        cols = [c for c in (cols or g["numeric"]) if df[c].nunique() > 1]
        if len(cols) < 2:
            raise ValueError("Need at least two numeric columns with variation.")
        cm = df[cols].corr()
        fig = _style(px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto"), "Correlation heatmap")
        iu = np.triu_indices_from(cm, 1)
        k = np.abs(cm.values[iu]).argmax()
        ins = f"Strongest pair: {cm.index[iu[0][k]]} & {cm.columns[iu[1][k]]} (r = {cm.values[iu][k]:.2f})."
    else:
        raise ValueError("Unknown chart type.")
    return fig, ins


def describe_short(s):
    s = s.dropna()
    return f"{s.name}: median {s.median():.4g}, IQR {s.quantile(.25):.4g}-{s.quantile(.75):.4g}." if len(s) else "No data."


def compare_distributions(before, after, col):
    """Overlayed histograms (numeric) or grouped bars (categorical) before vs after cleaning."""
    if col not in before.columns or col not in after.columns:
        raise ValueError("Column no longer exists after cleaning.")
    if pd.api.types.is_numeric_dtype(before[col]) and pd.api.types.is_numeric_dtype(after[col]):
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=before[col], name="Before", opacity=.6, marker_color=PALETTE[1]))
        fig.add_trace(go.Histogram(x=after[col], name="After", opacity=.6, marker_color=PALETTE[0]))
        fig.update_layout(barmode="overlay")
    else:
        b = before[col].astype(str).value_counts().head(15)
        a = after[col].astype(str).value_counts().head(15)
        fig = go.Figure([go.Bar(x=b.index, y=b.values, name="Before", marker_color=PALETTE[1]),
                         go.Bar(x=a.index, y=a.values, name="After", marker_color=PALETTE[0])])
        fig.update_layout(barmode="group")
    return _style(fig, f"{col}: before vs after cleaning")
