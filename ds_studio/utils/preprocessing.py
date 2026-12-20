"""Configurable preprocessing. All learned transformations live inside an sklearn Pipeline, so they are
fitted on the training split only (no data leakage) and re-applied identically at prediction time."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from .data_loader import column_groups

DEFAULT_CFG = dict(scaler="standard", encoding="onehot", num_impute="median", selection="none",
                   percentile=50, balance="none", max_categories=15)


class FramePrep(BaseEstimator, TransformerMixin):
    """Stateless-ish type normaliser: expands datetime columns, casts numerics to float, categoricals to str."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_in_ = list(X.columns)
        self.dt_cols_ = [c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])]
        self.columns_out_ = list(self.transform(X.head(2)).columns)
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_out_, dtype=object)

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {}
        for c in self.columns_in_:
            s = X[c] if c in X.columns else pd.Series(np.nan, index=X.index)
            if c in self.dt_cols_:
                d = pd.to_datetime(s, errors="coerce")
                out[f"{c}_year"] = d.dt.year.astype("float64")
                out[f"{c}_month"] = d.dt.month.astype("float64")
                out[f"{c}_dayofweek"] = d.dt.dayofweek.astype("float64")
            elif pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
                out[c] = s.map(lambda v: v if pd.isna(v) else str(v)).astype(object)
            else:
                out[c] = pd.to_numeric(s, errors="coerce").astype("float64")
        return pd.DataFrame(out, index=X.index)


def _scaler(name):
    return {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler()}.get(name)


def make_preprocessor(X, cfg, problem="classification"):
    """Build the preprocessing pipeline for the columns of X."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    frame = FramePrep().fit(X)
    Z = frame.transform(X.head(5))
    num = Z.select_dtypes(include="number").columns.tolist()
    cat = [c for c in Z.columns if c not in num]
    num_steps = [("impute", SimpleImputer(strategy=cfg["num_impute"], keep_empty_features=True))]
    if _scaler(cfg["scaler"]) is not None:
        num_steps.append(("scale", _scaler(cfg["scaler"])))
    if cfg["encoding"] == "label":
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        enc = OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                            max_categories=int(cfg["max_categories"]))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True, fill_value="missing")),
                 ("encode", enc)]
    ct = ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", Pipeline(cat_steps), cat)],
                           sparse_threshold=0, verbose_feature_names_out=False)
    steps = [("frame", frame), ("columns", ct)]
    if cfg["selection"] == "variance":
        steps.append(("select", VarianceThreshold(0.0)))
    elif cfg["selection"] == "percentile":
        steps.append(("select", SelectPercentile(f_classif if problem == "classification" else f_regression,
                                                 percentile=int(cfg["percentile"]))))
    return Pipeline(steps)


def describe_cfg(cfg, problem=None):
    c = {**DEFAULT_CFG, **(cfg or {})}
    L = []
    L.append({"standard": "StandardScaler (mean 0, std 1): needed by distance/gradient based models (KNN, SVM, Logistic/Linear); harmless for trees.",
              "minmax": "MinMaxScaler (0-1): keeps the shape of the distribution, sensitive to outliers.",
              "robust": "RobustScaler (median/IQR): robust when the data still contains outliers.",
              "none": "No scaling: only appropriate for tree-based models."}[c["scaler"]])
    if c["encoding"] == "onehot":
        L.append(f"One-Hot Encoding (max {c['max_categories']} categories per column, rarer ones grouped as 'infrequent'): no artificial order between categories and controlled width for high-cardinality columns.")
    else:
        L.append("Label/Ordinal Encoding: WARNING - it imposes a numeric order on categories that may not exist; use it only for truly ordinal columns or tree-based models.")
    L.append(f"Remaining missing numeric values are imputed with the {c['num_impute'].replace('_', ' ')}; categorical ones with the most frequent value (learned from the training split only).")
    L.append({"none": "No feature selection.", "variance": "Features with zero variance are removed (learned on training split).",
              "percentile": f"Only the top {c['percentile']}% features by univariate F-test are kept (computed on the training split only)."}[c["selection"]])
    if problem == "classification" or problem is None:
        L.append({"none": "No imbalance handling.", "class_weight": "Balanced class weights (where the model supports them).",
                  "oversample": "Random oversampling is applied only to each training fold (and the final training split); validation and test data are never resampled."}[c["balance"]])
    L.append("Datetime columns are expanded to year / month / day-of-week; free-text, ID-like, constant and fully-missing columns are excluded.")
    return L


def suggest_exclusions(df, target=None):
    """Columns that normally should not be model features, with the reason."""
    out = []
    n = len(df)
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        nn = s.dropna()
        if nn.empty:
            out.append((c, "all values missing"))
        elif nn.nunique() <= 1:
            out.append((c, "constant column (no information)"))
        elif s.isna().mean() > .6:
            out.append((c, f"{100 * s.isna().mean():.0f}% missing"))
        elif pd.api.types.is_integer_dtype(s) and nn.nunique() == n and n > 20 and (nn.is_monotonic_increasing or "id" in c.lower()):
            out.append((c, "looks like an identifier (unique, sequential)"))
        elif not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            ss = nn.astype(str)
            if nn.nunique() / max(len(nn), 1) > .95 and len(nn) > 20:
                out.append((c, "identifier-like: almost every value is unique"))
            elif ss.str.len().mean() > 40 and nn.nunique() / max(len(nn), 1) > .5:
                out.append((c, "free text: needs NLP techniques, not suitable for basic encoding"))
    return out


def auto_feature_engineering(df, target=None, datetime_parts=True, log_skewed=True, skew_thr=1.5, ratios=False):
    """Create new columns. Returns (new_df, list_of_created_columns)."""
    new, created = df.copy(), []
    g = column_groups(new)
    if datetime_parts:
        for c in g["datetime"]:
            for part, fn in (("year", lambda s: s.dt.year), ("month", lambda s: s.dt.month), ("weekday", lambda s: s.dt.dayofweek)):
                nm = f"{c}_{part}"
                if nm not in new.columns and new[c].notna().any():
                    new[nm] = fn(new[c])
                    created.append(nm)
    if log_skewed:
        for c in g["numeric"]:
            if c == target:
                continue
            s = new[c].dropna()
            if len(s) > 10 and s.min() >= 0 and s.nunique() > 10 and abs(s.skew()) > skew_thr and f"{c}_log" not in new.columns:
                new[f"{c}_log"] = np.log1p(new[c])
                created.append(f"{c}_log")
    if ratios:
        pos = [c for c in g["numeric"] if c != target and new[c].dropna().gt(0).all() and new[c].nunique() > 5][:4]
        for i, a in enumerate(pos):
            for b in pos[i + 1:]:
                nm = f"{a}_per_{b}"
                if nm not in new.columns:
                    new[nm] = new[a] / new[b]
                    created.append(nm)
    return new, created


def preview_transform(df, target, cfg, problem=None):
    """Transformed matrix preview (fitted on all rows: preview only, never used for training)."""
    X = df.drop(columns=[target]) if target else df
    drop = [c for c, _ in suggest_exclusions(df, target) if c in X.columns]
    X = X.drop(columns=drop)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns.")
    y = df[target] if target else None
    prob = problem or "classification"
    pipe = make_preprocessor(X, cfg, prob)
    if cfg.get("selection") == "percentile":
        if y is None:
            raise ValueError("Select a target to preview F-test feature selection.")
        keep = y.notna()
        yy = pd.factorize(y[keep])[0] if prob == "classification" else y[keep]
        Z = pipe.fit_transform(X[keep], yy)
    else:
        Z = pipe.fit_transform(X)
    names = pipe.get_feature_names_out()
    return pd.DataFrame(Z, columns=names).head(50), Z.shape
