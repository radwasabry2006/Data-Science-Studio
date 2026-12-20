"""Machine learning: training, evaluation, ensembles, prediction and clustering.

Design notes (important for correctness):
* Every model is a Pipeline(preprocessing -> estimator); preprocessing is fitted ONLY on training data,
  both in the final fit and inside every cross-validation fold (no data leakage).
* The train/test split happens BEFORE any learning step. Oversampling (if chosen) only touches the training split.
* The number of CV folds chosen by the user is the number used (reduced only if a class is too small; this is reported).
* Models are ranked by cross-validated score when CV is enabled (the test set is then a clean, untouched
  final estimate); otherwise by the test score.
"""
import io
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor, StackingClassifier, StackingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             silhouette_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import DEFAULT_CFG, make_preprocessor, suggest_exclusions

MIN_ROWS = 20
PRIMARY = {"classification": "F1", "regression": "R2"}
SCORING = {"classification": "f1_weighted", "regression": "r2"}


# ------------------------------------------------------------------ problem definition
def detect_problem_type(y):
    s = y.dropna()
    if s.empty:
        return "classification"
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "classification"
    n = s.nunique()
    int_like = bool((s == s.round()).all())
    if n <= 10 and int_like:
        return "classification"
    if int_like and n <= 20 and n / len(s) < .05:
        return "classification"
    return "regression"


def validate_setup(df, target, feats, problem, test_size=.2):
    """Raise ValueError with a clear message when training cannot make sense."""
    if target not in df.columns:
        raise ValueError(f"Target '{target}' is not in the dataset.")
    if not feats:
        raise ValueError("Select at least one feature.")
    if target in feats:
        raise ValueError("The target cannot also be a feature.")
    y = df[target].dropna()
    if len(y) < MIN_ROWS:
        raise ValueError(f"Only {len(y)} row(s) have a target value; at least {MIN_ROWS} are needed to train and test a model.")
    if y.nunique() < 2:
        raise ValueError(f"The target '{target}' has a single value ({y.iloc[0]!r}); there is nothing to learn.")
    if problem == "classification":
        if y.nunique() > 30:
            raise ValueError(f"Target has {y.nunique()} distinct values: too many for classification. Choose regression or another target.")
        vc = y.astype(str).value_counts()
        if vc.min() < 2:
            raise ValueError(f"Class '{vc.idxmin()}' has only {vc.min()} row(s). Merge or remove rare classes in Data Cleaning first.")
        if len(y) * test_size < y.nunique():
            raise ValueError("The test set would be smaller than the number of classes: increase the test size or add data.")
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError(f"Regression needs a numeric target, but '{target}' is {y.dtype}. Convert it in Data Cleaning or choose classification.")
        if np.isinf(y).any():
            raise ValueError("The target contains infinite values.")


# ------------------------------------------------------------------ model zoo
def get_models(problem, seed=42):
    """{name: (estimator, type)}; type is 'Individual' or 'Ensemble (Bagging|Boosting|Stacking)'."""
    if problem == "classification":
        z = {
            "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=seed), "Individual"),
            "Decision Tree": (DecisionTreeClassifier(random_state=seed), "Individual"),
            "KNN": (KNeighborsClassifier(), "Individual"),
            "SVM": (SVC(probability=True, random_state=seed), "Individual"),
            "Naive Bayes": (GaussianNB(), "Individual"),
            "Random Forest": (RandomForestClassifier(n_estimators=150, random_state=seed), "Ensemble (Bagging)"),
            "Bagging": (BaggingClassifier(DecisionTreeClassifier(), n_estimators=30, random_state=seed), "Ensemble (Bagging)"),
            "AdaBoost": (AdaBoostClassifier(n_estimators=100, random_state=seed), "Ensemble (Boosting)"),
            "Gradient Boosting": (GradientBoostingClassifier(random_state=seed), "Ensemble (Boosting)"),
            "Stacking": (StackingClassifier([("lr", LogisticRegression(max_iter=2000)), ("rf", RandomForestClassifier(n_estimators=80, random_state=seed)),
                                             ("dt", DecisionTreeClassifier(max_depth=5, random_state=seed))],
                                            final_estimator=LogisticRegression(max_iter=2000), cv=3), "Ensemble (Stacking)"),
        }
    else:
        z = {
            "Linear Regression": (LinearRegression(), "Individual"),
            "Polynomial Regression (deg 2)": (Pipeline([("poly", PolynomialFeatures(2, include_bias=False)), ("ridge", Ridge(alpha=1.0))]), "Individual"),
            "Ridge": (Ridge(), "Individual"),
            "Decision Tree": (DecisionTreeRegressor(random_state=seed), "Individual"),
            "KNN": (KNeighborsRegressor(), "Individual"),
            "SVR": (SVR(), "Individual"),
            "Random Forest": (RandomForestRegressor(n_estimators=150, random_state=seed), "Ensemble (Bagging)"),
            "Bagging": (BaggingRegressor(DecisionTreeRegressor(), n_estimators=30, random_state=seed), "Ensemble (Bagging)"),
            "AdaBoost": (AdaBoostRegressor(n_estimators=100, random_state=seed), "Ensemble (Boosting)"),
            "Gradient Boosting": (GradientBoostingRegressor(random_state=seed), "Ensemble (Boosting)"),
            "Stacking": (StackingRegressor([("ridge", Ridge()), ("rf", RandomForestRegressor(n_estimators=80, random_state=seed)),
                                            ("dt", DecisionTreeRegressor(max_depth=5, random_state=seed))],
                                           final_estimator=Ridge(), cv=3), "Ensemble (Stacking)"),
        }
    return z


def default_model_selection(problem, n_rows):
    names = list(get_models(problem))
    if n_rows > 8000:
        names = [m for m in names if m not in ("SVM", "SVR", "KNN", "Stacking")]
    return names


GRIDS = {
    "Logistic Regression": {"C": [0.1, 1, 10]}, "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_leaf": [1, 5]},
    "KNN": {"n_neighbors": [3, 5, 9]}, "SVM": {"C": [0.5, 1, 5]}, "SVR": {"C": [0.5, 1, 5]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-8, 1e-7]}, "Ridge": {"alpha": [0.1, 1, 10]},
    "Random Forest": {"n_estimators": [100, 200], "max_depth": [None, 10]},
    "Gradient Boosting": {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
    "AdaBoost": {"n_estimators": [50, 100], "learning_rate": [0.5, 1.0]}, "Bagging": {"n_estimators": [10, 30]},
    "Polynomial Regression (deg 2)": {"ridge__alpha": [0.1, 1, 10]},
}


# ------------------------------------------------------------------ helpers
def _oversample(X, y, seed):
    """Random oversampling of minority classes (TRAIN split only)."""
    counts = pd.Series(y).value_counts()
    rng = np.random.RandomState(seed)
    idx = []
    for cls, n in counts.items():
        pos = np.where(np.asarray(y) == cls)[0]
        idx.extend(pos)
        if n < counts.max():
            idx.extend(rng.choice(pos, counts.max() - n, replace=True))
    idx = np.array(idx)
    return X.iloc[idx].reset_index(drop=True), np.asarray(y)[idx]


def _metrics(problem, y_true, pred, proba, n_classes):
    if problem == "classification":
        m = {"Accuracy": accuracy_score(y_true, pred),
             "Precision": precision_score(y_true, pred, average="weighted", zero_division=0),
             "Recall": recall_score(y_true, pred, average="weighted", zero_division=0),
             "F1": f1_score(y_true, pred, average="weighted", zero_division=0), "AUC": np.nan}
        if proba is not None:
            try:
                m["AUC"] = roc_auc_score(y_true, proba[:, 1]) if n_classes == 2 else \
                    roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=list(range(n_classes)))
            except Exception:
                pass
        return m
    mse = mean_squared_error(y_true, pred)
    return {"MAE": mean_absolute_error(y_true, pred), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, pred)}


def _roc(y_true, proba, n_classes):
    out = {}
    if proba is None:
        return out
    try:
        if n_classes == 2:
            f, t, _ = roc_curve(y_true, proba[:, 1])
            out["positive class"] = (f, t)
        else:
            for k in range(n_classes):
                yk = (y_true == k).astype(int)
                if yk.sum() and (1 - yk).sum():
                    f, t, _ = roc_curve(yk, proba[:, k])
                    out[k] = (f, t)
    except Exception:
        pass
    return out


# ------------------------------------------------------------------ training
def train_models(df, target, feats, problem, chosen, cfg=None, test_size=.2, tune=False, tune_cv=3,
                 cv_folds=3, seed=42, progress=None):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    feats = [f for f in feats if f != target]
    validate_setup(df, target, feats, problem, test_size)
    if not chosen:
        raise ValueError("Select at least one model.")
    d = df.dropna(subset=[target]).reset_index(drop=True)
    excl = dict(suggest_exclusions(d, target))
    dropped = [(f, excl[f]) for f in feats if f in excl and excl[f] in ("all values missing", "constant column (no information)")]
    feats = [f for f in feats if f not in dict(dropped)]
    if not feats:
        raise ValueError("No usable features remain (all selected columns are empty or constant).")
    X, y_raw = d[feats], d[target]
    classes = None
    if problem == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
        classes = list(le.classes_)
    else:
        y = y_raw.astype(float).values
    notes = []
    strat = y if problem == "classification" else None
    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    except ValueError:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed)
        notes.append("Stratified split was impossible; a random split was used.")
    if len(Xtr) < 10:
        raise ValueError(f"Training set has only {len(Xtr)} rows: the dataset is too small to train models.")
    n_cls = len(classes) if classes else 0

    # effective CV folds (user choice respected; reduced only when classes are too small)
    folds = int(cv_folds or 0)
    if folds >= 2:
        cap = int(np.bincount(ytr).min()) if problem == "classification" else len(ytr)
        if cap < folds:
            notes.append(f"CV folds reduced from {folds} to {max(cap, 0)} because the smallest class has only {cap} training rows.")
            folds = cap
    cv = None
    if folds >= 2:
        cv = (StratifiedKFold(folds, shuffle=True, random_state=seed) if problem == "classification"
              else KFold(folds, shuffle=True, random_state=seed))
    tune_folds = int(tune_cv)
    if problem == "classification":
        tune_folds = max(2, min(tune_folds, int(np.bincount(ytr).min())))
    tune_cv_obj = (StratifiedKFold(tune_folds, shuffle=True, random_state=seed) if problem == "classification"
                   else KFold(max(2, tune_folds), shuffle=True, random_state=seed))

    use_oversampling = cfg["balance"] == "oversample" and problem == "classification"
    n_out = len(make_preprocessor(Xtr, cfg, problem).fit(Xtr, ytr).get_feature_names_out())

    zoo = get_models(problem, seed)
    scoring, primary = SCORING[problem], PRIMARY[problem]
    rows, models, preds, probas, errors, params = [], {}, {}, {}, {}, {}
    for i, name in enumerate(chosen):
        if progress:
            progress(i / len(chosen), f"Training {name} ({i + 1}/{len(chosen)}) ...")
        try:
            if name.startswith("Polynomial") and n_out > 40:
                raise ValueError(f"skipped: {n_out} features after encoding would explode with polynomial terms (use feature selection).")
            est = clone(zoo[name][0])
            if cfg["balance"] == "class_weight" and problem == "classification" and "class_weight" in est.get_params():
                est.set_params(class_weight="balanced")
            prep = make_preprocessor(Xtr, cfg, problem)
            if use_oversampling:
                # Sampling is fitted independently inside each training fold. Flatten
                # the preprocessing steps because imbalanced-learn Pipeline does not
                # accept a nested sklearn Pipeline as an intermediate step.
                steps = [("oversample", RandomOverSampler(random_state=seed))]
                steps.extend(prep.steps)
                steps.append(("model", est))
                pipe = ImbPipeline(steps)
            else:
                pipe = Pipeline([("prep", prep), ("model", est)])
            t0 = time.time()
            best_p = None
            if tune and name in GRIDS:
                gs = GridSearchCV(pipe, {f"model__{k}": v for k, v in GRIDS[name].items()}, cv=tune_cv_obj, scoring=scoring, n_jobs=1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gs.fit(Xtr, ytr)
                pipe, best_p = gs.best_estimator_, {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(Xtr, ytr)
            fit_time = time.time() - t0
            cv_mean = cv_std = np.nan
            if cv is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sc = cross_val_score(clone(pipe), Xtr, ytr, cv=cv, scoring=scoring, n_jobs=1)
                cv_mean, cv_std = float(sc.mean()), float(sc.std())
            pred = pipe.predict(Xte)
            proba = pipe.predict_proba(Xte) if problem == "classification" and hasattr(pipe, "predict_proba") else None
            m = _metrics(problem, yte, pred, proba, n_cls)
            train_score = _metrics(problem, ytr, pipe.predict(Xtr), None, n_cls)[primary]
            row = {"Model": name, "Type": zoo[name][1], **m, "Train " + primary: train_score,
                   "CV mean": cv_mean, "CV std": cv_std, "Fit time (s)": fit_time}
            rows.append(row)
            models[name], preds[name], probas[name], params[name] = pipe, pred, proba, best_p
        except Exception as e:
            errors[name] = str(e)
    if not rows:
        raise ValueError("All selected models failed: " + "; ".join(f"{k}: {v}" for k, v in errors.items()))
    tbl = pd.DataFrame(rows)
    use_cv = cv is not None
    tbl["Ranking score"] = tbl["CV mean"] if use_cv else tbl[primary]
    ascending = False
    tbl = tbl.sort_values(["Ranking score", primary], ascending=[ascending, ascending]).reset_index(drop=True)
    tbl.insert(0, "Rank", range(1, len(tbl) + 1))
    basis = (f"{folds}-fold cross-validated {primary} on the training split (the test set stays an untouched final check)"
             if use_cv else f"{primary} on the test split (enable cross-validation for a more reliable ranking)")
    cms = {n: confusion_matrix(yte, p, labels=list(range(n_cls))) for n, p in preds.items()} if problem == "classification" else {}
    return dict(table=tbl, best_model=tbl.iloc[0]["Model"], primary_metric=primary, problem=problem, target=target,
                features=feats, dropped=dropped, n_train=len(Xtr), n_test=len(Xte), models=models, preds=preds,
                probas=probas, y_test=yte, X_test=Xte, classes=classes, cms=cms, cfg=cfg, rank_basis=basis,
                cv_folds_requested=int(cv_folds or 0), cv_folds_used=folds if use_cv else 0, tuned=bool(tune),
                best_params=params, errors=errors, notes=notes, seed=seed, test_size=test_size,
                roc={n: _roc(yte, p, n_cls) for n, p in probas.items()} if problem == "classification" else {},
                feature_dtypes={f: bool(pd.api.types.is_numeric_dtype(X[f]) and not pd.api.types.is_bool_dtype(X[f])) for f in feats})


def compare_preprocessing(df, target, feats, problem, model_name, configs, test_size=0.2, cv_folds=5, seed=42, progress=None):
    """Compare multiple preprocessing configs using the exact same model and data split.

    configs: list of dicts, each like {"label": "Standard + Median", "cfg": {...}}
    """
    rows = []
    primary = PRIMARY[problem]
    for i, item in enumerate(configs):
        label = item["label"]
        cfg = {**DEFAULT_CFG, **item["cfg"]}
        if progress:
            progress(i / max(len(configs), 1), f"Testing preprocessing: {label} ({i + 1}/{len(configs)}) ...")
        try:
            res = train_models(
                df, target, feats, problem,
                chosen=[model_name],
                cfg=cfg,
                test_size=test_size,
                tune=False,
                cv_folds=cv_folds,
                seed=seed,
            )
            r = res["table"].iloc[0]
            row = {
                "Preprocessing": label,
                "Scaler": cfg["scaler"],
                "Encoding": cfg["encoding"],
                "Impute": cfg["num_impute"],
                "Selection": cfg["selection"],
                "Balance": cfg["balance"],
                primary: r[primary],
                "CV mean": r["CV mean"],
                "CV std": r["CV std"],
                "Fit time (s)": r["Fit time (s)"],
            }
            if problem == "classification":
                row["Accuracy"] = r["Accuracy"]
                row["Precision"] = r["Precision"]
                row["Recall"] = r["Recall"]
            else:
                row["MAE"] = r["MAE"]
                row["RMSE"] = r["RMSE"]
            rows.append(row)
        except Exception as e:
            rows.append({"Preprocessing": label, "Error": str(e)})
    out = pd.DataFrame(rows)
    if primary in out.columns:
        sort_col = "CV mean" if cv_folds >= 2 and "CV mean" in out.columns and out["CV mean"].notna().any() else primary
        out = out.sort_values(by=sort_col, ascending=False).reset_index(drop=True)
    return out


def ensemble_summary(res):
    t = res["table"]
    ind, ens = t[t["Type"] == "Individual"], t[t["Type"] != "Individual"]
    if ind.empty or ens.empty:
        return None
    bi, be = ind.iloc[0], ens.iloc[0]
    p = res["primary_metric"]
    diff = be["Ranking score"] - bi["Ranking score"]
    better = diff > 1e-9
    unit = "" if res["problem"] == "regression" else ""
    txt = (f"Best ensemble: **{be['Model']}** ({be['Ranking score']:.4f}) vs best individual model: **{bi['Model']}** ({bi['Ranking score']:.4f}) "
           f"on {p}. ")
    if better:
        txt += f"Ensemble learning improved the result by {diff:+.4f}. Combining many models reduces variance (bagging) or bias (boosting)."
    else:
        txt += ("Ensemble learning did NOT improve the result on this dataset: a simple model already captures the pattern, so extra complexity "
                "(longer training, less interpretability) brings no benefit.")
    return dict(best_individual=bi["Model"], best_ensemble=be["Model"], delta=float(diff), improved=bool(better), text=txt)


def explain_best(res):
    t, p = res["table"], res["primary_metric"]
    b = t.iloc[0]
    L = [f"**{b['Model']}** ranks first by {res['rank_basis']}: {b['Ranking score']:.4f}."]
    if len(t) > 1:
        L.append(f"It beats the runner-up ({t.iloc[1]['Model']}) by {b['Ranking score'] - t.iloc[1]['Ranking score']:.4f}.")
    if not np.isnan(b["CV std"]):
        L.append(f"Cross-validation standard deviation is {b['CV std']:.4f}: " + ("stable across folds." if b["CV std"] < .03 else "performance varies between folds, so the ranking is less certain."))
    gap = b["Train " + p] - b[p]
    L.append(f"Train {p} = {b['Train ' + p]:.4f} vs test {p} = {b[p]:.4f} (gap {gap:+.4f}): " +
             ("little sign of over-fitting." if gap < .08 else "a noticeable gap suggests over-fitting; consider tuning, more data or simpler models."))
    if res["problem"] == "classification":
        L.append(f"Accuracy {b['Accuracy']:.3f}, precision {b['Precision']:.3f}, recall {b['Recall']:.3f}." + ("" if np.isnan(b["AUC"]) else f" AUC {b['AUC']:.3f}."))
        L.append("F1 (weighted) is used instead of plain accuracy because it stays meaningful when classes are imbalanced.")
    else:
        L.append(f"RMSE {b['RMSE']:.4g} and MAE {b['MAE']:.4g} are in the same units as `{res['target']}`; R2 shows the share of variance explained.")
    return L


def limitations(res):
    L = [f"Results come from a single train/test split ({res['n_train']} / {res['n_test']} rows, seed {res['seed']}); a different split may change the ranking slightly.",
         "Models learn associations, not causes; deploying on data with a different distribution can reduce accuracy."]
    if res["n_train"] < 500:
        L.append("The dataset is small, so metrics have wide uncertainty.")
    if not res["tuned"]:
        L.append("Hyper-parameter tuning was not used; tuned models may perform better.")
    if res["problem"] == "classification":
        vc = np.bincount(res["y_test"])
        if len(vc) > 1 and vc.min() < .2 * vc.max():
            L.append("Classes are imbalanced; check per-class recall in the confusion matrix.")
    L.extend(res.get("notes", []))
    return L


def feature_importance(res, name=None, n_repeats=5):
    """Permutation importance on the test split, computed on the RAW columns (works for every model)."""
    name = name or res["best_model"]
    pipe = res["models"][name]
    X, y = res["X_test"], res["y_test"]
    if len(X) > 1500:
        idx = np.random.RandomState(0).choice(len(X), 1500, replace=False)
        X, y = X.iloc[idx], y[idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = permutation_importance(pipe, X, y, scoring=SCORING[res["problem"]], n_repeats=n_repeats, random_state=0, n_jobs=1)
    return (pd.DataFrame({"feature": res["features"], "importance": r.importances_mean, "std": r.importances_std})
            .sort_values("importance", ascending=False).reset_index(drop=True))


# ------------------------------------------------------------------ prediction & persistence
def predict(res, name, new_df):
    """Predict on new data using the SAME fitted preprocessing pipeline used during training."""
    feats = res["features"]
    missing = [f for f in feats if f not in new_df.columns]
    if missing:
        raise ValueError(f"The new data is missing required column(s): {', '.join(missing)}")
    X = new_df[feats].copy()
    for f, is_num in res["feature_dtypes"].items():
        if is_num:
            X[f] = pd.to_numeric(X[f], errors="coerce")
    pipe = res["models"][name]
    p = pipe.predict(X)
    out = new_df.copy()
    if res["problem"] == "classification":
        out["prediction"] = [res["classes"][int(i)] for i in p]
        if hasattr(pipe, "predict_proba"):
            pr = pipe.predict_proba(X)
            out["confidence"] = pr.max(axis=1).round(4)
            for k, c in enumerate(res["classes"]):
                out[f"P({c})"] = pr[:, k].round(4)
    else:
        out["prediction"] = p
    return out


def make_bundle(res, name):
    buf = io.BytesIO()
    joblib.dump(dict(pipeline=res["models"][name], features=res["features"], target=res["target"], problem=res["problem"],
                     classes=res["classes"], cfg=res["cfg"], model_name=name, metrics=res["table"].set_index("Model").loc[name].to_dict(),
                     sklearn_version=sklearn.__version__), buf)
    return buf.getvalue()


# ------------------------------------------------------------------ clustering
def _cluster_matrix(df, feats, scaler="standard"):
    bad = [f for f in feats if not pd.api.types.is_numeric_dtype(df[f])]
    if bad:
        raise ValueError(f"Clustering needs numeric features; remove or encode: {', '.join(bad)}")
    d = df[feats].replace([np.inf, -np.inf], np.nan).dropna(how="all")
    d = d.loc[:, d.notna().any()]
    if d.shape[1] == 0 or len(d) < 10:
        raise ValueError("Not enough numeric data to cluster (need >= 10 rows and at least one non-empty numeric column).")
    X = SimpleImputer(strategy="median").fit_transform(d)
    sc = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler()}.get(scaler)
    if sc is not None:
        X = sc.fit_transform(X)
    return X, d.index, list(d.columns)


def suggest_eps(X, min_samples=5):
    k = min(int(min_samples), len(X) - 1)
    dist, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return round(float(np.percentile(dist[:, -1], 90)), 3)


def elbow_analysis(df, feats, kmin=2, kmax=10, scaler="standard"):
    X, _, _ = _cluster_matrix(df, feats, scaler)
    rows = []
    for k in range(kmin, min(kmax, len(X) - 1) + 1):
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def run_clustering(df, feats, algo="K-Means", k=3, eps=.5, min_samples=5, linkage="ward", scaler="standard"):
    X, idx, used = _cluster_matrix(df, feats, scaler)
    if algo == "Hierarchical" and len(X) > 4000:
        raise ValueError("Hierarchical clustering is limited to 4,000 rows; use K-Means or DBSCAN, or sample the data.")
    if algo == "K-Means":
        labels = KMeans(k, n_init=10, random_state=0).fit_predict(X)
    elif algo == "DBSCAN":
        labels = DBSCAN(eps=eps, min_samples=int(min_samples)).fit_predict(X)
    else:
        labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(X)
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    sil = db = np.nan
    if n_clusters >= 2 and mask.sum() > n_clusters:
        sil = float(silhouette_score(X[mask], labels[mask]))
        db = float(davies_bouldin_score(X[mask], labels[mask]))
    pc = PCA(n_components=min(2, X.shape[1])).fit(X)
    Z = pc.transform(X)
    coords = pd.DataFrame({"PC1": Z[:, 0], "PC2": Z[:, 1] if Z.shape[1] > 1 else 0.0, "cluster": labels.astype(str)}, index=idx)
    prof = df.loc[idx, used].assign(cluster=labels).groupby("cluster").agg(["mean"]).round(3)
    prof.columns = [c[0] for c in prof.columns]
    prof.insert(0, "size", pd.Series(labels).value_counts().sort_index().values)
    return dict(labels=pd.Series(labels, index=idx), n_clusters=n_clusters, n_noise=int((~mask).sum()), silhouette=sil,
                davies_bouldin=db, coords=coords, profile=prof.reset_index(), algo=algo, feats=used,
                explained=[float(v) for v in pc.explained_variance_ratio_])
