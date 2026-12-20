"""Run:  pytest -q      (covers edge cases, leakage, CV folds, dataset independence, stale-results invalidation)."""
import io
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import cleaning as C  # noqa: E402
from utils import ml  # noqa: E402
from utils.data_loader import list_sheets, load_file  # noqa: E402
from utils.preprocessing import DEFAULT_CFG, make_preprocessor  # noqa: E402

S = os.path.join(ROOT, "sample_data")


def feats(df, t):
    return [c for c in df.columns if c != t]


# ------------------------------------------------------------------ loading / edge cases
def _f(text, name):
    b = io.BytesIO(text if isinstance(text, bytes) else text.encode())
    b.name = name
    return b


def test_empty_file():
    with pytest.raises(ValueError, match="empty"):
        load_file(_f("", "x.csv"))


def test_header_only_file():
    with pytest.raises(ValueError):
        load_file(_f("a,b,c\n", "x.csv"))


def test_unsupported_type():
    with pytest.raises(ValueError, match="Unsupported"):
        load_file(_f("x", "x.pdf"))


def test_single_column_dataset_loads_and_ml_refuses():
    df, _ = load_file(_f("a\n1\n2\n3\n", "one.csv"))
    assert df.shape[1] == 1
    with pytest.raises(ValueError):
        ml.validate_setup(df, "a", [], "regression")


def test_excel_multiple_sheets():
    p = os.path.join(S, "house_prices_sample.xlsx")
    assert len(list_sheets(p)) == 2
    df, _ = load_file(p, "listings")
    assert "price" in df.columns


def test_separator_and_encoding_detection():
    df, _ = load_file(_f("a;b\n1;x\n2;y\n", "semi.csv"))
    assert list(df.columns) == ["a", "b"]


def test_all_missing_column_is_dropped_from_training_not_crash():
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"x": rng.rand(80), "empty": np.nan, "y": rng.rand(80) * 3})
    r = ml.train_models(df, "y", ["x", "empty"], "regression", ["Linear Regression"], cv_folds=3)
    assert ("empty", "all values missing") in r["dropped"]


def test_target_with_single_value():
    df = pd.DataFrame({"x": range(50), "y": ["a"] * 50})
    with pytest.raises(ValueError, match="single value"):
        ml.train_models(df, "y", ["x"], "classification", ["Decision Tree"])


def test_dataset_too_small():
    df = pd.DataFrame({"x": range(8), "y": [0, 1] * 4})
    with pytest.raises(ValueError, match="at least"):
        ml.train_models(df, "y", ["x"], "classification", ["Decision Tree"])


def test_classification_on_continuous_target():
    df = pd.DataFrame({"x": range(100), "y": np.random.RandomState(1).rand(100)})
    assert ml.detect_problem_type(df["y"]) == "regression"
    with pytest.raises(ValueError, match="too many"):
        ml.train_models(df, "y", ["x"], "classification", ["Decision Tree"])


def test_regression_on_text_target():
    df = pd.DataFrame({"x": range(60), "y": ["a", "b", "c"] * 20})
    with pytest.raises(ValueError, match="numeric target"):
        ml.train_models(df, "y", ["x"], "regression", ["Linear Regression"])


def test_rare_class_message():
    df = pd.DataFrame({"x": range(60), "y": ["a"] * 30 + ["b"] * 29 + ["c"]})
    with pytest.raises(ValueError, match="Class 'c'"):
        ml.train_models(df, "y", ["x"], "classification", ["Decision Tree"])


def test_unparseable_text_and_dates_do_not_crash_training():
    rng = np.random.RandomState(2)
    n = 120
    df = pd.DataFrame({"num": rng.rand(n), "when": pd.date_range("2023-01-01", periods=n, freq="D"),
                       "note": [f"free text {i} " * 8 for i in range(n)],
                       "cat": rng.choice(list("abc"), n), "y": rng.choice(["p", "q"], n)})
    r = ml.train_models(df, "y", ["num", "when", "note", "cat"], "classification", ["Logistic Regression", "Random Forest"], cv_folds=3)
    assert len(r["table"]) == 2
    out = ml.predict(r, "Random Forest", df.head(3))
    assert len(out) == 3


# ------------------------------------------------------------------ ML correctness
def _iris():
    from sklearn.datasets import load_iris
    return load_iris(as_frame=True).frame


@pytest.mark.parametrize("k", [3, 5, 10])
def test_cv_folds_selected_are_used(k):
    df = _iris()
    r = ml.train_models(df, "target", feats(df, "target"), "classification", ["Decision Tree"], cv_folds=k)
    assert r["cv_folds_used"] == k and r["cv_folds_requested"] == k and not np.isnan(r["table"].loc[0, "CV mean"])


def test_cv_zero_skips_cv():
    df = _iris()
    r = ml.train_models(df, "target", feats(df, "target"), "classification", ["Decision Tree"], cv_folds=0)
    assert r["cv_folds_used"] == 0 and np.isnan(r["table"].loc[0, "CV mean"])


def test_tuning_actually_runs_and_reports_params():
    df = _iris()
    r = ml.train_models(df, "target", feats(df, "target"), "classification", ["Decision Tree", "KNN"], tune=True, cv_folds=3)
    assert r["best_params"]["KNN"] and "n_neighbors" in r["best_params"]["KNN"]


def test_best_model_is_top_ranked_by_cv_score():
    df = _iris()
    r = ml.train_models(df, "target", feats(df, "target"), "classification", list(ml.get_models("classification"))[:6], cv_folds=5)
    t = r["table"]
    assert t.iloc[0]["Model"] == r["best_model"]
    assert t["Ranking score"].is_monotonic_decreasing and t["Ranking score"].equals(t["CV mean"])


def test_ensemble_vs_individual_comparison_present():
    df = _iris()
    r = ml.train_models(df, "target", feats(df, "target"), "classification", ["Logistic Regression", "Random Forest", "AdaBoost"], cv_folds=3)
    es = ml.ensemble_summary(r)
    assert es and es["best_individual"] == "Logistic Regression"


def test_no_data_leakage_preprocessing_fitted_on_train_only():
    rng = np.random.RandomState(3)
    df = pd.DataFrame({"x": np.r_[rng.normal(0, 1, 90), rng.normal(1000, 1, 10)], "y": rng.rand(100)})
    r = ml.train_models(df, "y", ["x"], "regression", ["Linear Regression"], cv_folds=0, test_size=.2, seed=5)
    scaler = r["models"]["Linear Regression"].named_steps["prep"].named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    from sklearn.model_selection import train_test_split
    Xtr, _ = train_test_split(df[["x"]], test_size=.2, random_state=5)
    assert np.isclose(scaler.mean_[0], Xtr["x"].mean()), "scaler must be fitted on the training split only"
    assert not np.isclose(scaler.mean_[0], df["x"].mean())


def test_oversampling_only_touches_train_split():
    rng = np.random.RandomState(4)
    df = pd.DataFrame({"x": rng.rand(200), "y": ["a"] * 180 + ["b"] * 20})
    cfg = {**DEFAULT_CFG, "balance": "oversample"}
    r = ml.train_models(df, "y", ["x"], "classification", ["Decision Tree"], cfg, cv_folds=3)
    assert r["n_train"] == 160 and r["n_test"] == 40           # sizes unchanged: oversampling is internal to the fit


def test_prediction_uses_training_preprocessing_and_checks_columns():
    df = pd.read_csv(os.path.join(S, "NEW_customer_churn_unseen.csv"))
    f = ["subscription", "months_active", "monthly_charge", "support_tickets", "region"]
    r = ml.train_models(df, "churned", f, "classification", ["Logistic Regression", "Random Forest"], cv_folds=3)
    new = df.head(5).drop(columns=["churned"]).copy()
    new.loc[0, "subscription"] = "NeverSeenPlan"           # unseen category must not crash
    out = ml.predict(r, "Logistic Regression", new)
    assert out["prediction"].notna().all()
    with pytest.raises(ValueError, match="missing required"):
        ml.predict(r, "Logistic Regression", new.drop(columns=["region"]))


def test_label_encoding_flagged_in_description():
    from utils.preprocessing import describe_cfg
    assert any("WARNING" in l for l in describe_cfg({**DEFAULT_CFG, "encoding": "label"}))


def test_high_cardinality_is_capped():
    df = pd.DataFrame({"c": [f"v{i % 50}" for i in range(200)], "n": np.arange(200.0)})
    pipe = make_preprocessor(df, {**DEFAULT_CFG, "max_categories": 8}).fit(df)
    assert pipe.transform(df).shape[1] <= 8 + 1


# ------------------------------------------------------------------ dataset independence (brand-new datasets)
@pytest.mark.parametrize("fname,target,problem", [("employee_attrition_sample.csv", "left_company", "classification"),
                                                 ("NEW_customer_churn_unseen.csv", "churned", "classification")])
def test_new_csv_datasets_end_to_end(fname, target, problem):
    df, _ = load_file(os.path.join(S, fname))
    df = C.drop_duplicates(df)[0]
    df = C.standardize_text(df, [c for c in df.columns[~df.dtypes.map(pd.api.types.is_numeric_dtype)] if df[c].nunique() < 15])[0]
    from utils.preprocessing import suggest_exclusions
    ex = {c for c, _ in suggest_exclusions(df, target)}
    r = ml.train_models(df, target, [c for c in df.columns if c != target and c not in ex], problem,
                        ["Logistic Regression", "Random Forest", "Gradient Boosting"], cv_folds=3)
    assert r["table"]["F1"].max() > .5


def test_excel_regression_end_to_end():
    df, _ = load_file(os.path.join(S, "house_prices_sample.xlsx"), "listings")
    r = ml.train_models(df, "price", feats(df, "price"), "regression", ["Linear Regression", "Random Forest", "Stacking"], cv_folds=3)
    assert r["table"]["R2"].max() > .5      # sample has injected outliers/missing values, so R2 is moderate


# ------------------------------------------------------------------ cleaning
def test_cleaning_ops_do_not_mutate_input():
    df, _ = load_file(os.path.join(S, "employee_attrition_sample.csv"))
    snap = df.copy()
    C.handle_missing(df, "median", ["age"])
    C.drop_duplicates(df)
    C.handle_outliers(df, ["monthly_income"], "iqr", None, "cap")
    C.standardize_text(df, ["department"])
    pd.testing.assert_frame_equal(df, snap)


def test_cleaning_fixes_messy_sample():
    df, _ = load_file(os.path.join(S, "employee_attrition_sample.csv"))
    assert C.quality_snapshot(df)["duplicates"] > 0 and len(C.find_inconsistencies(df)) > 0
    d = C.drop_duplicates(df)[0]
    d = C.standardize_text(d, ["department", "overtime"])[0]
    assert set(d["department"].dropna().unique()) == {"sales", "it", "hr", "finance", "support"}
    assert d["overtime"].isna().sum() >= 10                     # N/A became real missing values
    assert C.quality_snapshot(d)["duplicates"] == 0


# ------------------------------------------------------------------ UI state: stale results are cleared
def test_changing_data_clears_old_ml_results():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
    sel = [s for s in at.sidebar.selectbox if s.label == "Sample"][0]
    sel.set_value("Iris (classification)").run()
    at.sidebar.button[[b.label for b in at.sidebar.button].index("Load sample")].click().run()
    at.sidebar.radio[0].set_value("Machine Learning").run()
    [b for b in at.button if b.label == "Train models"][0].click().run()
    assert at.session_state.ml is not None
    v = at.session_state.data_version
    # real commit() path: Data Cleaning -> Columns -> drop a column
    at.sidebar.radio[0].set_value("Data Cleaning").run()
    tabs_cols = [m for m in at.multiselect if m.label == "Columns to drop"]
    tabs_cols[0].set_value(["sepal width (cm)"]).run()
    [b for b in at.button if b.label == "Drop columns"][0].click().run()
    assert at.session_state.ml is None and at.session_state.importance is None and at.session_state.cluster is None
    assert at.session_state.data_version > v
    assert "retrain" in " ".join(w.value for w in at.warning).lower()
    # Undo must also invalidate (results trained on the dropped-column data must not survive)
    [b for b in at.sidebar.button if b.label == "Undo"][0].click().run()
    assert at.session_state.ml is None and at.session_state.df.shape[1] == 5
