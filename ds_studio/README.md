# Data Analysis & Machine Learning Studio

A dataset-independent Streamlit application: upload any CSV / Excel file, then explore, clean, visualise,
preprocess, model (individual **and ensemble** models), predict, cluster and export a PDF report - without changing the code.

## Install & run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python make_samples.py                                   # (re)creates the messy demo datasets in sample_data/
streamlit run app.py
```
Run the tests: `pytest -q`

## Project structure
```
app.py                  Streamlit UI (8 pages) + state handling
utils/data_loader.py    CSV/Excel loading (encoding/separator detection, multi-sheet), profiling
utils/cleaning.py       missing values, duplicates, outliers (IQR / Z-score), types, text, inconsistencies, impact preview
utils/eda.py            statistics, correlations, group-by, statistical tests, outlier impact, insights
utils/viz.py            Plotly charts + auto-generated insight sentence, before/after comparison
utils/preprocessing.py  scaling / encoding / selection / imbalance / feature engineering (sklearn Pipelines)
utils/ml.py             training, CV, tuning, ensembles, evaluation, prediction, clustering, model bundles
utils/report.py         PDF report
tests/test_project.py   edge cases, leakage, CV folds, new-dataset end-to-end, stale-results invalidation
make_samples.py         generates messy demo data incl. a brand-new "unseen" dataset
```

## Pages -> requirements
| Page | Covers |
|---|---|
| Dashboard | KPIs, quality score, automatic insights, progress |
| Data Explorer | dimensions, types, first/last rows, numeric & categorical stats, search/filter |
| Data Cleaning | missing / duplicates / outliers / types / text / drop columns; **preview of impact before applying**; log; before-vs-after comparison; Undo / Reset |
| Exploratory Analysis | univariate, bivariate (+ statistical test), multivariate, correlation, group-by, outlier impact, normality, before/after distributions |
| Visualization | 9 chart types, column selection, interactive filters, per-chart insight, save/download |
| Data Preprocessing | scaler, encoding (Label warning), imputation, selection, imbalance, automated feature engineering, excluded columns with reasons |
| Machine Learning | classification & regression, 10-11 models incl. Bagging / Boosting / Stacking, CV, tuning, ROC/AUC, confusion matrix, residuals, importance, prediction (manual + upload), clustering |
| Export & Report | cleaned CSV/Excel, analysis Excel, model `.joblib`, evaluation CSV, charts ZIP, PDF report |

## Design decisions that matter for correctness
* **Stale results**: any data change (cleaning, feature engineering, Undo, Reset, new upload) clears models, feature importance, clustering and the PDF, and shows a "please retrain" warning.
* **No data leakage**: the train/test split happens first; imputation, scaling, encoding and feature selection live inside an sklearn `Pipeline` fitted on the training split only (also inside every CV fold). Oversampling touches the training split only.
* **Prediction** uses the same fitted pipeline, so new data gets identical preprocessing. Missing columns raise a clear error; unseen categories are handled.
* **Ranking**: models are ranked by cross-validated F1 (classification, robust to imbalance) or R2 (regression); the test set is an untouched final check. With CV disabled the test score is used.
* **CV folds** chosen in the UI are the folds used (reduced only if a class is too small; this is reported).
* **Label encoding** is available but flagged, since it imposes an artificial order; One-Hot (with a cap for high-cardinality columns) is the default. Free-text, ID-like, constant and mostly-missing columns are excluded with the reason shown.

## Testing on new data
`sample_data/NEW_customer_churn_unseen.csv` was generated separately and is never referenced by app code. Load it (or any file of your own) to demonstrate dataset independence.
Also provided: messy CSV (missing, duplicates, inconsistent text, outliers, dates, free text), multi-sheet Excel regression data, and four scikit-learn samples.

## Limitations
Single train/test split; datasets above ~8,000 rows disable slow models by default; clustering uses numeric columns only; `.joblib` files must only be loaded from trusted sources.
