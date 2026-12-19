# Chronic Kidney Disease (CKD) Prediction

## Project Overview

This project focuses on analyzing medical data and building Machine Learning classification models to predict Chronic Kidney Disease (CKD).

The main goal is to investigate different data preprocessing techniques, explore the relationships between medical features, compare multiple classification algorithms, and identify the best-performing model for CKD prediction.

## Problem Statement

Chronic Kidney Disease is a condition that affects kidney function over time.

Early identification can help support better medical assessment and decision-making.

This project uses patient health indicators to develop Machine Learning models that classify whether a patient has CKD or not.

**Note:** This project is for educational and research purposes only and is not intended to replace professional medical diagnosis.

## Dataset

The project uses `kidney_disease.csv`.

The dataset contains patient medical information, including:

- Age and blood pressure.
- Blood glucose and blood urea.
- Serum creatinine and electrolytes.
- Hemoglobin and blood cell measurements.
- Urine-related indicators.
- Medical history indicators such as hypertension and diabetes.

**Target Variable:**
- `ckd`: Patient has Chronic Kidney Disease.
- `notckd`: Patient does not have Chronic Kidney Disease.

## Project Workflow

### 1. Data Understanding
- Inspected dataset structure and dimensions.
- Examined data types and unique values.
- Identified missing values and duplicate records.
- Generated descriptive statistics.

### 2. Data Cleaning & Preprocessing
- Removed unnecessary ID column.
- Cleaned categorical values and handled inconsistent entries.
- Converted numeric columns to appropriate data types.
- Encoded categorical features.
- Removed duplicate records.
- Prepared the target variable for binary classification.

### 3. Exploratory Data Analysis (EDA)
- Analyzed target class distribution.
- Visualized numerical feature distributions.
- Used histograms and boxplots to investigate data patterns and outliers.
- Explored categorical feature distributions.
- Compared numerical features across CKD and non-CKD groups.
- Created a correlation matrix.
- Applied statistical hypothesis tests:
  - Independent T-test.
  - Chi-square test.

### 4. Data Preprocessing Experiments

Compared different preprocessing strategies using Scikit-learn Pipelines:

**Imputation Techniques:**
- Mean Imputation.
- Median Imputation.
- KNN Imputation.

**Scaling Techniques:**
- StandardScaler.
- MinMaxScaler.
- No Scaling.

The preprocessing combinations were evaluated using 5-Fold Stratified Cross-Validation with F1-score.

### 5. Feature Selection

Applied `SelectKBest` with the ANOVA F-test (`f_classif`).

Compared:
- All features.
- Top 15 features.
- Top 10 features.
- Top 5 features.

The best feature-selection configuration was selected based on cross-validation performance.

### 6. Model Training & Comparison

Evaluated the following classification algorithms:

**Individual Models:**
- Logistic Regression.
- Decision Tree.
- K-Nearest Neighbors (KNN).
- Support Vector Machine (SVM).

**Ensemble Models:**
- Random Forest.
- Bagging.
- AdaBoost.
- Gradient Boosting.

### 7. Hyperparameter Tuning

Applied GridSearchCV to optimize:
- Random Forest.
- Gradient Boosting.

The best configuration was selected based on the cross-validation F1-score.

### 8. Model Evaluation

Evaluated model performance using:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Confusion Matrix.
- ROC Curves.

Permutation Importance was also used to identify the most influential features.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Joblib
- Jupyter Notebook

## Project Structure

```text
CKD-Prediction/
│
├── Data_mining_project.ipynb
├── kidney_disease.csv
├── ckd_model.joblib
├── kidney_disease_clean.csv
├── model_comparison.csv
├── preprocessing_comparison.csv
└── README.md
```

## How to Run the Project

1. Clone the repository:

```bash
git clone <repository-url>
```

2. Navigate to the project directory:

```bash
cd CKD-Prediction
```

3. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn joblib jupyter
```

4. Make sure `kidney_disease.csv` is available in the project directory.

5. Launch Jupyter Notebook:

```bash
jupyter notebook
```

6. Open `Data_mining_project.ipynb` and run the cells.

## Future Improvements

- Experiment with additional Machine Learning algorithms.
- Explore advanced feature-selection techniques.
- Investigate model interpretability using SHAP.
- Improve model generalization through further experimentation.

---

**Disclaimer:** This project is developed for academic purposes and should not be used as a standalone medical diagnostic tool.
