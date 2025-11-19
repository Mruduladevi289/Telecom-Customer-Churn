# Project: Telecom Churn Prediction (Telco_Churn_project)

## Overview
A Flask-based ML project that predicts customer churn using a Logistic Regression pipeline. The repository contains data, preprocessing, feature engineering, outlier handling, model training, and a web UI for prediction.

## Project structure (files & brief purpose)
- [app.py](app.py) — Flask app, routes (`/`, `/about`, `/developer`, `/predict`), model & scaler loading, and [`app.preprocess_input`](app.py).
- [main.py](main.py) — Training pipeline and orchestration class [`main.Telecom_Churn`](main.py) with methods: `Outlier_main`, `scaling_tech`, `sample`.
- [model.py](model.py) — (Model-related utilities / wrappers).
- [check_model.py](check_model.py) — Model search helper and function [`check_model.che`](check_model.py) that runs hyperparameter grid search.
- [Outliers.py](Outliers.py) — Outlier utilities and class [`Outliers.Outlier`](Outliers.py) with methods `Winzos`, `Isolation_forests`, `percentail_cap`.
- [Iterative_imputer.py](Iterative_imputer.py) — Missing-value imputation utilities.
- [missing_values.py](missing_values.py) — Missing-values handling helpers.
- [Encoding.py](Encoding.py) — Encoding routines (ordinal, one-hot, label encoders).
- [Variable_Transformation.py](Variable_Transformation.py) — Feature transformations.
- [Filter_Methods.py](Filter_Methods.py) — Feature selection / filtering.
- [Visuals.py](Visuals.py) — Plotting helpers (used by Outliers and EDA).
- [log_code.py](log_code.py) — Logging helper that provides `Logger`.
- [check.csv](check.csv) — CSV used for validation/checking flows.
- [churn_updated.csv](churn_updated.csv) — Main dataset (raw/cleaned customer records).
- [check2.py](check2.py) — Additional checks / scripts.
- [log_files/](log_files/) — Directory for runtime logs.
- [output/](output/) — Model artifacts (e.g., `model.pkl`, `scaler.pkl`, `Gradient.pkl`).
- [templates/index.html](templates/index.html) — Main prediction form UI.
- [templates/about.html](templates/about.html) — About / model details page.
- [templates/developer.html](templates/developer.html) — Developer profile page.
- [templates/base.html](templates/base.html) — Base template for pages.
- [templates/result.html](templates/result.html) — Prediction result page.
- [.idea/](.idea/) — IDE project files:
  - [.idea/.gitignore](.idea/.gitignore)
  - [.idea/misc.xml](.idea/misc.xml)
  - [.idea/modules.xml](.idea/modules.xml)
  - [.idea/Telco_Churn_project.iml](.idea/Telco_Churn_project.iml)
  - [.idea/workspace.xml](.idea/workspace.xml)
  - [.idea/inspectionProfiles/profiles_settings.xml](.idea/inspectionProfiles/profiles_settings.xml)

## Key symbols and entry points
- [`app.preprocess_input`](app.py) — converts form data into model-ready features and applies encoders/scaler; called by `/predict`.
- [`app.model`](app.py) — loaded model artifact (from `./output/Gradient.pkl`) used by web app.
- [`main.Telecom_Churn`](main.py) — main ML pipeline class: data split, preprocessing, scaling, sampling, model training and persistence.
- [`main.Telecom_Churn.scaling_tech`](main.py) — applies scaling and persists scaler (`output/scaler.pkl`).
- [`main.Telecom_Churn.sample`](main.py) — fits final LogisticRegression and persists model (`output/model.pkl`).
- [`check_model.che`](check_model.py) — helper to run grid search / hyperparameter tuning.
- [`Outliers.Outlier`](Outliers.py) — handles Winsorization and IsolationForest outlier detection.
- [`log_code.Logger`](log_code.py) — centralized logger used across modules.

## Data flow (high level)
1. Raw data: [churn_updated.csv](churn_updated.csv) and [check.csv](check.csv).
2. Preprocessing: missing-value imputation (`Iterative_imputer.py`, `missing_values.py`), encoding (`Encoding.py`), variable transforms (`Variable_Transformation.py`), filtering (`Filter_Methods.py`).
3. Outlier handling: [`Outliers.Outlier.Winzos`](Outliers.py) and `Isolation_forests`.
4. Scaling: performed in [`main.Telecom_Churn.scaling_tech`](main.py) using StandardScaler and persisted to `output/scaler.pkl`.
5. Training: `main.Telecom_Churn.sample` fits a Logistic Regression, evaluates on train/test and saves model to `output/model.pkl` (or `output/Gradient.pkl` loaded by Flask).
6. Serving: [app.py](app.py) loads classifier and scaler, accepts POST `/predict`, uses [`app.preprocess_input`](app.py) and returns prediction to UI ([templates/result.html](templates/result.html)).

## How to run (development)
- Ensure dependencies installed (Pandas, scikit-learn, Flask, feature_engine, etc.).
- Start Flask app:
  ```sh
  python app.py