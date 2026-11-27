"""Configuration module for Diabetes Risk Prediction ML & XAI Project.
"""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset"
DATA_PATH = DATA_DIR / "diabetes 1.csv"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"

# Ensure directories exist
for path in [MODELS_DIR, RESULTS_DIR, METRICS_DIR, FIGURES_DIR, REPORTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# Data Specifications
TARGET_COLUMN = "diabetes"
CATEGORICAL_FEATURES = ["gender", "smoking_history"]
NUMERICAL_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Split Ratios: 64% Train, 16% Validation, 20% Test
# Split 1: 80% (Train+Val), 20% Test
# Split 2: From 80%, 80% is Train (0.8 * 0.8 = 0.64) and 20% is Val (0.8 * 0.2 = 0.16)
TEST_SIZE = 0.20
VAL_SIZE_OF_TRAIN_VAL = 0.20  # 16% / 80% = 0.20
RANDOM_STATE = 42

# LightGBM Baseline Config
LGBM_CONFIG = {
    "objective": "binary",
    "boosting_type": "gbdt",
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": -1,
    "num_leaves": 31,
    "min_child_samples": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1
}

# CatBoost Baseline Config
CATBOOST_CONFIG = {
    "iterations": 1000,
    "learning_rate": 0.03,
    "depth": 6,
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
    "auto_class_weights": "Balanced",
    "l2_leaf_reg": 3,
    "random_seed": RANDOM_STATE,
    "allow_writing_files": False,
    "verbose": False
}

# XGBoost Baseline Config
XGBOOST_CONFIG = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_estimators": 1000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# Model and Artifact File Paths
MODEL_PATHS = {
    "lightgbm_model": MODELS_DIR / "lightgbm_diabetes.pkl",
    "preprocessor_lgbm": MODELS_DIR / "preprocessor_lightgbm.pkl",
    "catboost_model": MODELS_DIR / "catboost_diabetes.cbm",
    "xgboost_model": MODELS_DIR / "xgboost_diabetes.json",
    "model_thresholds": MODELS_DIR / "model_thresholds.pkl",
    "feature_names": MODELS_DIR / "feature_names.json",
    "experiment_config": MODELS_DIR / "experiment_config.json",
    "model_comparison": METRICS_DIR / "model_comparison.csv",
    "experiment_b_comparison": METRICS_DIR / "experiment_b_ablation_comparison.csv",
    "clinical_statistics": METRICS_DIR / "clinical_diagnostic_statistics.csv",
    "clinical_override_impact": METRICS_DIR / "clinical_override_impact.csv",
    "clinical_risk_stratification": METRICS_DIR / "clinical_risk_stratification.csv",
    "report_markdown": REPORTS_DIR / "experiment_report.md"
}
