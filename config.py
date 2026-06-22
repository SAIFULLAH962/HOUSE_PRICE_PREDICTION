# config.py — Project Configuration File
# ==========================================
# House Price Prediction System

# ==========================================

import os

# ─── Base Paths ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR    = os.path.join(DATA_DIR, "raw")
PROC_DATA_DIR   = os.path.join(DATA_DIR, "processed")
MODELS_DIR      = os.path.join(BASE_DIR, "models")
REPORTS_DIR     = os.path.join(BASE_DIR, "reports")
NOTEBOOKS_DIR   = os.path.join(BASE_DIR, "notebooks")

# ─── File Paths ──────────────────────────────────────────
RAW_DATA_PATH       = os.path.join(RAW_DATA_DIR,  "housing_data.csv")
PROCESSED_DATA_PATH = os.path.join(PROC_DATA_DIR, "processed_data.csv")
BEST_MODEL_PATH     = os.path.join(MODELS_DIR,    "best_model.pkl")
SCALER_PATH         = os.path.join(MODELS_DIR,    "scaler.pkl")

# ─── Dataset Settings ────────────────────────────────────
TARGET_COLUMN = "price"

CATEGORICAL_FEATURES = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea", "furnishingstatus"
]

NUMERICAL_FEATURES = [
    "area", "bedrooms", "bathrooms", "stories", "parking"
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# ─── Model Training Settings ─────────────────────────────
TEST_SIZE       = 0.2       # 80% train, 20% test
RANDOM_STATE    = 42        # For reproducibility
CV_FOLDS        = 5         # Cross-validation folds

# ─── Hyperparameters (XGBoost Best Model) ────────────────
XGBOOST_PARAMS = {
    "n_estimators":     200,
    "max_depth":        5,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "random_state":     RANDOM_STATE
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth":    10,
    "random_state": RANDOM_STATE
}

# ─── Flask App Settings ──────────────────────────────────
FLASK_HOST  = "0.0.0.0"
FLASK_PORT  = 5000
FLASK_DEBUG = True

# ─── Create Directories if Missing ───────────────────────
for path in [RAW_DATA_DIR, PROC_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    os.makedirs(path, exist_ok=True)
