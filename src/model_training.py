# src/model_training.py
# ==========================================
# Model Training — Multiple ML Algorithms
# with Cross-Validation & Hyperparameter Tuning

# ==========================================

import os
import sys
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection     import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model        import LinearRegression, Ridge, Lasso
from sklearn.ensemble            import RandomForestRegressor
from sklearn.metrics             import r2_score, mean_squared_error, mean_absolute_error
from xgboost                     import XGBRegressor

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *
from src.data_preprocessing import run_preprocessing_pipeline, scale_features


# ─────────────────────────────────────────────────────────
# Helper: Regression Metrics
# ─────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, label=""):
    """Compute and return standard regression metrics."""
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    print(f"\n  📊 {label}")
    print(f"     R² Score : {r2:.4f}")
    print(f"     RMSE     : ₹{rmse:,.0f}")
    print(f"     MAE      : ₹{mae:,.0f}")
    print(f"     MAPE     : {mape:.2f}%")

    return {"model": label, "R2": round(r2, 4), "RMSE": round(rmse, 2),
            "MAE": round(mae, 2), "MAPE": round(mape, 2)}


# ─────────────────────────────────────────────────────────
# STEP 1: Load & Prepare Data
# ─────────────────────────────────────────────────────────

def load_data():
    """Load processed data and split into features/target."""
    if not os.path.exists(PROCESSED_DATA_PATH):
        print("⚠️  Processed data not found. Running preprocessing...")
        run_preprocessing_pipeline()

    df = pd.read_csv(PROCESSED_DATA_PATH)

    # Drop derived price column (data leakage risk)
    drop_cols = ["price_per_sqft"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    print(f"✅ Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"   Features: {list(X.columns)}")
    return X, y


# ─────────────────────────────────────────────────────────
# STEP 2: Define All Models
# ─────────────────────────────────────────────────────────

def get_models():
    """Return dictionary of all models to train."""
    return {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(alpha=10.0),

        "Lasso Regression": Lasso(alpha=1000.0, max_iter=10000),

        "Random Forest": RandomForestRegressor(
            **RANDOM_FOREST_PARAMS
        ),

        "XGBoost": XGBRegressor(
            **XGBOOST_PARAMS,
            verbosity=0
        )
    }


# ─────────────────────────────────────────────────────────
# STEP 3: Train & Evaluate All Models
# ─────────────────────────────────────────────────────────

def train_all_models(X_train, X_test, y_train, y_test):
    """Train all models and collect their metrics."""
    models   = get_models()
    results  = []
    trained  = {}

    print("\n" + "="*55)
    print("  MODEL TRAINING & EVALUATION")
    print("="*55)

    for name, model in models.items():
        print(f"\n🔧 Training: {name}")

        # Fit
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        metrics = compute_metrics(y_test, y_pred, name)

        # Cross-Validation (5-fold)
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=CV_FOLDS, scoring="r2"
        )
        metrics["CV_R2_Mean"] = round(cv_scores.mean(), 4)
        metrics["CV_R2_Std"]  = round(cv_scores.std(), 4)
        print(f"     CV R² (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        results.append(metrics)
        trained[name] = model

    return trained, pd.DataFrame(results)


# ─────────────────────────────────────────────────────────
# STEP 4: Select Best Model & Save
# ─────────────────────────────────────────────────────────

def select_and_save_best(trained_models, results_df):
    """Select the model with highest R² and save it."""
    print("\n" + "="*55)
    print("  MODEL COMPARISON")
    print("="*55)

    print("\n" + results_df.to_string(index=False))

    best_name = results_df.loc[results_df["R2"].idxmax(), "model"]
    best_model = trained_models[best_name]

    print(f"\n🏆 Best Model: {best_name}")
    print(f"   R² = {results_df.loc[results_df['model']==best_name, 'R2'].values[0]}")

    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"\n✅ Best model saved → {BEST_MODEL_PATH}")

    return best_name, best_model


# ─────────────────────────────────────────────────────────
# STEP 5: Feature Importance (Tree-based models)
# ─────────────────────────────────────────────────────────

def print_feature_importance(model, feature_names, model_name):
    """Print feature importance for tree-based models."""
    if hasattr(model, "feature_importances_"):
        print(f"\n── Feature Importance ({model_name}) ──────────────")
        importances = model.feature_importances_
        feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
        for feat, imp in feat_imp.items():
            bar = "█" * int(imp * 50)
            print(f"  {feat:<22} {imp:.4f}  {bar}")


# ─────────────────────────────────────────────────────────
# STEP 6: Hyperparameter Tuning (XGBoost)
# ─────────────────────────────────────────────────────────

def tune_xgboost(X_train, y_train):
    """
    Optional: Grid Search CV for XGBoost hyperparameters.
    Uncomment to run (takes ~2-5 min).
    """
    print("\n── Hyperparameter Tuning (XGBoost GridSearchCV) ─")

    param_grid = {
        "n_estimators":  [100, 200],
        "max_depth":     [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
    }

    xgb = XGBRegressor(verbosity=0, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        xgb, param_grid,
        cv=3, scoring="r2",
        verbose=1, n_jobs=-1
    )
    grid.fit(X_train, y_train)

    print(f"  Best Params : {grid.best_params_}")
    print(f"  Best CV R²  : {grid.best_score_:.4f}")
    return grid.best_estimator_


# ─────────────────────────────────────────────────────────
# MAIN TRAINING PIPELINE
# ─────────────────────────────────────────────────────────

def run_training_pipeline():
    print("\n" + "="*55)
    print("  HOUSE PRICE PREDICTION — MODEL TRAINING")
    print("="*55)

    # 1. Load data
    X, y = load_data()

    # 2. Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"\n📂 Split: {X_train.shape[0]} train | {X_test.shape[0]} test")

    # 3. Feature Scaling
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    feature_names = list(X.columns)

    # 4. Train all models (use scaled data for linear, original for trees)
    # Tree-based models work well without scaling
    trained_models, results_df = train_all_models(
        X_train_sc, X_test_sc, y_train, y_test
    )

    # 5. Save best model
    best_name, best_model = select_and_save_best(trained_models, results_df)

    # 6. Feature Importance
    print_feature_importance(best_model, feature_names, best_name)

    print("\n" + "="*55)
    print("  TRAINING PIPELINE COMPLETE ✅")
    print("="*55)

    return trained_models, results_df, best_name, best_model, scaler, X_test_sc, y_test


if __name__ == "__main__":
    run_training_pipeline()
