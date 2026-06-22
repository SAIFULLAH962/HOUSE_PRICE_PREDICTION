# src/model_evaluation.py
# ==========================================
# Model Evaluation — Metrics & Visualizations

# ==========================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_squared_error

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# Plot style
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#e2e8f0",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "text.color":       "#e2e8f0",
    "grid.color":       "#1e293b",
    "font.family":      "monospace",
})

ACCENT  = "#38bdf8"
ACCENT2 = "#f472b6"
ACCENT3 = "#34d399"
WARN    = "#fb923c"


# ─────────────────────────────────────────────────────────
# Plot 1: Correlation Heatmap
# ─────────────────────────────────────────────────────────

def plot_correlation_heatmap(df, save_path=None):
    """Heatmap of feature correlations."""
    num_df = df.select_dtypes(include=np.number)

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    sns.heatmap(
        num_df.corr(), mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.5, linecolor="#0f172a",
        ax=ax, cbar_kws={"shrink": 0.8}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=16, pad=15, color=ACCENT)
    plt.tight_layout()

    path = save_path or os.path.join(REPORTS_DIR, "1_correlation_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 2: Price Distribution
# ─────────────────────────────────────────────────────────

def plot_price_distribution(df, save_path=None):
    """Histogram + KDE of house prices."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw price
    axes[0].hist(df["price"], bins=40, color=ACCENT, alpha=0.85, edgecolor="#0f172a")
    axes[0].set_title("Price Distribution (Raw)", color=ACCENT)
    axes[0].set_xlabel("Price (₹)")
    axes[0].set_ylabel("Frequency")

    # Log price
    axes[1].hist(np.log1p(df["price"]), bins=40, color=ACCENT2, alpha=0.85, edgecolor="#0f172a")
    axes[1].set_title("Price Distribution (Log Scale)", color=ACCENT2)
    axes[1].set_xlabel("log(Price)")
    axes[1].set_ylabel("Frequency")

    fig.suptitle("Target Variable Analysis", fontsize=15, color="#f8fafc", y=1.02)
    plt.tight_layout()

    path = save_path or os.path.join(REPORTS_DIR, "2_price_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 3: Feature vs Price Scatter Plots
# ─────────────────────────────────────────────────────────

def plot_feature_vs_price(df, save_path=None):
    """Scatter plots of numerical features vs price."""
    num_features = ["area", "bedrooms", "bathrooms", "stories", "parking", "luxury_score"]
    num_features = [f for f in num_features if f in df.columns]

    n = len(num_features)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    colors = [ACCENT, ACCENT2, ACCENT3, WARN, "#a78bfa", "#fbbf24"]

    for i, feat in enumerate(num_features):
        axes[i].scatter(df[feat], df["price"], alpha=0.4, s=15, color=colors[i])
        # Trend line
        z = np.polyfit(df[feat], df["price"], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df[feat].min(), df[feat].max(), 100)
        axes[i].plot(x_line, p(x_line), "w--", linewidth=1.5, alpha=0.8)
        axes[i].set_xlabel(feat)
        axes[i].set_ylabel("Price (₹)")
        axes[i].set_title(f"{feat} vs Price", color=colors[i])

    for j in range(len(num_features), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature vs Price Relationships", fontsize=16, color="#f8fafc")
    plt.tight_layout()

    path = save_path or os.path.join(REPORTS_DIR, "3_feature_vs_price.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 4: Model Comparison Bar Chart
# ─────────────────────────────────────────────────────────

def plot_model_comparison(results_df, save_path=None):
    """Bar chart comparing R² and RMSE across models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    models = results_df["model"].tolist()
    r2     = results_df["R2"].tolist()
    rmse   = results_df["RMSE"].tolist()

    colors_r2   = [ACCENT3 if v == max(r2)   else ACCENT  for v in r2]
    colors_rmse = [ACCENT3 if v == min(rmse) else ACCENT2 for v in rmse]

    # R² bars
    bars1 = axes[0].bar(models, r2, color=colors_r2, edgecolor="#0f172a", linewidth=1.2)
    axes[0].set_title("R² Score (Higher = Better)", color=ACCENT3)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xticklabels(models, rotation=15, ha="right")
    for bar, val in zip(bars1, r2):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=9, color="#f8fafc")

    # RMSE bars
    bars2 = axes[1].bar(models, [v/1e6 for v in rmse], color=colors_rmse,
                        edgecolor="#0f172a", linewidth=1.2)
    axes[1].set_title("RMSE (Lower = Better)", color=ACCENT2)
    axes[1].set_ylabel("RMSE (Millions ₹)")
    axes[1].set_xticklabels(models, rotation=15, ha="right")
    for bar, val in zip(bars2, rmse):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"₹{val/1e6:.2f}M", ha="center", va="bottom", fontsize=9, color="#f8fafc")

    fig.suptitle("Model Performance Comparison", fontsize=16, color="#f8fafc")
    plt.tight_layout()

    path = save_path or os.path.join(REPORTS_DIR, "4_model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 5: Actual vs Predicted
# ─────────────────────────────────────────────────────────

def plot_actual_vs_predicted(y_test, y_pred, model_name="Best Model", save_path=None):
    """Scatter plot of actual vs predicted prices."""
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(y_test, y_pred, alpha=0.5, s=20, color=ACCENT, label="Predictions")

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "w--", linewidth=2, label="Perfect Prediction")

    r2 = r2_score(y_test, y_pred)
    ax.set_xlabel("Actual Price (₹)", fontsize=13)
    ax.set_ylabel("Predicted Price (₹)", fontsize=13)
    ax.set_title(f"Actual vs Predicted — {model_name}\nR² = {r2:.4f}", color=ACCENT, fontsize=14)
    ax.legend(fontsize=11)

    path = save_path or os.path.join(REPORTS_DIR, "5_actual_vs_predicted.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 6: Residuals Analysis
# ─────────────────────────────────────────────────────────

def plot_residuals(y_test, y_pred, model_name="Best Model", save_path=None):
    """Residual plot and residual distribution."""
    residuals = np.array(y_test) - np.array(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.4, s=15, color=ACCENT2)
    axes[0].axhline(0, color="white", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted Price")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Predicted", color=ACCENT2)

    # Residual Distribution
    axes[1].hist(residuals, bins=40, color=ACCENT3, alpha=0.85, edgecolor="#0f172a")
    axes[1].axvline(0, color="white", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual Value")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Residual Distribution", color=ACCENT3)

    fig.suptitle(f"Residual Analysis — {model_name}", fontsize=15, color="#f8fafc")
    plt.tight_layout()

    path = save_path or os.path.join(REPORTS_DIR, "6_residuals.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 7: Feature Importance
# ─────────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names, model_name="Best Model", save_path=None):
    """Horizontal bar chart of feature importances."""
    if not hasattr(model, "feature_importances_"):
        print("  ⚠️  Model does not support feature importances.")
        return

    importances = model.feature_importances_
    indices     = np.argsort(importances)
    sorted_feat = [feature_names[i] for i in indices]
    sorted_imp  = importances[indices]

    colors = [ACCENT3 if imp == max(importances) else ACCENT for imp in sorted_imp]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(sorted_feat, sorted_imp, color=colors, edgecolor="#0f172a")
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Feature Importance — {model_name}", color=ACCENT, fontsize=14)

    for bar, val in zip(bars, sorted_imp):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9, color="#f8fafc")

    plt.tight_layout()
    path = save_path or os.path.join(REPORTS_DIR, "7_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# Plot 8: Learning Curve (Bias-Variance Tradeoff)
# ─────────────────────────────────────────────────────────

def plot_learning_curve(model, X_train, y_train, model_name="Best Model", save_path=None):
    """Plot learning curve to diagnose bias/variance."""
    from sklearn.model_selection import learning_curve

    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5, scoring="r2", n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_sizes, train_mean, color=ACCENT,  label="Training Score",   linewidth=2)
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color=ACCENT)
    ax.plot(train_sizes, val_mean, color=ACCENT2, label="Validation Score", linewidth=2)
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color=ACCENT2)

    ax.set_xlabel("Training Set Size", fontsize=12)
    ax.set_ylabel("R² Score",          fontsize=12)
    ax.set_title(f"Learning Curve — {model_name}", color=ACCENT, fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    path = save_path or os.path.join(REPORTS_DIR, "8_learning_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────────────────────
# MAIN — Generate All Plots
# ─────────────────────────────────────────────────────────

def run_evaluation_pipeline():
    from src.model_training import run_training_pipeline

    print("\n" + "="*55)
    print("  HOUSE PRICE PREDICTION — MODEL EVALUATION")
    print("="*55)

    trained_models, results_df, best_name, best_model, scaler, X_test_sc, y_test = \
        run_training_pipeline()

    import pandas as pd
    df_proc = pd.read_csv(PROCESSED_DATA_PATH)

    y_pred = best_model.predict(X_test_sc)

    print("\n📊 Generating evaluation plots...")
    plot_correlation_heatmap(df_proc)
    plot_price_distribution(df_proc)
    plot_feature_vs_price(df_proc)
    plot_model_comparison(results_df)
    plot_actual_vs_predicted(y_test, y_pred, best_name)
    plot_residuals(y_test, y_pred, best_name)

    X_raw = df_proc.drop(columns=["price", "price_per_sqft"], errors="ignore")
    feature_names = list(X_raw.columns)
    plot_feature_importance(best_model, feature_names, best_name)

    from sklearn.model_selection import train_test_split
    X = df_proc.drop(columns=["price", "price_per_sqft"], errors="ignore")
    y = df_proc["price"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    X_train_sc = scaler.transform(X_train)
    plot_learning_curve(best_model, X_train_sc, y_train, best_name)

    print(f"\n✅ All plots saved to: {REPORTS_DIR}")
    print("\n" + "="*55)
    print("  EVALUATION COMPLETE ✅")
    print("="*55)


if __name__ == "__main__":
    run_evaluation_pipeline()
