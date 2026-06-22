# src/data_preprocessing.py
# ==========================================
# Data Cleaning, Feature Engineering &
# Preprocessing Pipeline

# ==========================================

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


# ─────────────────────────────────────────────────────────
# STEP 1: Generate Synthetic Dataset
# (In a real project, you'd load an actual CSV here)
# ─────────────────────────────────────────────────────────

def generate_dataset(n_samples=545, save=True):
    """
    Generates a realistic synthetic housing dataset.
    Based on the well-known 'Housing' dataset structure.
    """
    np.random.seed(RANDOM_STATE)

    # Base features
    area      = np.random.randint(1650, 16200, n_samples)
    bedrooms  = np.random.choice([1, 2, 3, 4, 5, 6], n_samples, p=[0.05, 0.15, 0.35, 0.30, 0.10, 0.05])
    bathrooms = np.random.choice([1, 2, 3, 4], n_samples, p=[0.20, 0.45, 0.25, 0.10])
    stories   = np.random.choice([1, 2, 3, 4], n_samples, p=[0.30, 0.40, 0.20, 0.10])
    parking   = np.random.choice([0, 1, 2, 3], n_samples, p=[0.25, 0.40, 0.25, 0.10])

    # Categorical features (binary yes/no)
    mainroad        = np.random.choice(["yes", "no"], n_samples, p=[0.75, 0.25])
    guestroom       = np.random.choice(["yes", "no"], n_samples, p=[0.35, 0.65])
    basement        = np.random.choice(["yes", "no"], n_samples, p=[0.40, 0.60])
    hotwaterheating = np.random.choice(["yes", "no"], n_samples, p=[0.25, 0.75])
    airconditioning = np.random.choice(["yes", "no"], n_samples, p=[0.45, 0.55])
    prefarea        = np.random.choice(["yes", "no"], n_samples, p=[0.35, 0.65])
    furnishingstatus = np.random.choice(
        ["furnished", "semi-furnished", "unfurnished"],
        n_samples, p=[0.30, 0.40, 0.30]
    )

    # Price formula (realistic relationships)
    price = (
        area              * 450
        + bedrooms        * 200_000
        + bathrooms       * 300_000
        + stories         * 150_000
        + parking         * 100_000
        + (mainroad        == "yes") * 500_000
        + (guestroom       == "yes") * 200_000
        + (basement        == "yes") * 150_000
        + (hotwaterheating == "yes") * 100_000
        + (airconditioning == "yes") * 350_000
        + (prefarea        == "yes") * 600_000
        + (furnishingstatus == "furnished")      * 400_000
        + (furnishingstatus == "semi-furnished") * 200_000
        + np.random.normal(0, 500_000, n_samples)   # noise
    ).astype(int)

    # Clip prices to realistic range
    price = np.clip(price, 1_500_000, 15_000_000)

    df = pd.DataFrame({
        "area": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "stories": stories, "mainroad": mainroad, "guestroom": guestroom,
        "basement": basement, "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning, "parking": parking,
        "prefarea": prefarea, "furnishingstatus": furnishingstatus,
        "price": price
    })

    if save:
        df.to_csv(RAW_DATA_PATH, index=False)
        print(f"✅ Dataset saved → {RAW_DATA_PATH}")
        print(f"   Shape: {df.shape}")

    return df


# ─────────────────────────────────────────────────────────
# STEP 2: Exploratory Data Analysis (Summary)
# ─────────────────────────────────────────────────────────

def eda_summary(df):
    """Print basic EDA statistics."""
    print("\n" + "="*55)
    print("  EXPLORATORY DATA ANALYSIS SUMMARY")
    print("="*55)

    print(f"\n📐 Shape         : {df.shape}")
    print(f"🔢 Numeric cols  : {list(df.select_dtypes(include=np.number).columns)}")
    print(f"🔤 Categorical   : {list(df.select_dtypes(include='object').columns)}")

    print("\n── Missing Values ──────────────────────────────")
    missing = df.isnull().sum()
    print(missing[missing > 0] if missing.any() else "  None ✓")

    print("\n── Duplicate Rows ──────────────────────────────")
    print(f"  {df.duplicated().sum()} duplicate(s)")

    print("\n── Price Statistics (Target) ───────────────────")
    print(df["price"].describe().apply(lambda x: f"  ₹{x:,.0f}"))

    print("\n── Categorical Value Counts ────────────────────")
    for col in df.select_dtypes("object").columns:
        print(f"  {col}: {dict(df[col].value_counts())}")


# ─────────────────────────────────────────────────────────
# STEP 3: Data Cleaning
# ─────────────────────────────────────────────────────────

def clean_data(df):
    """Remove nulls, duplicates, and outliers."""
    print("\n── Cleaning Data ───────────────────────────────")

    original_shape = df.shape

    # Drop duplicates
    df = df.drop_duplicates()

    # Drop rows with null values
    df = df.dropna()

    # Outlier removal using IQR on 'price'
    Q1 = df["price"].quantile(0.05)
    Q3 = df["price"].quantile(0.95)
    IQR = Q3 - Q1
    df = df[(df["price"] >= Q1 - 1.5 * IQR) & (df["price"] <= Q3 + 1.5 * IQR)]

    # Outlier removal on 'area'
    Q1a = df["area"].quantile(0.05)
    Q3a = df["area"].quantile(0.95)
    IQRa = Q3a - Q1a
    df = df[(df["area"] >= Q1a - 1.5 * IQRa) & (df["area"] <= Q3a + 1.5 * IQRa)]

    print(f"  Before: {original_shape} → After: {df.shape}")
    print(f"  Removed: {original_shape[0] - df.shape[0]} rows")

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────
# STEP 4: Feature Engineering
# ─────────────────────────────────────────────────────────

def feature_engineering(df):
    """Create new informative features from existing ones."""
    print("\n── Feature Engineering ─────────────────────────")

    # Price per sq ft (useful derived feature)
    df["price_per_sqft"] = df["price"] / df["area"]

    # Room density
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]

    # Luxury score (sum of premium features)
    binary_features = ["mainroad", "guestroom", "basement",
                       "hotwaterheating", "airconditioning", "prefarea"]
    df["luxury_score"] = sum(
        (df[col] == "yes").astype(int) for col in binary_features
    )

    # Area per room
    df["area_per_room"] = df["area"] / df["total_rooms"]

    print(f"  New features added: price_per_sqft, total_rooms, luxury_score, area_per_room")
    return df


# ─────────────────────────────────────────────────────────
# STEP 5: Encoding Categorical Variables
# ─────────────────────────────────────────────────────────

def encode_features(df):
    """
    Encode categorical variables:
    - Binary yes/no → 0/1
    - Multi-class furnishingstatus → Label Encoding
    """
    print("\n── Encoding Categorical Features ───────────────")

    binary_cols = ["mainroad", "guestroom", "basement",
                   "hotwaterheating", "airconditioning", "prefarea"]

    for col in binary_cols:
        df[col] = df[col].map({"yes": 1, "no": 0})

    # Label Encoding for furnishing status
    le = LabelEncoder()
    df["furnishingstatus"] = le.fit_transform(df["furnishingstatus"])
    # furnished=0, semi-furnished=2, unfurnished=1 (alphabetical)
    print(f"  Furnishing mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    print("  ✅ Encoding complete")
    return df


# ─────────────────────────────────────────────────────────
# STEP 6: Feature Scaling
# ─────────────────────────────────────────────────────────

def scale_features(X_train, X_test, save_scaler=True):
    """
    Apply StandardScaler to numerical features.
    Fit ONLY on training data to prevent data leakage.
    """
    print("\n── Feature Scaling (StandardScaler) ────────────")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    if save_scaler:
        joblib.dump(scaler, SCALER_PATH)
        print(f"  Scaler saved → {SCALER_PATH}")

    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────

def run_preprocessing_pipeline():
    """Execute the full data preprocessing pipeline."""
    print("\n" + "="*55)
    print("  HOUSE PRICE PREDICTION — DATA PREPROCESSING")
    print("="*55)

    # 1. Generate / Load dataset
    if not os.path.exists(RAW_DATA_PATH):
        print("\n📦 Generating synthetic dataset...")
        df = generate_dataset()
    else:
        print(f"\n📂 Loading existing dataset from {RAW_DATA_PATH}")
        df = pd.read_csv(RAW_DATA_PATH)

    # 2. EDA Summary
    eda_summary(df)

    # 3. Clean data
    df = clean_data(df)

    # 4. Feature Engineering
    df = feature_engineering(df)

    # 5. Encode features
    df = encode_features(df)

    # 6. Save processed data
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\n✅ Processed data saved → {PROCESSED_DATA_PATH}")

    print("\n" + "="*55)
    print("  PREPROCESSING COMPLETE")
    print("="*55)
    return df


if __name__ == "__main__":
    run_preprocessing_pipeline()
