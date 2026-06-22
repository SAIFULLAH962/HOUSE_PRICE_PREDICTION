# src/predict.py
# ==========================================
# Prediction Utility — Load Model & Predict

# ==========================================

import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *


def load_model_and_scaler():
    """Load the saved best model and scaler from disk."""
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(
            f"❌ Model not found at {BEST_MODEL_PATH}. "
            f"Please run model_training.py first."
        )
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"❌ Scaler not found at {SCALER_PATH}. "
            f"Please run model_training.py first."
        )

    model  = joblib.load(BEST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model and scaler loaded successfully.")
    return model, scaler


def encode_input(input_dict):
    """
    Encode raw user input dictionary into model-ready format.

    Expected input_dict keys:
        area, bedrooms, bathrooms, stories, parking,
        mainroad, guestroom, basement, hotwaterheating,
        airconditioning, prefarea, furnishingstatus
    """
    # Binary encoding
    binary_cols = ["mainroad", "guestroom", "basement",
                   "hotwaterheating", "airconditioning", "prefarea"]
    for col in binary_cols:
        val = input_dict.get(col, "no")
        input_dict[col] = 1 if str(val).lower() in ["yes", "1", "true"] else 0

    # Furnishing status encoding
    fmap = {"furnished": 0, "semi-furnished": 2, "unfurnished": 1}
    fs = str(input_dict.get("furnishingstatus", "unfurnished")).lower()
    input_dict["furnishingstatus"] = fmap.get(fs, 1)

    # Derived features (must match what was created in preprocessing)
    area      = float(input_dict.get("area", 2000))
    bedrooms  = int(input_dict.get("bedrooms", 3))
    bathrooms = int(input_dict.get("bathrooms", 2))

    input_dict["total_rooms"]   = bedrooms + bathrooms
    input_dict["luxury_score"]  = sum([
        input_dict.get("mainroad", 0),
        input_dict.get("guestroom", 0),
        input_dict.get("basement", 0),
        input_dict.get("hotwaterheating", 0),
        input_dict.get("airconditioning", 0),
        input_dict.get("prefarea", 0),
    ])
    input_dict["area_per_room"] = area / max(input_dict["total_rooms"], 1)

    return input_dict


def predict_price(input_dict, model=None, scaler=None):
    """
    Predict house price from input dictionary.

    Args:
        input_dict: dict with house features
        model:      loaded sklearn model (loads from disk if None)
        scaler:     loaded StandardScaler (loads from disk if None)

    Returns:
        predicted_price (float)
    """
    if model is None or scaler is None:
        model, scaler = load_model_and_scaler()

    # Encode
    encoded = encode_input(input_dict.copy())

    # Build feature vector in correct column order
    # (Must match X.columns from training)
    expected_cols = [
        "area", "bedrooms", "bathrooms", "stories",
        "mainroad", "guestroom", "basement",
        "hotwaterheating", "airconditioning", "parking",
        "prefarea", "furnishingstatus",
        "total_rooms", "luxury_score", "area_per_room"
    ]

    row = [encoded.get(col, 0) for col in expected_cols]
    X   = np.array(row).reshape(1, -1)

    # Scale
    X_scaled = scaler.transform(X)

    # Predict
    price = model.predict(X_scaled)[0]
    return max(float(price), 0)


def predict_with_confidence(input_dict, model=None, scaler=None):
    """
    Predict price and return a confidence range (±15% band).

    Returns:
        dict with predicted, lower_bound, upper_bound
    """
    price = predict_price(input_dict, model, scaler)

    margin = price * 0.15  # ±15% confidence band
    return {
        "predicted":   round(price, 2),
        "lower_bound": round(price - margin, 2),
        "upper_bound": round(price + margin, 2),
    }


# ─────────────────────────────────────────────────────────
# Demo / Test Prediction
# ─────────────────────────────────────────────────────────

def demo_prediction():
    """Run a demo prediction with sample data."""
    print("\n" + "="*55)
    print("  HOUSE PRICE PREDICTION — DEMO")
    print("="*55)

    sample_house = {
        "area":             4000,
        "bedrooms":         3,
        "bathrooms":        2,
        "stories":          2,
        "mainroad":         "yes",
        "guestroom":        "no",
        "basement":         "yes",
        "hotwaterheating":  "no",
        "airconditioning":  "yes",
        "parking":          2,
        "prefarea":         "yes",
        "furnishingstatus": "semi-furnished",
    }

    print("\n🏠 Sample House Features:")
    for k, v in sample_house.items():
        print(f"   {k:<22}: {v}")

    result = predict_with_confidence(sample_house)

    print(f"\n💰 Predicted Price   : ₹{result['predicted']:,.0f}")
    print(f"   Lower Bound (−15%): ₹{result['lower_bound']:,.0f}")
    print(f"   Upper Bound (+15%): ₹{result['upper_bound']:,.0f}")
    print("\n" + "="*55)


if __name__ == "__main__":
    demo_prediction()
