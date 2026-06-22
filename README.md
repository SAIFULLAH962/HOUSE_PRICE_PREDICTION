# 🏠 House Price Prediction System
---

## 📌 Project Overview

This project is a complete **Machine Learning-based House Price Prediction System** e. It uses regression algorithms to predict house prices based on various features like area, location, number of rooms, and more.

---

## 🎯 Objectives

- Apply supervised machine learning techniques to a real-world problem
- Compare multiple regression algorithms (Linear, Ridge, Lasso, Random Forest, XGBoost)
- Build an end-to-end ML pipeline: Data → Preprocessing → Training → Evaluation → Deployment
- Create an interactive web interface for predictions

---

## 🗂️ Project Structure

```
house_price_prediction/
│
├── data/
│   ├── raw/
│   │   └── housing_data.csv          # Raw dataset
│   └── processed/
│       └── processed_data.csv        # Cleaned & processed data
│
├── models/
│   ├── best_model.pkl                # Saved best model
│   └── scaler.pkl                    # Feature scaler
│
├── notebooks/
│   └── EDA_and_Modeling.ipynb        # Jupyter Notebook (EDA + Model Training)
│
├── src/
│   ├── data_preprocessing.py         # Data cleaning & feature engineering
│   ├── model_training.py             # Model training & evaluation
│   ├── model_evaluation.py           # Metrics & visualizations
│   └── predict.py                    # Prediction utility
│
├── static/
│   └── style.css                     # Web UI stylesheet
│
├── templates/
│   └── index.html                    # Web UI HTML
│
├── reports/
│   └── project_report.md             # Detailed project report
│
├── app.py                            # Flask web application
├── requirements.txt                  # Python dependencies
├── config.py                         # Project configuration
└── README.md                         # This file
```

---

## 🧠 Algorithms Used

| Algorithm | Type | Use |
|-----------|------|-----|
| Linear Regression | Baseline | Simple prediction |
| Ridge Regression | Regularized | Handle multicollinearity |
| Lasso Regression | Regularized | Feature selection |
| Random Forest | Ensemble | Non-linear patterns |
| XGBoost | Gradient Boosting | Best performance |

---

## 📊 Dataset Features

| Feature | Description |
|---------|-------------|
| area | Total area in sq. ft. |
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| stories | Number of floors |
| mainroad | Connected to main road (yes/no) |
| guestroom | Has guest room (yes/no) |
| basement | Has basement (yes/no) |
| hotwaterheating | Hot water heating (yes/no) |
| airconditioning | Air conditioning (yes/no) |
| parking | Number of parking spots |
| prefarea | In preferred area (yes/no) |
| furnishingstatus | Furnished/semi/unfurnished |
| **price** | **Target: House price (₹)** |

---

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate & Preprocess Data
```bash
python src/data_preprocessing.py
```

### 3. Train Models
```bash
python src/model_training.py
```

### 4. Evaluate Models
```bash
python src/model_evaluation.py
```

### 5. Run Web App
```bash
python app.py
```
Then open: `http://localhost:5000`

---

## 📈 Results Summary

| Model | R² Score | RMSE |
|-------|----------|------|
| Linear Regression | ~0.67 | ~1.2M |
| Ridge Regression | ~0.67 | ~1.2M |
| Lasso Regression | ~0.65 | ~1.3M |
| Random Forest | ~0.87 | ~0.8M |
| **XGBoost** | **~0.89** | **~0.75M** |

---

## 👨‍🎓 Submitted By

- **Course**: Automated Software Testing (AST)
- **Project Type**: Testing Project

---
