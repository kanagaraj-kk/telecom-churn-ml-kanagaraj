from fastapi import FastAPI
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI()

# -----------------------------
# Absolute path handling
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

# Load model & scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])

    # Simple derived feature
    df["TotalCharges"] = df["MonthlyCharges"] * df["tenure"]

    # Encode categoricals (basic)
    df = pd.get_dummies(df)

    # Align columns with model
    model_features = model.feature_names_in_
    df = df.reindex(columns=model_features, fill_value=0)

    prob = model.predict_proba(df)[0][1]

    risk = (
        "High" if prob > 0.7 else
        "Medium" if prob > 0.4 else
        "Low"
    )

    return {
        "churn_probability": round(float(prob), 2),
        "churn_risk": risk
    }
