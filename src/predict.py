from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_NAMES = [
    "logistic_regression",
    "logistic_regression_smote",
    "random_forest",
    "random_forest_smote"
]


@lru_cache(maxsize=4)
def load_model(model_name):

    if model_name not in MODEL_NAMES:
        raise ValueError("Invalid model name")

    model = joblib.load(
        MODEL_DIR / f"{model_name}.joblib"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.joblib"
    )

    features = joblib.load(
        MODEL_DIR / "feature_names.joblib"
    )

    return model, scaler, features


def predict_transaction(
    transaction,
    model_name="random_forest"
):

    model, scaler, features = load_model(model_name)

    df = pd.DataFrame([transaction])
    df = df[features].copy()

    df["Amount"] = scaler.transform(
        df[["Amount"]]
    ).ravel()

    prediction = int(model.predict(df)[0])

    probability = float(
        model.predict_proba(df)[0][1]
    )

    return {
        "prediction": prediction,
        "fraud_probability": probability,
        "status": (
            "Fraudulent Transaction"
            if prediction == 1
            else "Normal Transaction"
        )
    }