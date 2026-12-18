from pathlib import Path

import joblib
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from preprocessing import load_and_preprocess


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)


def train_models():

    X_train, X_test, y_train, y_test, scaler = (
        load_and_preprocess()
    )

    print("Original training distribution:")
    print(y_train.value_counts())

    # Apply SMOTE only to training data
    smote = SMOTE(random_state=42)

    X_smote, y_smote = smote.fit_resample(
        X_train, y_train
    )

    print("\nAfter SMOTE:")
    print(y_smote.value_counts())

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "logistic_regression_smote": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "random_forest_smote": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    }

    for name, model in models.items():

        print(f"\nTraining {name}...")

        if name.endswith("_smote"):
            model.fit(X_smote, y_smote)
        else:
            model.fit(X_train, y_train)

        joblib.dump(
            model,
            MODEL_DIR / f"{name}.joblib"
        )

        print(f"{name} saved successfully.")

    joblib.dump(
        scaler,
        MODEL_DIR / "scaler.joblib"
    )

    joblib.dump(
        X_train.columns.tolist(),
        MODEL_DIR / "feature_names.joblib"
    )

    print("\nAll models trained successfully.")


if __name__ == "__main__":
    train_models()