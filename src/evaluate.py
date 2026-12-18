from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from preprocessing import load_and_preprocess


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
IMAGE_DIR = BASE_DIR / "images"

IMAGE_DIR.mkdir(exist_ok=True)


def evaluate_models():

    X_train, X_test, y_train, y_test, scaler = (
        load_and_preprocess()
    )

    model_names = [
        "logistic_regression",
        "logistic_regression_smote",
        "random_forest",
        "random_forest_smote"
    ]

    results = []

    for name in model_names:

        model = joblib.load(
            MODEL_DIR / f"{name}.joblib"
        )

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, y_pred, zero_division=0
            ),
            "ROC AUC": roc_auc_score(y_test, y_prob),
            "Average Precision": average_precision_score(
                y_test, y_prob
            )
        })

        print(f"\nModel: {name}")

        print(classification_report(
            y_test, y_pred, zero_division=0
        ))

        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 4))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Fraud"],
            yticklabels=["Normal", "Fraud"]
        )

        plt.title(name.replace("_", " ").title())
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        plt.savefig(
            IMAGE_DIR / f"{name}_confusion_matrix.png"
        )

        plt.close()

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        BASE_DIR / "model_results.csv",
        index=False
    )

    print("\nModel Comparison:")
    print(results_df.to_string(index=False))

    results_df.set_index("Model")[
        ["Precision", "Recall", "F1 Score", "Average Precision"]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        IMAGE_DIR / "model_comparison.png"
    )

    plt.close()


if __name__ == "__main__":
    evaluate_models()