from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"


def load_and_preprocess():

    df = pd.read_csv(DATA_PATH)

    df = df.drop_duplicates()
    df = df.dropna()

    # Separate features and target
    X = df.drop(columns=["Class", "Time"])
    y = df["Class"]

    # Split before scaling and SMOTE
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()

    X_train["Amount"] = scaler.fit_transform(
        X_train[["Amount"]]
    ).ravel()

    X_test["Amount"] = scaler.transform(
        X_test[["Amount"]]
    ).ravel()

    return X_train, X_test, y_train, y_test, scaler


if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler = (
        load_and_preprocess()
    )

    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nPreprocessing completed successfully.")