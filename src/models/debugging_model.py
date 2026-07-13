import joblib
import pandas as pd
import numpy as np

from src.config.paths import MODEL_DATA, XGBOOST_MODEL


def load_data():
    df = pd.read_csv(MODEL_DATA)

    X = df.drop(columns=["qty"])
    y = df["qty"]

    return X, y


def load_model():
    return joblib.load(XGBOOST_MODEL)


def main():

    X, y = load_data()
    model = load_model()

    predictions = model.predict(X)

    results = pd.DataFrame({
        "Actual Qty": y,
        "Predicted Qty": np.round(predictions, 2),
        "Error": np.round(predictions - y, 2)
    })

    print("\n===== RANDOM SAMPLE =====\n")
    print(results.sample(20, random_state=42))

    print("\n===== SUMMARY =====\n")
    print(f"Actual Mean    : {y.mean():.2f}")
    print(f"Predicted Mean : {predictions.mean():.2f}")

    print(f"\nActual Min     : {y.min()}")
    print(f"Predicted Min  : {predictions.min():.2f}")

    print(f"\nActual Max     : {y.max()}")
    print(f"Predicted Max  : {predictions.max():.2f}")


if __name__ == "__main__":
    main()