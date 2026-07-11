"""
Student Performance Prediction Tool
-----------------------------------
Trains a linear regression model to predict a student's exam score from a
few study-habit inputs (hours studied, attendance, sleep, previous score,
practice tests).

Steps:
  1. Load the CSV with pandas.
  2. Clean it (drop duplicates, impute missing attendance).
  3. Train/test split.
  4. Fit scikit-learn LinearRegression.
  5. Report R^2 and MAE on the held-out test set.
  6. Save a feature-importance chart and a predicted-vs-actual chart.
  7. Persist the fitted model to models/model.joblib.

Run:  python train.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/student_habits.csv")
MODEL_PATH = Path("models/model.joblib")
OUTPUT_DIR = Path("outputs")
FEATURES = [
    "hours_studied",
    "attendance",
    "sleep_hours",
    "previous_score",
    "practice_tests",
]
TARGET = "exam_score"


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load the raw CSV and handle the small amount of messiness in it."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows.")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate rows.")

    # A few attendance values are missing -> fill with the column median.
    missing = int(df["attendance"].isna().sum())
    if missing:
        median = df["attendance"].median()
        df["attendance"] = df["attendance"].fillna(median)
        print(f"Filled {missing} missing attendance values with median {median:.1f}.")

    return df


def train_and_evaluate(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    print("\n=== Test-set performance ===")
    print(f"R^2 : {r2:.3f}")
    print(f"MAE : {mae:.2f} points")

    print("\n=== Which inputs matter most? (model coefficients) ===")
    coefs = pd.Series(model.coef_, index=FEATURES).sort_values(key=np.abs, ascending=False)
    for name, val in coefs.items():
        print(f"  {name:16s} {val:+.3f}")

    return model, coefs, y_test, preds, r2, mae


def make_plots(coefs: pd.Series, y_test, preds, r2: float):
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1) Feature importance (absolute coefficient size).
    plt.figure(figsize=(7, 4))
    order = coefs.abs().sort_values().index
    plt.barh(order, coefs.abs()[order], color="#4C72B0")
    plt.xlabel("Absolute coefficient (points per unit)")
    plt.title("Which study habits drive exam score?")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=120)
    plt.close()

    # 2) Predicted vs actual.
    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, preds, alpha=0.4, color="#4C72B0", edgecolor="none")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "--", color="#C44E52", label="perfect prediction")
    plt.xlabel("Actual exam score")
    plt.ylabel("Predicted exam score")
    plt.title(f"Predicted vs actual (R\u00b2 = {r2:.2f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "predictions_vs_actual.png", dpi=120)
    plt.close()

    print(f"\nSaved charts to {OUTPUT_DIR}/")


def main():
    df = load_and_clean(DATA_PATH)
    model, coefs, y_test, preds, r2, mae = train_and_evaluate(df)
    make_plots(coefs, y_test, preds, r2)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
