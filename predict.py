"""
Predict an exam score for a single student from the command line.

Example:
    python predict.py --hours_studied 20 --attendance 90 \
        --sleep_hours 7 --previous_score 75 --practice_tests 6
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("models/model.joblib")


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run `python train.py` first.")

    bundle = joblib.load(MODEL_PATH)
    model, features = bundle["model"], bundle["features"]

    parser = argparse.ArgumentParser(description="Predict a student's exam score.")
    parser.add_argument("--hours_studied", type=float, default=15)
    parser.add_argument("--attendance", type=float, default=85)
    parser.add_argument("--sleep_hours", type=float, default=7)
    parser.add_argument("--previous_score", type=float, default=70)
    parser.add_argument("--practice_tests", type=int, default=5)
    args = parser.parse_args()

    row = pd.DataFrame([{f: getattr(args, f) for f in features}])
    pred = float(model.predict(row)[0])
    pred = max(0.0, min(100.0, pred))

    print("Inputs:")
    for f in features:
        print(f"  {f:16s} {getattr(args, f)}")
    print(f"\nPredicted exam score: {pred:.1f} / 100")


if __name__ == "__main__":
    main()
