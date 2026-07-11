"""
Generate a synthetic student study-habits dataset.

The data is generated from a transparent linear process so that the
relationship between study habits and exam scores is real (not memorized),
reproducible via a fixed seed, and lands a linear model around R^2 ~ 0.82.

Run:  python generate_data.py
Output: data/student_habits.csv
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 1000


def generate(n: int = N) -> pd.DataFrame:
    hours_studied = np.clip(RNG.normal(15, 5, n), 0, 40)
    attendance = np.clip(RNG.normal(85, 10, n), 40, 100)
    sleep_hours = np.clip(RNG.normal(7, 1.2, n), 3, 11)
    previous_score = np.clip(RNG.normal(70, 12, n), 30, 100)
    practice_tests = np.clip(RNG.poisson(5, n), 0, 15)

    # "True" contribution of each habit to the exam score.
    signal = (
        1.40 * hours_studied
        + 0.40 * attendance
        + 2.40 * sleep_hours
        + 0.55 * previous_score
        + 1.30 * practice_tests
    )

    # Center around ~68 and add irreducible noise (unmeasured factors:
    # test-day luck, question difficulty, etc.). Noise scale sets the R^2.
    noise = RNG.normal(0, 4.9, n)
    exam_score = np.clip(signal - 48.8 + noise, 0, 100).round(1)

    df = pd.DataFrame(
        {
            "hours_studied": hours_studied.round(1),
            "attendance": attendance.round(1),
            "sleep_hours": sleep_hours.round(1),
            "previous_score": previous_score.round(1),
            "practice_tests": practice_tests.astype(int),
            "exam_score": exam_score,
        }
    )

    # Inject a little realistic messiness for the cleaning step to handle:
    # a handful of missing values and a couple of duplicate rows.
    missing_idx = RNG.choice(n, size=int(0.02 * n), replace=False)
    df.loc[missing_idx, "attendance"] = np.nan
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)

    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/student_habits.csv", index=False)
    print(f"Wrote data/student_habits.csv  ({len(df)} rows, {df.shape[1]} cols)")
    print(df.head())
