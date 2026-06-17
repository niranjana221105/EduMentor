"""
generate_dataset.py
-------------------
Generates a synthetic student dataset and saves it to student_data.csv.
Run this script once to create the dataset:
    python dataset/generate_dataset.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
N = 600  # number of student records


def assign_performance(row: dict) -> int:
    """
    Rule-based label assignment so the dataset is realistic.
    Returns: 0=Needs Improvement, 1=Average, 2=Good, 3=Excellent
    """
    score = (
        row["attendance"] * 0.20
        + row["study_hours"] * 2.5
        + row["previous_marks"] * 0.25
        + row["internal_marks"] * 0.30
        + row["assignment_completion"] * 0.15
        + row["sleep_hours"] * 1.0
        - row["internet_usage"] * 0.5
    )

    if score >= 70:
        return 3  # Excellent
    elif score >= 55:
        return 2  # Good
    elif score >= 40:
        return 1  # Average
    else:
        return 0  # Needs Improvement


def generate() -> pd.DataFrame:
    data = {
        "attendance": RNG.integers(40, 101, N).astype(float),          # %
        "study_hours": RNG.uniform(0.5, 8.0, N).round(1),              # hrs/day
        "previous_marks": RNG.integers(30, 101, N).astype(float),      # out of 100
        "internal_marks": RNG.integers(20, 51, N).astype(float),       # out of 50
        "assignment_completion": RNG.integers(0, 101, N).astype(float),# %
        "sleep_hours": RNG.uniform(4.0, 9.0, N).round(1),              # hrs/day
        "internet_usage": RNG.uniform(0.5, 8.0, N).round(1),          # hrs/day
    }

    df = pd.DataFrame(data)

    # Introduce ~5 % missing values to make preprocessing realistic
    for col in ["study_hours", "sleep_hours", "internet_usage"]:
        mask = RNG.random(N) < 0.05
        df.loc[mask, col] = np.nan

    df["performance"] = df.apply(
        lambda r: assign_performance(r.to_dict()), axis=1
    )

    return df


if __name__ == "__main__":
    out_path = Path(__file__).parent / "student_data.csv"
    df = generate()
    df.to_csv(out_path, index=False)
    print(f"Dataset saved → {out_path}  ({len(df)} rows)")
    print(df["performance"].value_counts().sort_index())
