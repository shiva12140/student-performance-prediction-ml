"""Synthetic dataset generator for Student Performance Prediction."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def categorize_grade(score: float) -> str:
    if score >= 80:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 60:
        return "Average"
    if score >= 50:
        return "Below Average"
    return "Poor"


def create_student_dataset(
    n_samples: int = 500,
    output_path: str | Path = "data/student_data.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """Generates a realistic synthetic student dataset matching project schema."""
    rng = np.random.default_rng(seed)

    age = rng.integers(15, 23, size=n_samples)
    study_hours = np.clip(rng.normal(20, 8.5, size=n_samples), 0, 50)
    attendance = np.clip(rng.normal(85, 13, size=n_samples), 30, 100)
    previous_grade = np.clip(rng.normal(70, 14, size=n_samples), 25, 100)
    hours_sleep = np.clip(rng.normal(7.1, 1.4, size=n_samples), 4, 12)
    extracurricular_hours = np.clip(rng.normal(5, 2.8, size=n_samples), 0, 20)

    gender = rng.choice(["Male", "Female"], size=n_samples)
    parent_education = rng.choice(
        ["High School", "Some College", "Bachelor", "Master", "PhD"],
        size=n_samples,
        p=[0.20, 0.22, 0.30, 0.18, 0.10],
    )
    has_internet = rng.choice(["Yes", "No"], size=n_samples, p=[0.85, 0.15])
    study_method = rng.choice(["Self-study", "Group", "Tutor", "Online"], size=n_samples)
    transport = rng.choice(["Bus", "Car", "Walk", "Bike"], size=n_samples)

    sleep_bonus = np.where((hours_sleep >= 6.5) & (hours_sleep <= 9.0), 4.0, -3.0)
    internet_bonus = np.where(has_internet == "Yes", 2.5, 0.0)
    noise = rng.normal(0, 4.5, size=n_samples)

    final_grade = np.clip(
        0.50 * previous_grade
        + 0.32 * attendance
        + 0.45 * study_hours
        + sleep_bonus
        + internet_bonus
        - 0.15 * extracurricular_hours
        - 7.0
        + noise,
        0,
        100,
    )
    performance_category = [categorize_grade(s) for s in final_grade]

    df = pd.DataFrame(
        {
            "age": age,
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_grade": previous_grade,
            "hours_sleep": hours_sleep,
            "extracurricular_hours": extracurricular_hours,
            "gender": gender,
            "parent_education": parent_education,
            "has_internet": has_internet,
            "study_method": study_method,
            "transport": transport,
            "final_grade": final_grade,
            "performance_category": performance_category,
        }
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Dataset saved to {out} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    create_student_dataset()
