"""Feature engineering utilities for Student Performance Prediction."""
import numpy as np
import pandas as pd


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds domain-inspired derived features without mutating the input frame."""
    out = df.copy()

    # Efficiency combining weekly study effort and class attendance
    out["study_efficiency"] = (out["study_hours"] / 50.0) * (out["attendance"] / 100.0)

    # Balance between sleep/recovery and extracurricular commitment
    sleep_norm = np.clip(out["hours_sleep"] / 9.0, 0.0, 1.0)
    extra_norm = np.clip(out["extracurricular_hours"] / 20.0, 0.0, 1.0)
    out["academic_balance"] = 0.65 * sleep_norm + 0.35 * (1.0 - extra_norm)

    # Momentum across previous grades and consistency in attendance
    out["performance_momentum"] = (
        0.55 * (out["previous_grade"] / 100.0) + 0.45 * (out["attendance"] / 100.0)
    )

    return out
