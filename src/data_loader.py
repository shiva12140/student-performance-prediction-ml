"""Dataset loading utilities."""
from __future__ import annotations
from pathlib import Path
import pandas as pd


def load_data(file_path: str | Path = "data/student_data.csv") -> pd.DataFrame:
    """Loads the student performance CSV dataset."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Run 'python3 src/create_dataset.py' first."
        )
    return pd.read_csv(path)
