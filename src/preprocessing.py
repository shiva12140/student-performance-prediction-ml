"""Preprocessing pipeline for numerical scaling and categorical encoding."""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler


class DataPreprocessor:
    """Fits and applies imputation, scaling, and label encoding consistently."""

    def __init__(self):
        self.numerical_imputer = SimpleImputer(strategy="mean")
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        categorical_cols: List[str],
    ) -> "DataPreprocessor":
        num_imputed = self.numerical_imputer.fit_transform(df[numerical_cols])
        self.scaler.fit(num_imputed)

        self.label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            le.fit(df[col].fillna("Unknown").astype(str))
            self.label_encoders[col] = le

        self.is_fitted = True
        return self

    def transform(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        categorical_cols: List[str],
    ) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("DataPreprocessor must be fitted before calling transform().")

        num_imputed = self.numerical_imputer.transform(df[numerical_cols])
        num_scaled = self.scaler.transform(num_imputed)
        out = pd.DataFrame(
            num_scaled,
            columns=[f"{col}_scaled" for col in numerical_cols],
            index=df.index,
        )

        for col in categorical_cols:
            le = self.label_encoders[col]
            known = set(le.classes_)
            fallback = le.classes_[0]
            series = df[col].fillna(fallback).astype(str).apply(
                lambda val: val if val in known else fallback
            )
            out[f"{col}_encoded"] = le.transform(series)

        return out

    def fit_transform(
        self,
        df: pd.DataFrame,
        numerical_cols: List[str],
        categorical_cols: List[str],
    ) -> pd.DataFrame:
        self.fit(df, numerical_cols, categorical_cols)
        return self.transform(df, numerical_cols, categorical_cols)

    def save(self, file_path: str | Path) -> None:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, file_path: str | Path) -> "DataPreprocessor":
        return joblib.load(file_path)
