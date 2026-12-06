"""Hyperparameter tuning script using GridSearchCV."""
from __future__ import annotations
import sys
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split

SRC_DIR = Path(__file__).parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from data_loader import load_data
from feature_engineering import create_derived_features
from preprocessing import DataPreprocessor
from train_models import CATEGORICAL_COLS, NUMERICAL_COLS


def tune_best_model(
    data_path: Path = ROOT_DIR / "data" / "student_data.csv",
    models_dir: Path = ROOT_DIR / "models",
):
    df = load_data(data_path)
    df = create_derived_features(df)
    X = df[NUMERICAL_COLS + CATEGORICAL_COLS]
    y = df["performance_category"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = DataPreprocessor.load(models_dir / "preprocessor.pkl")
    X_train = preprocessor.transform(X_train_raw, NUMERICAL_COLS, CATEGORICAL_COLS)
    X_test = preprocessor.transform(X_test_raw, NUMERICAL_COLS, CATEGORICAL_COLS)

    base_model = joblib.load(models_dir / "best_model.pkl")

    if isinstance(base_model, LogisticRegression):
        param_grid = {"C": [0.1, 1.0, 5.0, 10.0], "solver": ["lbfgs"]}
        estimator = LogisticRegression(max_iter=1000, random_state=42)
    else:
        param_grid = {"n_estimators": [100, 200, 300], "max_depth": [None, 8, 12]}
        estimator = RandomForestClassifier(random_state=42)

    grid = GridSearchCV(estimator, param_grid, cv=5, n_jobs=-1)
    grid.fit(X_train, y_train)

    base_acc = accuracy_score(y_test, base_model.predict(X_test))
    tuned_acc = accuracy_score(y_test, grid.best_estimator_.predict(X_test))

    print(f"Best Params: {grid.best_params_}")
    print(f"Base Accuracy:  {base_acc:.4f}")
    print(f"Tuned Accuracy: {tuned_acc:.4f}")

    joblib.dump(grid.best_estimator_, models_dir / "best_model_tuned.pkl")
    print(f"Saved tuned model to '{models_dir / 'best_model_tuned.pkl'}'")


if __name__ == "__main__":
    tune_best_model()
