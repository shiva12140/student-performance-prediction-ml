"""Model training and comparison pipeline for Student Performance Prediction."""
from __future__ import annotations
import sys
from pathlib import Path
import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split

SRC_DIR = Path(__file__).parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from data_loader import load_data
from feature_engineering import create_derived_features
from preprocessing import DataPreprocessor

NUMERICAL_COLS = [
    "age",
    "study_hours",
    "attendance",
    "previous_grade",
    "hours_sleep",
    "extracurricular_hours",
    "study_efficiency",
    "academic_balance",
    "performance_momentum",
]

CATEGORICAL_COLS = [
    "gender",
    "parent_education",
    "has_internet",
    "study_method",
    "transport",
]


def train_and_evaluate(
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

    preprocessor = DataPreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw, NUMERICAL_COLS, CATEGORICAL_COLS)
    X_test = preprocessor.transform(X_test_raw, NUMERICAL_COLS, CATEGORICAL_COLS)

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    best_name = None
    best_model = None
    best_score = -1.0

    print("=== Model Comparison ===")
    for name, clf in candidates.items():
        cv_scores = cross_val_score(clf, X_train, y_train, cv=5)
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        test_acc = accuracy_score(y_test, preds)
        test_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
        print(f"{name:20s} | CV: {cv_scores.mean():.4f} | Acc: {test_acc:.4f} | F1: {test_f1:.4f}")
        if test_f1 > best_score:
            best_score = test_f1
            best_name = name
            best_model = clf

    print(f"\nSelected Best Model: {best_name} (Weighted F1: {best_score:.4f})")
    print(classification_report(y_test, best_model.predict(X_test)))

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, models_dir / "best_model.pkl")
    preprocessor.save(models_dir / "preprocessor.pkl")
    joblib.dump(list(X_train.columns), models_dir / "feature_names.pkl")
    joblib.dump(NUMERICAL_COLS, models_dir / "numerical_cols.pkl")
    joblib.dump(CATEGORICAL_COLS, models_dir / "categorical_cols.pkl")
    print(f"Saved model artifacts to '{models_dir}'")


if __name__ == "__main__":
    train_and_evaluate()
