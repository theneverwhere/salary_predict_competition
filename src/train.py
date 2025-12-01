"""
Lightweight baseline training script.

Usage:
    python -m src.train --target target_column_name
"""

from pathlib import Path
import argparse

import joblib
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data_io import load_raw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def build_preprocessor() -> ColumnTransformer:
    """
    Build a simple preprocessing pipeline that imputes missing values and one-hot encodes categoricals.
    """
    numeric_selector = make_column_selector(dtype_include=["number"])
    categorical_selector = make_column_selector(dtype_exclude=["number"])

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_selector),
            ("cat", categorical_pipe, categorical_selector),
        ],
        remainder="drop",
    )
    return preprocessor


def get_pipeline() -> Pipeline:
    """
    Assemble preprocessing and model into a single pipeline.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def run_training(target_column: str, test_size: float = 0.2, seed: int = 42) -> None:
    train_df, _ = load_raw()
    if target_column not in train_df.columns:
        raise ValueError(f"Target column '{target_column}' not found in train data.")

    y = train_df[target_column]
    X = train_df.drop(columns=[target_column])

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    pipeline = get_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_valid)
    mae = mean_absolute_error(y_valid, preds)
    rmse = mean_squared_error(y_valid, preds, squared=False)

    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    model_path = MODELS_DIR / "baseline_rf.joblib"
    joblib.dump(pipeline, model_path)

    print(f"Validation MAE: {mae:.4f}")
    print(f"Validation RMSE: {rmse:.4f}")
    print(f"Saved model to: {model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline salary predictor.")
    parser.add_argument(
        "--target",
        required=True,
        help="Name of the target column in the training data.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to use for validation split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting and model training.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(target_column=args.target, test_size=args.test_size, seed=args.seed)
