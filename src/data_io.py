"""
Utility helpers for loading raw Kaggle data and saving processed artifacts.
"""

from pathlib import Path
from typing import Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def load_raw(train_name: str = "train_contest.csv", test_name: str = "for_prediction.csv") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw train and test data from the data/raw directory.
    """
    train_path = RAW_DIR / train_name
    test_path = RAW_DIR / test_name

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def save_processed(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """
    Save processed train/test splits to data/processed for reuse.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train_processed.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test_processed.csv", index=False)
