"""
ml/preprocessing.py
--------------------
Data loading, cleaning, and feature engineering for the student dataset.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    STUDENT_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
    RANDOM_STATE,
)
from utils.helpers import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """
    Handles all data preparation steps:
    - Loading CSV
    - Missing value imputation
    - Feature / target split
    - Train-test split
    - Standard scaling
    """

    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self._is_fitted: bool = False

    # ── Public interface ──────────────────────────────────────────────────────

    def load_and_prepare(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: load → clean → split → scale.

        Returns:
            X_train, X_test, y_train, y_test  (numpy arrays)
        """
        df = self._load_data()
        df = self._clean(df)
        X, y = self._split_features_target(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        X_train_scaled = self._fit_transform(X_train)
        X_test_scaled = self._transform(X_test)

        logger.info(
            "Preprocessing complete. Train: %d  Test: %d", len(X_train), len(X_test)
        )
        return X_train_scaled, X_test_scaled, y_train, y_test

    def transform_single(self, data: dict) -> np.ndarray:
        """
        Transform a single student record for inference.

        Args:
            data: Dict mapping feature name → float value.

        Returns:
            Scaled 2-D numpy array of shape (1, n_features).

        Raises:
            RuntimeError: If scaler has not been fitted yet.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Scaler is not fitted. Call load_and_prepare() first "
                "or load a pre-trained preprocessor."
            )
        row = np.array([[data[col] for col in FEATURE_COLUMNS]], dtype=float)
        return self.scaler.transform(row)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _load_data(self) -> pd.DataFrame:
        """Load CSV from the configured path."""
        if not STUDENT_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Dataset not found at {STUDENT_DATA_PATH}. "
                "Run `python dataset/generate_dataset.py` first."
            )
        df = pd.read_csv(STUDENT_DATA_PATH)
        logger.info("Loaded dataset: %d rows, %d columns", *df.shape)
        return df

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values with column medians (CoW-safe)."""
        missing_before = df.isnull().sum().sum()
        if missing_before:
            logger.info("Imputing %d missing values with column medians.", missing_before)
            for col in FEATURE_COLUMNS:
                if col in df.columns:
                    # CoW-safe: assign back to the DataFrame directly
                    df = df.assign(**{col: df[col].fillna(df[col].median())})
        # Confirm no NaNs remain in feature columns
        remaining = df[FEATURE_COLUMNS].isnull().sum().sum()
        if remaining:
            logger.warning("Still %d NaN(s) after imputation; dropping affected rows.", remaining)
            df = df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
        return df

    def _split_features_target(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Return (X, y) with only the required columns."""
        missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Dataset is missing columns: {missing_cols}")
        X = df[FEATURE_COLUMNS]
        y = df[TARGET_COLUMN]
        return X, y

    def _fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler on training data and transform."""
        scaled = self.scaler.fit_transform(X)
        self._is_fitted = True
        return scaled

    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Transform using already-fitted scaler."""
        return self.scaler.transform(X)
