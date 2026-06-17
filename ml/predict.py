"""
ml/predict.py  –  Load saved model bundle and run inference.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import joblib
from dataclasses import dataclass

from config import MODEL_PATH, PERFORMANCE_LABELS, FEATURE_COLUMNS
from utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class PredictionResult:
    category: str
    label_index: int
    confidence: float
    model_name: str


class PerformancePredictor:
    """Load trained model bundle and predict student performance."""

    def __init__(self) -> None:
        self._bundle: dict = {}
        self._load()

    def predict(self, student_data: dict) -> PredictionResult:
        X = self._preprocess(student_data)
        model = self._bundle["model"]
        label_index = int(model.predict(X)[0])
        category = PERFORMANCE_LABELS.get(label_index, "Unknown")
        confidence = (
            float(model.predict_proba(X)[0][label_index])
            if hasattr(model, "predict_proba")
            else 1.0
        )
        logger.info("Prediction → %s (%.1f%%)", category, confidence * 100)
        return PredictionResult(category, label_index, confidence,
                                self._bundle.get("model_name", "Unknown"))

    def _load(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run `py -3.11 ml/train_model.py` first."
            )
        self._bundle = joblib.load(MODEL_PATH)
        logger.info("Model loaded: %s", self._bundle.get("model_name", "Unknown"))

    def _preprocess(self, data: dict) -> pd.DataFrame:
        scaler = self._bundle["scaler"]
        row = pd.DataFrame([{col: float(data[col]) for col in FEATURE_COLUMNS}])
        return scaler.transform(row)
