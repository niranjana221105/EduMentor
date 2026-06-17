"""
ml/train_model.py
-----------------
Trains multiple scikit-learn classifiers, evaluates them, picks the best one,
and saves it (together with the scaler) using joblib.

Run:
    python ml/train_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
from tabulate import tabulate

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from config import MODEL_PATH, PERFORMANCE_LABELS, RANDOM_STATE
from ml.preprocessing import DataPreprocessor
from utils.helpers import get_logger, ensure_dir

logger = get_logger(__name__)


# ─── Candidate models ─────────────────────────────────────────────────────────
CANDIDATE_MODELS: dict = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE
    ),
    "SVM": CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), cv=3),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}


class ModelTrainer:
    """
    Orchestrates model training, comparison, selection, and persistence.
    """

    def __init__(self) -> None:
        self.preprocessor = DataPreprocessor()
        self.results: list[dict] = []
        self.best_model_name: str = ""
        self.best_model = None

    # ── Public interface ──────────────────────────────────────────────────────

    def run(self) -> None:
        """Full training pipeline."""
        logger.info("=== EduMentor AI – Model Training ===")

        # 1. Preprocess data
        X_train, X_test, y_train, y_test = self.preprocessor.load_and_prepare()

        # 2. Train and evaluate each candidate
        for name, model in CANDIDATE_MODELS.items():
            self._train_evaluate(name, model, X_train, X_test, y_train, y_test)

        # 3. Print comparison table
        self._print_comparison()

        # 4. Select best model
        best = max(self.results, key=lambda r: r["accuracy"])
        self.best_model_name = best["name"]
        self.best_model = CANDIDATE_MODELS[self.best_model_name]

        logger.info("Best model: %s  (accuracy %.4f)", self.best_model_name, best["accuracy"])

        # 5. Print detailed report for best model
        y_pred = self.best_model.predict(X_test)
        self._print_report(y_test, y_pred)

        # 6. Save model + scaler
        self._save(X_train, X_test, y_train, y_test)

    # ── Private helpers ───────────────────────────────────────────────────────

    def _train_evaluate(
        self,
        name: str,
        model,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        logger.info("Training: %s ...", name)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        self.results.append({"name": name, "accuracy": acc, "model": model})
        logger.info("  → Accuracy: %.4f", acc)

    def _print_comparison(self) -> None:
        rows = [
            [r["name"], f"{r['accuracy'] * 100:.2f}%"]
            for r in sorted(self.results, key=lambda r: r["accuracy"], reverse=True)
        ]
        print("\n" + tabulate(rows, headers=["Model", "Accuracy"], tablefmt="fancy_grid"))

    def _print_report(self, y_test: np.ndarray, y_pred: np.ndarray) -> None:
        target_names = [PERFORMANCE_LABELS[i] for i in sorted(PERFORMANCE_LABELS)]
        print("\n=== Classification Report ===")
        print(
            classification_report(
                y_test, y_pred, target_names=target_names, zero_division=0
            )
        )
        print("=== Confusion Matrix ===")
        cm = confusion_matrix(y_test, y_pred)
        rows = [
            [PERFORMANCE_LABELS[i]] + list(row) for i, row in enumerate(cm)
        ]
        headers = ["Actual \\ Predicted"] + [PERFORMANCE_LABELS[i] for i in sorted(PERFORMANCE_LABELS)]
        print(tabulate(rows, headers=headers, tablefmt="fancy_grid"))

    def _save(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
    ) -> None:
        """Re-fit best model on full data, save model + scaler bundle."""
        # Combine train + test for final fit
        X_all = np.vstack([X_train, X_test])
        y_all = np.concatenate([y_train, y_test])
        self.best_model.fit(X_all, y_all)

        bundle = {
            "model": self.best_model,
            "scaler": self.preprocessor.scaler,
            "model_name": self.best_model_name,
            "feature_columns": list(self.preprocessor.scaler.feature_names_in_)
            if hasattr(self.preprocessor.scaler, "feature_names_in_")
            else None,
        }

        ensure_dir(MODEL_PATH.parent)
        joblib.dump(bundle, MODEL_PATH)
        logger.info("Model bundle saved → %s", MODEL_PATH)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
