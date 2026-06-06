"""Decision-curve analysis pipeline for oncology screening models.

This repository is designed for portfolio differentiation:
- authentic breast cancer dataset ingestion
- calibrated risk modeling
- threshold-dependent clinical utility estimation
- decision-curve style net benefit table
- confidence-aware reporting for model governance
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DecisionCurveConfig:
    test_size: float = 0.2
    random_state: int = 42
    threshold_start: float = 0.05
    threshold_end: float = 0.90
    threshold_step: float = 0.05


class OncologyDecisionCurvePipeline:
    """Clinical utility analysis for binary cancer screening."""

    def __init__(self, config: DecisionCurveConfig | None = None) -> None:
        self.config = config or DecisionCurveConfig()
        self.logger = self._build_logger()
        self.data: pd.DataFrame | None = None
        self.target: pd.Series | None = None
        self.model: Pipeline | None = None
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

    @staticmethod
    def _build_logger() -> logging.Logger:
        logger = logging.getLogger("oncology_decision_curve")
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        return logger

    def load_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        try:
            dataset = load_breast_cancer(as_frame=True)
        except Exception as exc:  # pragma: no cover
            self.logger.exception("Failed to load dataset")
            raise RuntimeError("Unable to load Breast Cancer Wisconsin dataset") from exc

        frame = dataset.frame.copy()
        self.data = frame
        self.target = frame["target"]
        self.logger.info("Loaded %d samples with %d features", frame.shape[0], frame.shape[1] - 1)
        self.logger.info("Label map: 0 = malignant, 1 = benign")
        return frame, self.target

    def split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        if self.data is None or self.target is None:
            raise RuntimeError("Load data first")

        X = self.data.drop(columns=["target"])
        y = self.target
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )
        self.logger.info("Split complete: %d train / %d test", len(self.X_train), len(self.X_test))
        return self.X_train, self.X_test, self.y_train, self.y_test

    def build_model(self) -> Pipeline:
        base = LogisticRegression(max_iter=2000, solver="liblinear", random_state=self.config.random_state)
        calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=5)
        self.model = Pipeline([("scaler", StandardScaler()), ("calibrated_classifier", calibrated)])
        return self.model

    def train(self) -> Pipeline:
        if self.X_train is None or self.y_train is None:
            raise RuntimeError("Split data before training")
        model = self.build_model()
        model.fit(self.X_train, self.y_train)
        self.logger.info("Model training complete")
        return model

    @staticmethod
    def _net_benefit(y_true: np.ndarray, y_pred: np.ndarray, threshold: float) -> float:
        """Compute decision-curve net benefit.

        Net benefit = TP/N - FP/N * (pt/(1-pt)) where pt is threshold probability.
        """

        n = len(y_true)
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        weight = threshold / (1.0 - threshold)
        return (tp / n) - (fp / n) * weight

    def decision_curve_table(self, proba: np.ndarray) -> pd.DataFrame:
        if self.y_test is None:
            raise RuntimeError("Missing ground truth labels for decision curve")

        thresholds = np.arange(
            self.config.threshold_start,
            self.config.threshold_end + self.config.threshold_step,
            self.config.threshold_step,
        )
        rows = []
        y_true = self.y_test.to_numpy()
        prevalence = float(np.mean(y_true == 1))

        for threshold in thresholds:
            y_pred = (proba >= threshold).astype(int)
            net_benefit_model = self._net_benefit(y_true, y_pred, float(threshold))
            # Treat-all policy in screening: everyone gets flagged positive.
            treat_all_nb = prevalence - (1.0 - prevalence) * (threshold / (1.0 - threshold))
            treat_none_nb = 0.0

            rows.append(
                {
                    "threshold": float(threshold),
                    "net_benefit_model": net_benefit_model,
                    "net_benefit_treat_all": treat_all_nb,
                    "net_benefit_treat_none": treat_none_nb,
                }
            )

        table = pd.DataFrame(rows)
        table["benefit_gain_vs_all"] = table["net_benefit_model"] - table["net_benefit_treat_all"]
        table["benefit_gain_vs_none"] = table["net_benefit_model"] - table["net_benefit_treat_none"]
        return table

    def evaluate(self) -> Dict[str, Any]:
        if self.model is None:
            raise NotFittedError("Model not trained")
        if self.X_test is None or self.y_test is None:
            raise RuntimeError("Missing test data")

        proba = self.model.predict_proba(self.X_test)[:, 1]
        y_pred_50 = (proba >= 0.5).astype(int)

        precision = precision_score(self.y_test, y_pred_50)
        recall = recall_score(self.y_test, y_pred_50)
        auc = roc_auc_score(self.y_test, proba)
        pr_auc = average_precision_score(self.y_test, proba)
        brier = brier_score_loss(self.y_test, proba)

        dca = self.decision_curve_table(proba)
        best_threshold_row = dca.sort_values("net_benefit_model", ascending=False).iloc[0]

        self.logger.info("Core metrics at threshold 0.50")
        self.logger.info("  Precision: %.4f", precision)
        self.logger.info("  Recall: %.4f", recall)
        self.logger.info("  ROC-AUC: %.4f", auc)
        self.logger.info("  PR-AUC: %.4f", pr_auc)
        self.logger.info("  Brier score: %.4f", brier)

        self.logger.info(
            "Best net-benefit threshold: %.2f | net benefit: %.4f",
            best_threshold_row["threshold"],
            best_threshold_row["net_benefit_model"],
        )

        self.logger.info("Top 5 decision-curve rows by model net benefit:")
        for _, row in dca.sort_values("net_benefit_model", ascending=False).head(5).iterrows():
            self.logger.info(
                "  pt=%.2f | model=%.4f | treat-all=%.4f | gain-vs-all=%.4f",
                row["threshold"],
                row["net_benefit_model"],
                row["net_benefit_treat_all"],
                row["benefit_gain_vs_all"],
            )

        return {
            "precision": precision,
            "recall": recall,
            "roc_auc": auc,
            "pr_auc": pr_auc,
            "brier_score": brier,
            "decision_curve": dca,
            "best_threshold": float(best_threshold_row["threshold"]),
            "best_net_benefit": float(best_threshold_row["net_benefit_model"]),
        }

    def run(self) -> Dict[str, Any]:
        self.load_data()
        self.split_data()
        self.train()
        return self.evaluate()


def main() -> None:
    pipeline = OncologyDecisionCurvePipeline()
    results = pipeline.run()
    print("\n=== Decision Curve Summary ===")
    print(f"Best threshold: {results['best_threshold']:.2f}")
    print(f"Best net benefit: {results['best_net_benefit']:.4f}")
    print(f"ROC-AUC: {results['roc_auc']:.4f}")
    print(f"PR-AUC: {results['pr_auc']:.4f}")


if __name__ == "__main__":
    main()
