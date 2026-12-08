"""Tüm modeller için ortak ölçüm."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from yargucu.evaluation.metrics import evaluate_predictions

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def best_f1_threshold(y_val: np.ndarray, proba_val: np.ndarray) -> float:
    """F1'i en büyük yapan eşik. Yalnızca doğrulama verisiyle çağrılır."""
    precision, recall, thresholds = precision_recall_curve(y_val, proba_val)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def score(y: np.ndarray, proba: np.ndarray, threshold: float | None = None) -> dict:
    """threshold=None -> 0,5 (p > 0,5; yargucu'nun ağırlıklı çoğunluk oyu ile aynı)."""
    pred = proba > 0.5 if threshold is None else proba >= threshold
    result = evaluate_predictions(y, pred.astype(int))
    result["confusion_matrix"] = result["confusion_matrix"].tolist()
    result["roc_auc"] = float(roc_auc_score(y, proba))
    result["pr_auc"] = float(average_precision_score(y, proba))
    return result


def mean_std(rows: list[dict]) -> dict:
    return {
        key: {"mean": float(np.mean([r[key] for r in rows])), "std": float(np.std([r[key] for r in rows]))}
        for key in METRICS
    }
