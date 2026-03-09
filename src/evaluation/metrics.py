from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def brier_score_multiclass(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> float:
    y_one_hot = np.eye(num_classes)[y_true]
    return float(np.mean(np.sum((probs - y_one_hot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        if not np.any(in_bin):
            continue
        bin_acc = accuracies[in_bin].mean()
        bin_conf = confidences[in_bin].mean()
        ece += np.abs(bin_acc - bin_conf) * in_bin.mean()
    return float(ece)


def aggregate_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    y_pred = probs.argmax(axis=1)
    metrics = classification_metrics(y_true, y_pred)
    metrics["brier"] = brier_score_multiclass(y_true, probs, num_classes)
    metrics["ece"] = expected_calibration_error(y_true, probs)
    return metrics
