from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def epistemic_uncertainty(mc_probs: torch.Tensor) -> torch.Tensor:
    """Variance across MC passes; shape input: [T, B, K], output: [B]."""
    return mc_probs.var(dim=0).mean(dim=1)


def aleatoric_uncertainty(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    s = alpha.sum(dim=1)
    return num_classes / (s + 1e-8)


def risk_coverage_curve(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-confidence)
    sorted_correct = correct[order].astype(np.float32)
    coverage = np.arange(1, len(sorted_correct) + 1, dtype=np.float32) / max(1, len(sorted_correct))
    risk = 1.0 - (np.cumsum(sorted_correct) / np.arange(1, len(sorted_correct) + 1, dtype=np.float32))
    return coverage, risk


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    coverage, risk = risk_coverage_curve(confidence, correct)
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:
        integrate = np.trapz
    return float(integrate(risk, coverage))


def selective_accuracy(confidence: np.ndarray, correct: np.ndarray, coverage_target: float = 0.8) -> float:
    k = max(1, int(np.floor(len(confidence) * coverage_target)))
    order = np.argsort(-confidence)
    top_correct = correct[order][:k]
    return float(np.mean(top_correct))


def error_detection_auroc(confidence: np.ndarray, correct: np.ndarray) -> float:
    labels = 1 - correct.astype(np.int32)  # 1 means error
    scores = 1.0 - confidence
    if np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def ood_detection_metrics(id_confidence: np.ndarray, ood_confidence: np.ndarray) -> dict[str, float]:
    id_scores = 1.0 - id_confidence
    ood_scores = 1.0 - ood_confidence
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate([np.zeros_like(id_scores, dtype=np.int32), np.ones_like(ood_scores, dtype=np.int32)])

    metrics: dict[str, float] = {}
    if np.unique(labels).size < 2:
        metrics["ood_auroc"] = float("nan")
        metrics["ood_aupr"] = float("nan")
        metrics["tnr_at_tpr95"] = float("nan")
        return metrics

    metrics["ood_auroc"] = float(roc_auc_score(labels, scores))
    metrics["ood_aupr"] = float(average_precision_score(labels, scores))

    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.where(tpr >= 0.95)[0]
    if len(idx) == 0:
        metrics["tnr_at_tpr95"] = float("nan")
    else:
        metrics["tnr_at_tpr95"] = float(1.0 - fpr[idx[0]])
    return metrics
