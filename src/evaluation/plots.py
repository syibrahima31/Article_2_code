from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.uq.metrics import risk_coverage_curve


def _predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-8, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def save_confusion_matrix(y_true: np.ndarray, probs: np.ndarray, path: str | Path) -> None:
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_reliability_diagram(y_true: np.ndarray, probs: np.ndarray, path: str | Path, n_bins: int = 15) -> None:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = []
    bin_accs = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi)
        if not np.any(in_bin):
            continue
        bin_centers.append((lo + hi) / 2)
        bin_accs.append(float(accuracies[in_bin].mean()))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    if len(bin_centers) > 0:
        ax.plot(bin_centers, bin_accs, marker="o", label="Model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability Diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_risk_coverage(confidence: np.ndarray, correct: np.ndarray, path: str | Path) -> None:
    coverage, risk = risk_coverage_curve(confidence, correct)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(coverage, risk, color="tab:red")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Risk")
    ax.set_title("Risk-Coverage Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_ood_roc(id_confidence: np.ndarray, ood_confidence: np.ndarray, path: str | Path) -> None:
    id_scores = 1.0 - id_confidence
    ood_scores = 1.0 - ood_confidence
    y_true = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    y_score = np.concatenate([id_scores, ood_scores])

    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("OOD ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_confidence_by_correctness(confidence: np.ndarray, correct: np.ndarray, path: str | Path) -> None:
    conf_correct = confidence[correct.astype(bool)]
    conf_error = confidence[~correct.astype(bool)]

    fig, ax = plt.subplots(figsize=(6, 5))
    bins = np.linspace(0.0, 1.0, 25)
    if conf_correct.size > 0:
        ax.hist(conf_correct, bins=bins, alpha=0.6, density=True, label="Correct")
    if conf_error.size > 0:
        ax.hist(conf_error, bins=bins, alpha=0.6, density=True, label="Error")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Density")
    ax.set_title("Confidence by Correctness")
    ax.set_xlim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_entropy_id_vs_ood(id_probs: np.ndarray, ood_probs: np.ndarray, path: str | Path) -> None:
    id_entropy = _predictive_entropy(id_probs)
    ood_entropy = _predictive_entropy(ood_probs)

    fig, ax = plt.subplots(figsize=(6, 5))
    max_entropy = float(max(id_entropy.max(initial=0.0), ood_entropy.max(initial=0.0), 1e-6))
    bins = np.linspace(0.0, max_entropy, 30)
    if id_entropy.size > 0:
        ax.hist(id_entropy, bins=bins, alpha=0.6, density=True, label="ID")
    if ood_entropy.size > 0:
        ax.hist(ood_entropy, bins=bins, alpha=0.6, density=True, label="OOD")
    ax.set_xlabel("Predictive Entropy")
    ax.set_ylabel("Density")
    ax.set_title("Predictive Entropy: ID vs OOD")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_confidence_error_scatter(confidence: np.ndarray, correct: np.ndarray, path: str | Path) -> None:
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.03, 0.03, size=correct.shape[0])
    y = (1 - correct.astype(np.int32)) + jitter

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(confidence, y, s=8, alpha=0.25)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Error (1) / Correct (0)")
    ax.set_title("Confidence vs Prediction Error")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.2, 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
