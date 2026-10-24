"""Split conformal prediction for multiclass ECG classification.

Implements APS (Adaptive Prediction Sets) and RAPS (Regularized APS) on top of
any classifier's softmax/Dirichlet probabilities. Given a calibration set, the
procedure produces prediction sets that satisfy a marginal coverage guarantee:

    P( y_test in C(x_test) ) >= 1 - alpha

distribution-free, under exchangeability of calibration and test data.

References:
  Romano, Sesia, Candes, "Classification with Valid and Adaptive Coverage", NeurIPS 2020 (APS).
  Angelopoulos et al., "Uncertainty Sets for Image Classifiers using Conformal Prediction", ICLR 2021 (RAPS).
  Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", 2021.
"""
from __future__ import annotations

import numpy as np


# ──────────────────────────────────────────────────────────────────
#  Non-conformity scores (APS / RAPS)
# ──────────────────────────────────────────────────────────────────

def _aps_scores_for_labels(probs: np.ndarray, labels: np.ndarray,
                           rng: np.random.Generator,
                           k_reg: int = 0, lam: float = 0.0) -> np.ndarray:
    """APS/RAPS non-conformity score of the TRUE label for each calibration point.

    Score = cumulative prob mass of classes ranked above the true class,
    plus a randomised fraction of the true class's own mass (exact coverage),
    plus an optional RAPS regularisation term that penalises large sets.
    """
    n, C = probs.shape
    order = np.argsort(-probs, axis=1)                  # ranks, high prob first
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cumsum = np.cumsum(sorted_p, axis=1)

    scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        # rank of the true label in the sorted order
        rank = int(np.where(order[i] == labels[i])[0][0])
        cum_before = cumsum[i, rank] - sorted_p[i, rank]   # mass strictly above
        u = rng.random()
        score = cum_before + u * sorted_p[i, rank]
        if lam > 0:                                        # RAPS regularisation
            score += lam * max(0, (rank + 1) - k_reg)
        scores[i] = score
    return scores


def calibrate(probs_cal: np.ndarray, labels_cal: np.ndarray, alpha: float,
              method: str = "aps", k_reg: int = 1, lam: float = 0.01,
              seed: int = 0) -> float:
    """Return the conformal threshold q_hat at miscoverage level alpha."""
    rng = np.random.default_rng(seed)
    if method == "raps":
        scores = _aps_scores_for_labels(probs_cal, labels_cal, rng, k_reg, lam)
    else:
        scores = _aps_scores_for_labels(probs_cal, labels_cal, rng, 0, 0.0)
    n = len(scores)
    # finite-sample corrected quantile
    level = np.ceil((n + 1) * (1 - alpha)) / n
    level = min(level, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def predict_sets(probs: np.ndarray, q_hat: float, method: str = "aps",
                 k_reg: int = 1, lam: float = 0.01, seed: int = 0) -> list[np.ndarray]:
    """Build prediction sets for each row given the calibrated threshold q_hat."""
    rng = np.random.default_rng(seed)
    n, C = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cumsum = np.cumsum(sorted_p, axis=1)

    sets: list[np.ndarray] = []
    for i in range(n):
        included = []
        cum_before = 0.0
        for rank in range(C):
            u = rng.random()
            score = cum_before + u * sorted_p[i, rank]
            if lam > 0 and method == "raps":
                score += lam * max(0, (rank + 1) - k_reg)
            cls = int(order[i, rank])
            if score <= q_hat:
                included.append(cls)
            else:
                # always include at least the top-1 class
                if rank == 0:
                    included.append(cls)
                break
            cum_before = cumsum[i, rank]
        sets.append(np.array(sorted(included), dtype=int))
    return sets


# ──────────────────────────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────────────────────────

def coverage(sets: list[np.ndarray], labels: np.ndarray) -> float:
    """Empirical marginal coverage: fraction of points whose true label is in the set."""
    hit = sum(int(labels[i] in sets[i]) for i in range(len(sets)))
    return hit / len(sets)


def avg_set_size(sets: list[np.ndarray]) -> float:
    return float(np.mean([len(s) for s in sets]))


def abstention_rate(sets: list[np.ndarray], num_classes: int,
                    defer_if_geq: int = 2) -> float:
    """Fraction of points the system defers (set size >= defer_if_geq)."""
    return float(np.mean([len(s) >= defer_if_geq for s in sets]))


def full_abstention_rate(sets: list[np.ndarray], num_classes: int) -> float:
    """Fraction with maximally uninformative sets (all classes)."""
    return float(np.mean([len(s) >= num_classes for s in sets]))


def coverage_per_class(sets: list[np.ndarray], labels: np.ndarray,
                       num_classes: int) -> dict[int, float]:
    """Class-conditional empirical coverage (diagnostic for imbalance)."""
    out = {}
    for c in range(num_classes):
        idx = [i for i in range(len(sets)) if labels[i] == c]
        if idx:
            out[c] = sum(int(labels[i] in sets[i]) for i in idx) / len(idx)
        else:
            out[c] = float("nan")
    return out


def selective_accuracy(sets: list[np.ndarray], labels: np.ndarray) -> float:
    """Top-1 accuracy on the singleton (confidently classified) subset only."""
    sing = [i for i in range(len(sets)) if len(sets[i]) == 1]
    if not sing:
        return float("nan")
    correct = sum(int(sets[i][0] == labels[i]) for i in sing)
    return correct / len(sing)
