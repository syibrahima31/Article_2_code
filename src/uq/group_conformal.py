"""Group-conditional split conformal prediction (Article 7).

Vectorised APS/RAPS machinery plus the group-conditional (Mondrian) variant and
the patient-level resampling utilities used to audit exchangeability.

The scores are the ones of :mod:`src.models.conformal` (Romano et al. 2020 for
APS, Angelopoulos et al. 2021 for RAPS); they are re-implemented here in a
vectorised form because the group protocol evaluates thousands of
calibration/test splits, which the per-sample Python loop cannot sustain.
:func:`check_agreement` verifies the two implementations produce the same
conformal threshold (set sizes agree up to the randomisation draw, which the two
implementations consume in a different order).

Terminology follows Vovk (2012) for Mondrian conformal prediction: a taxonomy
maps every example to a category (here, a patient group), and a separate
threshold is calibrated inside each category, which yields

    P( Y in C(X) | G = g ) >= 1 - alpha   for every category g,

instead of the marginal guarantee of ordinary split conformal prediction.
"""
from __future__ import annotations

import numpy as np


# ──────────────────────────────────────────────────────────────────
#  Vectorised APS / RAPS
# ──────────────────────────────────────────────────────────────────

def _ranked(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    return order, sorted_p, np.cumsum(sorted_p, axis=1)


def rank_of_label(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """0-based rank of the true label in the descending probability order."""
    order = np.argsort(-probs, axis=1)
    return np.argmax(order == labels[:, None], axis=1)


def scores(probs: np.ndarray, labels: np.ndarray, rng: np.random.Generator,
           k_reg: int = 0, lam: float = 0.0) -> np.ndarray:
    """APS/RAPS non-conformity score of the true label (randomised)."""
    order, sorted_p, cumsum = _ranked(probs)
    rank = np.argmax(order == labels[:, None], axis=1)
    idx = np.arange(len(probs))
    p_true = sorted_p[idx, rank]
    cum_before = cumsum[idx, rank] - p_true
    s = cum_before + rng.random(len(probs)) * p_true
    if lam > 0:
        s = s + lam * np.maximum(0, (rank + 1) - k_reg)
    return s


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1-alpha) quantile; +inf if calibration too small."""
    n = len(cal_scores)
    if n == 0:
        return float("inf")
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1.0:                       # n < 1/alpha - 1: no finite threshold
        return float("inf")
    return float(np.quantile(cal_scores, level, method="higher"))


def min_calibration_size(alpha: float) -> int:
    """Smallest calibration size for which a finite conformal threshold exists."""
    return int(np.ceil(1.0 / alpha) - 1)


def set_sizes(probs: np.ndarray, q: float | np.ndarray, rng: np.random.Generator,
              k_reg: int = 0, lam: float = 0.0) -> np.ndarray:
    """Size of the prediction set of each row, for a scalar or per-row threshold.

    Classes are added in decreasing probability order until the running score
    exceeds ``q``; the top-1 class is always kept, so sizes are >= 1.
    """
    n, C = probs.shape
    _, sorted_p, cumsum = _ranked(probs)
    ranks = np.arange(C)[None, :]
    s = cumsum - sorted_p + rng.random((n, C)) * sorted_p
    if lam > 0:
        s = s + lam * np.maximum(0, (ranks + 1) - k_reg)
    qq = np.asarray(q, dtype=np.float64).reshape(-1, 1)
    keep = s <= qq                        # (n, C) boolean, evaluated rank by rank
    # first rank that fails; sizes = that index, clipped to [1, C]
    fails = ~keep
    first_fail = np.where(fails.any(axis=1), fails.argmax(axis=1), C)
    return np.clip(first_fail, 1, C)


def covered(probs: np.ndarray, labels: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Boolean hit vector: the true label is inside the nested set of given size."""
    return rank_of_label(probs, labels) < sizes


# ──────────────────────────────────────────────────────────────────
#  Group-conditional (Mondrian) calibration
# ──────────────────────────────────────────────────────────────────

def mondrian_thresholds(cal_scores: np.ndarray, cal_groups: np.ndarray,
                        alpha: float, groups: list) -> dict:
    """Per-group conformal thresholds. Missing/too-small groups map to +inf."""
    return {g: conformal_quantile(cal_scores[cal_groups == g], alpha) for g in groups}


def apply_thresholds(test_groups: np.ndarray, thr: dict, fallback: float) -> np.ndarray:
    """Per-row threshold, falling back to the marginal one where q_g is infinite."""
    q = np.array([thr.get(g, float("inf")) for g in test_groups], dtype=np.float64)
    return np.where(np.isfinite(q), q, fallback)


# ──────────────────────────────────────────────────────────────────
#  Patient-level resampling
# ──────────────────────────────────────────────────────────────────

def split_by_patient(records: np.ndarray, rng: np.random.Generator,
                     frac_cal: float = 0.5,
                     stratify: np.ndarray | None = None,
                     min_per_group: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Patient-disjoint calibration/test masks over segments.

    With ``stratify`` (one patient-level group label per segment), the draw is
    repeated until every group has at least ``min_per_group`` patients on the
    calibration side *and* one on the test side — the situation a
    group-conditional protocol requires and that a naive random split does not
    guarantee. When no such draw is found the last one is returned, so the
    caller observes the empty stratum rather than a silently repaired split.
    """
    patients = np.unique(records)
    n_cal = max(1, int(round(frac_cal * len(patients))))
    for _ in range(200):
        perm = rng.permutation(patients)
        cal_pat = set(perm[:n_cal].tolist())
        cal = np.array([r in cal_pat for r in records])
        if stratify is None:
            return cal, ~cal
        ok = True
        for g in np.unique(stratify):
            in_g = stratify == g
            if (len(np.unique(records[cal & in_g])) < min_per_group
                    or len(np.unique(records[~cal & in_g])) < 1):
                ok = False
                break
        if ok:
            return cal, ~cal
    return cal, ~cal                      # give up: caller sees the empty group


def split_by_segment(n: int, rng: np.random.Generator,
                     frac_cal: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Ordinary i.i.d. segment-level split (patients shared between the halves)."""
    cal = np.zeros(n, dtype=bool)
    cal[rng.choice(n, size=int(round(frac_cal * n)), replace=False)] = True
    return cal, ~cal


def design_effect(hits: np.ndarray, records: np.ndarray) -> float:
    """Ratio of the clustered variance of the coverage estimate to the binomial one.

    Segments of one patient are not exchangeable with segments of another; this
    is the factor by which the number of segments overstates the effective
    calibration size (Kish's design effect).
    """
    p = hits.mean()
    var_bin = p * (1 - p) / len(hits)
    if var_bin <= 0:
        return float("nan")
    pats = np.unique(records)
    sizes = np.array([np.sum(records == r) for r in pats], dtype=float)
    means = np.array([hits[records == r].mean() for r in pats], dtype=float)
    w = sizes / sizes.sum()
    # variance of a weighted mean of per-patient rates (patients as clusters)
    var_clu = np.sum(w ** 2 * means * (1 - means) / np.maximum(sizes, 1))
    var_clu += np.sum(w ** 2) * np.var(means, ddof=1) if len(pats) > 1 else 0.0
    return float(var_clu / var_bin)


def check_agreement(probs: np.ndarray, labels: np.ndarray, alpha: float = 0.05,
                    k_reg: int = 1, lam: float = 0.01, seed: int = 0,
                    n: int = 500) -> dict:
    """Cross-check the vectorised scores against :mod:`src.models.conformal`."""
    from src.models import conformal as cp

    p, y = probs[:n], labels[:n]
    ref = cp.calibrate(p, y, alpha, method="raps", k_reg=k_reg, lam=lam, seed=seed)
    mine = conformal_quantile(scores(p, y, np.random.default_rng(seed), k_reg, lam), alpha)
    ref_sets = cp.predict_sets(p, ref, "raps", k_reg, lam, seed)
    ref_size = float(np.mean([len(s) for s in ref_sets]))
    ref_cov = float(np.mean([y[i] in ref_sets[i] for i in range(len(y))]))
    sz = set_sizes(p, ref, np.random.default_rng(seed), k_reg, lam)
    return {"q_ref": ref, "q_vec": mine,
            "size_ref": ref_size, "size_vec": float(sz.mean()),
            "cov_ref": ref_cov, "cov_vec": float(covered(p, y, sz).mean())}


def score_matrix(probs: np.ndarray, rng: np.random.Generator,
                 k_reg: int = 0, lam: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-compute everything a split needs: (S, rank_true placeholder, cumsum-free).

    Returns the randomised rank-score matrix ``S`` of shape (n, C) — entry (i, r)
    is the score at which the r-th most probable class enters the set of example
    i — together with the descending class order. Using one draw of the
    randomisation for both calibration and test keeps the protocol coherent
    across the thousands of splits evaluated here.
    """
    order, sorted_p, cumsum = _ranked(probs)
    n, C = probs.shape
    ranks = np.arange(C)[None, :]
    S = cumsum - sorted_p + rng.random((n, C)) * sorted_p
    if lam > 0:
        S = S + lam * np.maximum(0, (ranks + 1) - k_reg)
    return S, order, sorted_p


def sizes_from_scores(S: np.ndarray, q: np.ndarray | float) -> np.ndarray:
    """Set sizes from a pre-computed score matrix and a scalar/per-row threshold."""
    qq = np.asarray(q, dtype=np.float64).reshape(-1, 1)
    fails = S > qq
    C = S.shape[1]
    first_fail = np.where(fails.any(axis=1), fails.argmax(axis=1), C)
    return np.clip(first_fail, 1, C)


# ──────────────────────────────────────────────────────────────────
#  Label-conditional (Mondrian by class) and cross-conditional sets
# ──────────────────────────────────────────────────────────────────

def class_scores(probs: np.ndarray, rng: np.random.Generator,
                 k_reg: int = 0, lam: float = 0.0) -> np.ndarray:
    """Score matrix in *class* space: entry (i, c) is the APS/RAPS score example i
    would have if its label were c. Column ``y[i]`` is the conformity score used
    for calibration; thresholding column by column gives label-conditional sets.
    """
    order, sorted_p, cumsum = _ranked(probs)
    n, C = probs.shape
    ranks = np.arange(C)[None, :]
    S_rank = cumsum - sorted_p + rng.random((n, C)) * sorted_p
    if lam > 0:
        S_rank = S_rank + lam * np.maximum(0, (ranks + 1) - k_reg)
    S_cls = np.empty_like(S_rank)
    np.put_along_axis(S_cls, order, S_rank, axis=1)      # rank space -> class space
    return S_cls


def sets_from_class_scores(S_cls: np.ndarray, q: np.ndarray,
                           keep_top1: bool = True) -> np.ndarray:
    """Boolean membership matrix {c : s_c(x) <= q_c}, optionally never empty.

    ``q`` is broadcast over rows: shape (C,) for label-conditional calibration,
    or (n, C) when the threshold also depends on the patient group.
    """
    member = S_cls <= np.asarray(q, dtype=np.float64)
    if keep_top1:
        top1 = np.argmin(S_cls, axis=1)                   # lowest score = top class
        empty = ~member.any(axis=1)
        member[np.arange(len(member))[empty], top1[empty]] = True
    return member


def class_thresholds(S_cls_cal: np.ndarray, y_cal: np.ndarray, alpha: float,
                     num_classes: int) -> np.ndarray:
    """One conformal threshold per class (Mondrian taxonomy = the true label)."""
    q = np.full(num_classes, np.inf)
    for c in range(num_classes):
        m = y_cal == c
        if m.any():
            q[c] = conformal_quantile(S_cls_cal[m, c], alpha)
    return q


def cross_thresholds(S_cls_cal: np.ndarray, y_cal: np.ndarray, g_cal: np.ndarray,
                     alpha: float, num_classes: int, groups: list) -> dict:
    """Thresholds for every (group, class) cell of the Mondrian taxonomy."""
    return {g: class_thresholds(S_cls_cal[g_cal == g], y_cal[g_cal == g],
                                alpha, num_classes) for g in groups}
