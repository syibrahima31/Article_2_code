"""Three-way uncertainty decomposition for hybrid Bayesian--evidential models.

A hybrid model draws ``M`` weight samples from the variational posterior; each
draw yields a Dirichlet ``Dir(alpha^{(m)})`` over the class simplex. This gives
*two* distinct routes to "the model does not know", not one:

* **weight-posterior spread** -- the Dirichlet means ``p^{(m)}`` disagree across
  draws (the Bayesian channel);
* **evidential vacuity** -- each individual Dirichlet is flat because the
  evidence ``S`` is small (the evidential channel).

Writing ``p^{(m)} = alpha^{(m)}/S^{(m)}`` and ``pbar = E_m[p^{(m)}]``, the
predictive entropy splits exactly into three non-negative terms:

.. math::

    \\underbrace{H[\\bar p]}_{\\text{total}}
    = \\underbrace{H[\\bar p] - E_m H[p^{(m)}]}_{U_{\\mathrm{ep}}\\ \\text{(weights)}}
    + \\underbrace{E_m H[p^{(m)}] - E_m E_{\\pi} H[\\pi]}_{U_{\\mathrm{dist}}\\ \\text{(vacuity)}}
    + \\underbrace{E_m E_{\\pi} H[\\pi]}_{U_{\\mathrm{al}}}

where the inner expectation is over ``pi ~ Dir(alpha^{(m)})`` and

.. math:: E_{\\pi\\sim\\mathrm{Dir}(\\alpha)} H[\\pi]
          = \\psi(S+1) - \\sum_k \\frac{\\alpha_k}{S}\\psi(\\alpha_k+1).

``U_ep`` and ``U_dist`` are the two channels whose separate identifiability is
the object of study: they are summed into the same predictive entropy, so
nothing in ``pbar`` alone distinguishes them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import digamma

EPS = 1e-12


def _entropy(p: np.ndarray, axis: int = -1) -> np.ndarray:
    return -np.sum(p * np.log(np.clip(p, EPS, None)), axis=axis)


def expected_dirichlet_entropy(alpha: np.ndarray) -> np.ndarray:
    """``E_{pi ~ Dir(alpha)} H[pi]`` in closed form. ``alpha``: (..., K)."""
    alpha = np.clip(alpha, EPS, None)
    s = alpha.sum(axis=-1, keepdims=True)
    return (digamma(s + 1.0) - np.sum((alpha / s) * digamma(alpha + 1.0), axis=-1, keepdims=True)).squeeze(-1)


@dataclass
class UncertaintyDecomposition:
    """Per-input decomposition; every field has shape ``(B,)`` in nats."""

    total: np.ndarray          # H[pbar]
    epistemic: np.ndarray      # weight-posterior channel (mutual information)
    distributional: np.ndarray # evidential-vacuity channel
    aleatoric: np.ndarray      # irreducible, expected Dirichlet entropy
    vacuity: np.ndarray        # K / S, the classical EDL scalar (not in the sum)
    mean_probs: np.ndarray     # pbar, shape (B, K)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "total": self.total,
            "epistemic": self.epistemic,
            "distributional": self.distributional,
            "aleatoric": self.aleatoric,
            "vacuity": self.vacuity,
        }

    def means(self) -> dict[str, float]:
        return {k: float(np.mean(v)) for k, v in self.as_dict().items()}


def decompose_dirichlet_mc(alphas: np.ndarray) -> UncertaintyDecomposition:
    """Decompose MC Dirichlet parameters ``alphas`` of shape ``(M, B, K)``.

    ``M=1`` is legal and describes a pure evidential model: the epistemic
    (weight) channel is then exactly zero, which is the degenerate case the
    identifiability diagnostic is meant to detect in trained hybrids.
    """
    if alphas.ndim != 3:
        raise ValueError(f"alphas must have shape (M, B, K), got {alphas.shape}")

    alphas = np.clip(np.asarray(alphas, dtype=np.float64), EPS, None)
    num_classes = alphas.shape[-1]

    s = alphas.sum(axis=-1, keepdims=True)          # (M, B, 1)
    probs = alphas / s                              # (M, B, K)
    mean_probs = probs.mean(axis=0)                 # (B, K)

    total = _entropy(mean_probs)                    # H[pbar]
    mean_entropy = _entropy(probs).mean(axis=0)     # E_m H[p^(m)]
    inner = expected_dirichlet_entropy(alphas).mean(axis=0)  # E_m E_pi H[pi]

    # Clipped at 0: both gaps are non-negative by Jensen, but MC noise on a
    # small M can push them a hair below.
    epistemic = np.maximum(total - mean_entropy, 0.0)
    distributional = np.maximum(mean_entropy - inner, 0.0)

    return UncertaintyDecomposition(
        total=total,
        epistemic=epistemic,
        distributional=distributional,
        aleatoric=inner,
        vacuity=(num_classes / s.mean(axis=0)).squeeze(-1),
        mean_probs=mean_probs,
    )


def decompose_categorical_mc(probs: np.ndarray) -> UncertaintyDecomposition:
    """Decomposition for a non-evidential MC model (``probs``: ``(M, B, K)``).

    Only the classical two-way split is defined here, so the distributional
    channel is identically zero: there is no second-order distribution to be
    vacuous about. Provided so BNN / MC-dropout baselines can be compared with
    hybrids on the same axes.
    """
    probs = np.clip(np.asarray(probs, dtype=np.float64), EPS, None)
    probs = probs / probs.sum(axis=-1, keepdims=True)

    mean_probs = probs.mean(axis=0)
    total = _entropy(mean_probs)
    mean_entropy = _entropy(probs).mean(axis=0)

    return UncertaintyDecomposition(
        total=total,
        epistemic=np.maximum(total - mean_entropy, 0.0),
        distributional=np.zeros_like(total),
        aleatoric=mean_entropy,
        vacuity=np.full_like(total, np.nan),
        mean_probs=mean_probs,
    )
