"""Executable identifiability diagnostic for hybrid Bayesian--evidential models.

The predictive entropy of a hybrid model splits into three channels (see
:mod:`src.uq.decomposition`), two of which -- weight-posterior spread and
evidential vacuity -- are both epistemic in nature. Nothing in the predictive
distribution alone tells them apart, so the decomposition reported by such a
model is only meaningful if the channels are *identifiable*: distinct causes
must produce distinct patterns across them.

This module supplies the two halves of that test.

**Interventional (needs a controlled generator).** Fit the model over a grid of
(epistemic, aleatoric) settings from :mod:`src.uq.synthetic_uq` and regress each
channel on the two knobs. The resulting response matrix ``J`` is the object of
interest: if the aleatoric channel moves only with the aleatoric knob and the
epistemic channels only with the epistemic knob, ``J`` is well conditioned and
the decomposition is identified. A near-singular ``J`` means the channels are
observationally equivalent -- a reported "epistemic uncertainty" that would have
been reported identically had the cause been aleatoric.

**Retrospective (works on any trained model).** No intervention is available on
an already-trained ECG model, so identifiability is instead falsified through
two intrinsic failure modes:

* *posterior collapse* -- the variational posterior has contracted to a point
  mass, the weight channel carries no signal, and every reported "epistemic"
  quantity is in fact evidential vacuity in disguise;
* *channel entanglement* -- the weight and vacuity channels are near-perfectly
  rank-correlated across inputs, so they are one channel reported twice.

Either one is sufficient to invalidate a decomposition claim, which is what
makes the retrospective test usable as a pre-publication check.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from src.models.bayesian_layers import BayesianLinear
from src.uq.decomposition import UncertaintyDecomposition, decompose_categorical_mc, decompose_dirichlet_mc

# A variational posterior whose std has contracted below this fraction of the
# prior std carries no usable weight-level uncertainty.
POSTERIOR_COLLAPSE_TOL = 0.05
# ... and one that has been pulled back up to the prior carries no information
# from the data either: the KL term won, so the layer reports prior noise.
POSTERIOR_PRIOR_TOL = 0.80
# An informative posterior assigns different variances to different weights.
# Below this coefficient of variation the layer has one effective d.o.f.
POSTERIOR_STRUCTURE_TOL = 0.05
# Two channels this rank-correlated across inputs are not separately readable.
ENTANGLEMENT_TOL = 0.90
# An epistemic channel contributing less than this share of predictive entropy
# is numerically inert.
INERT_CHANNEL_TOL = 1e-3


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_mc_outputs(
    model: torch.nn.Module,
    loader: DataLoader,
    mc_passes: int,
    device: str = "cpu",
    evidential: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``mc_passes`` stochastic forward passes over ``loader``.

    Returns ``(alphas_or_probs, y_true)`` with the first array shaped
    ``(M, B, K)``. Dropout/Bayesian layers must stay stochastic, so the model is
    left in train mode; this is inference only, under ``no_grad``.
    """
    model.train()  # keep the weight noise on; no gradients are taken
    key = "alpha" if evidential else "probs"

    per_pass: list[list[np.ndarray]] = [[] for _ in range(mc_passes)]
    ys: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        ys.append(y.numpy())
        for m in range(mc_passes):
            out = model(x)
            if key not in out:
                raise KeyError(
                    f"model output has no '{key}'; got {sorted(out)}. "
                    "Use evidential=False for a non-Dirichlet model."
                )
            per_pass[m].append(out[key].cpu().numpy())

    stacked = np.stack([np.concatenate(chunks) for chunks in per_pass])  # (M, B, K)
    return stacked, np.concatenate(ys)


def posterior_contraction(model: torch.nn.Module) -> dict[str, float]:
    """Summarise what each Bayesian layer's variational posterior has become.

    Two numbers are reported, because a weight channel can fail in two
    opposite ways:

    * ``posterior_sigma_ratio`` -- posterior std over prior std. Near 0 the
      layer has contracted to a point mass and is deterministic; near 1 the KL
      term has dominated and the posterior has been pulled back onto the prior,
      so it carries no information *from the data*. Only intermediate values
      describe a posterior that has actually learnt something.
    * ``posterior_sigma_cv`` -- coefficient of variation of ``sigma`` across the
      weights of a layer. An informative posterior is uncertain about different
      weights to different degrees; a value near 0 means every weight received
      the same variance, i.e. the layer has one effective degree of freedom and
      its "uncertainty" is a global scalar rather than a learnt structure.
    """
    ratios: list[float] = []
    cvs: list[float] = []
    for module in model.modules():
        if isinstance(module, BayesianLinear):
            for rho in (module.weight_rho, module.bias_rho):
                sigma = torch.log1p(torch.exp(rho.detach()))
                mean = float(sigma.mean())
                ratios.append(mean / module.prior_sigma)
                cvs.append(float(sigma.std()) / mean if mean > 0 else 0.0)

    if not ratios:
        return {"posterior_sigma_ratio": float("nan"), "posterior_sigma_cv": float("nan"), "n_bayesian_layers": 0}
    return {
        "posterior_sigma_ratio": float(np.mean(ratios)),
        "posterior_sigma_ratio_min": float(np.min(ratios)),
        "posterior_sigma_cv": float(np.mean(cvs)),
        "n_bayesian_layers": len(ratios) // 2,
    }


# --------------------------------------------------------------------------- #
# retrospective diagnostic
# --------------------------------------------------------------------------- #
@dataclass
class IdentifiabilityReport:
    channel_means: dict[str, float]
    epistemic_share: float          # weight channel / (weight + vacuity)
    rho_ep_dist: float              # Spearman across inputs
    mc_spread: float                # mean L1 dispersion of p^(m) around pbar
    posterior: dict[str, float]
    flags: list[str] = field(default_factory=list)
    verdict: str = "unknown"

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {f"u_{k}": v for k, v in self.channel_means.items()}
        row.update(
            epistemic_share=self.epistemic_share,
            rho_ep_dist=self.rho_ep_dist,
            mc_spread=self.mc_spread,
            verdict=self.verdict,
            flags="|".join(self.flags),
            **self.posterior,
        )
        return row


def diagnose(
    decomposition: UncertaintyDecomposition,
    mc_outputs: np.ndarray,
    posterior: dict[str, float] | None = None,
) -> IdentifiabilityReport:
    """Retrospective identifiability check on one trained model."""
    ep = decomposition.epistemic
    dist = decomposition.distributional
    posterior = posterior or {}

    denom = float(np.mean(ep) + np.mean(dist))
    epistemic_share = float(np.mean(ep) / denom) if denom > 0 else float("nan")

    # Spearman is undefined on a constant channel, which is itself the
    # collapse signature; report 0 correlation and let the flags carry it.
    if np.std(ep) < 1e-12 or np.std(dist) < 1e-12:
        rho = 0.0
    else:
        rho = float(spearmanr(ep, dist).statistic)

    probs = mc_outputs / np.clip(mc_outputs.sum(axis=-1, keepdims=True), 1e-12, None)
    mc_spread = float(np.abs(probs - probs.mean(axis=0, keepdims=True)).sum(axis=-1).mean())

    flags: list[str] = []
    sigma_ratio = posterior.get("posterior_sigma_ratio", float("nan"))
    sigma_cv = posterior.get("posterior_sigma_cv", float("nan"))
    if np.isfinite(sigma_ratio) and sigma_ratio < POSTERIOR_COLLAPSE_TOL:
        flags.append(f"posterior_collapse(sigma_ratio={sigma_ratio:.4f})")
    if np.isfinite(sigma_ratio) and sigma_ratio > POSTERIOR_PRIOR_TOL:
        flags.append(f"posterior_at_prior(sigma_ratio={sigma_ratio:.4f})")
    if np.isfinite(sigma_cv) and sigma_cv < POSTERIOR_STRUCTURE_TOL:
        flags.append(f"unstructured_posterior(sigma_cv={sigma_cv:.4f})")
    if float(np.mean(ep)) < INERT_CHANNEL_TOL:
        flags.append(f"inert_weight_channel(mean={np.mean(ep):.2e})")
    if abs(rho) > ENTANGLEMENT_TOL:
        flags.append(f"channel_entanglement(rho={rho:.3f})")

    degenerate = ("posterior_collapse", "posterior_at_prior", "unstructured_posterior", "inert_weight_channel")
    if not flags:
        verdict = "identifiable"
    elif any(f.startswith(degenerate) for f in flags):
        verdict = "not_identifiable:weight_channel_degenerate"
    else:
        verdict = "not_identifiable:channels_entangled"

    return IdentifiabilityReport(
        channel_means=decomposition.means(),
        epistemic_share=epistemic_share,
        rho_ep_dist=rho,
        mc_spread=mc_spread,
        posterior=posterior,
        flags=flags,
        verdict=verdict,
    )


def diagnose_model(
    model: torch.nn.Module,
    loader: DataLoader,
    mc_passes: int = 30,
    device: str = "cpu",
    evidential: bool = True,
) -> tuple[IdentifiabilityReport, UncertaintyDecomposition]:
    """Convenience wrapper: MC passes, decomposition, and diagnosis in one call."""
    outputs, _ = collect_mc_outputs(model, loader, mc_passes, device, evidential=evidential)
    decomposition = decompose_dirichlet_mc(outputs) if evidential else decompose_categorical_mc(outputs)
    return diagnose(decomposition, outputs, posterior_contraction(model)), decomposition


# --------------------------------------------------------------------------- #
# interventional diagnostic
# --------------------------------------------------------------------------- #
@dataclass
class ResponseAnalysis:
    channels: list[str]
    knobs: list[str]
    jacobian: np.ndarray        # (n_channels, n_knobs) raw slopes
    normalised: np.ndarray      # rows rescaled to unit norm
    r_squared: dict[str, float]
    condition_number: float     # of the reduced 2x2 (epistemic_total, aleatoric)
    selectivity: dict[str, float]
    verdict: str

    def as_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "condition_number": self.condition_number,
            "verdict": self.verdict,
        }
        for i, channel in enumerate(self.channels):
            for j, knob in enumerate(self.knobs):
                row[f"d_{channel}_d_{knob}"] = float(self.jacobian[i, j])
            row[f"r2_{channel}"] = self.r_squared[channel]
        row.update({f"selectivity_{k}": v for k, v in self.selectivity.items()})
        return row


def response_matrix(
    records: list[dict[str, float]],
    channels: tuple[str, ...] = ("epistemic", "distributional", "aleatoric"),
    knobs: tuple[str, ...] = ("epistemic_level", "aleatoric_level"),
    condition_tol: float = 5.0,
) -> ResponseAnalysis:
    """Regress each uncertainty channel on the intervention knobs.

    ``records`` holds one entry per sweep point, with the knob settings and the
    mean of each channel. Each channel is fitted by ordinary least squares on
    ``[1, knobs...]``; the slopes form the response matrix ``J``.

    ``channels`` is interpreted by position: every entry but the last is an
    epistemic channel (they are pooled, since they answer the same question),
    and the last is the aleatoric one. Passing the ground-truth aleatoric
    entropy as the last channel therefore yields the reference analysis the
    model is judged against.

    Rows of ``J`` are then rescaled to unit norm, so what is measured is the
    *direction* in knob space each channel responds to, not its magnitude. The
    condition number of the reduced 2x2 matrix (total epistemic vs aleatoric)
    is 1 when the two respond to orthogonal causes -- the identifiable case --
    and diverges as the two response directions align.
    """
    if len(records) < len(knobs) + 1:
        raise ValueError(f"need at least {len(knobs) + 1} sweep points, got {len(records)}")

    design = np.column_stack([np.ones(len(records))] + [[r[k] for r in records] for k in knobs])

    jacobian = np.zeros((len(channels), len(knobs)))
    r_squared: dict[str, float] = {}
    for i, channel in enumerate(channels):
        y = np.array([r[channel] for r in records], dtype=np.float64)
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        jacobian[i] = coefficients[1:]

        residual = y - design @ coefficients
        variance = float(((y - y.mean()) ** 2).sum())
        r_squared[channel] = float(1.0 - (residual**2).sum() / variance) if variance > 0 else float("nan")

    norms = np.linalg.norm(jacobian, axis=1, keepdims=True)
    normalised = jacobian / np.where(norms > 0, norms, 1.0)

    # The epistemic channels answer the same question, so they are pooled
    # before asking whether epistemic and aleatoric are separable at all.
    epistemic_total = jacobian[:-1].sum(axis=0)
    aleatoric_row = jacobian[-1]
    reduced = np.vstack([epistemic_total, aleatoric_row])
    reduced_norms = np.linalg.norm(reduced, axis=1, keepdims=True)
    if np.any(reduced_norms == 0):
        condition_number = float("inf")
    else:
        condition_number = float(np.linalg.cond(reduced / reduced_norms))

    def selectivity(row: np.ndarray, wanted: int) -> float:
        total = float(np.abs(row).sum())
        return float(abs(row[wanted]) / total) if total > 0 else float("nan")

    knob_index = {k: i for i, k in enumerate(knobs)}
    selectivity_scores = {
        "epistemic_total": selectivity(epistemic_total, knob_index["epistemic_level"]),
        "aleatoric": selectivity(aleatoric_row, knob_index["aleatoric_level"]),
    }

    if not np.isfinite(condition_number) or condition_number > condition_tol:
        verdict = f"not_identifiable:collinear_response(kappa={condition_number:.1f})"
    elif min(selectivity_scores.values()) < 0.6:
        verdict = "not_identifiable:cross_talk"
    else:
        verdict = "identifiable"

    return ResponseAnalysis(
        channels=list(channels),
        knobs=list(knobs),
        jacobian=jacobian,
        normalised=normalised,
        r_squared=r_squared,
        condition_number=condition_number,
        selectivity=selectivity_scores,
        verdict=verdict,
    )
