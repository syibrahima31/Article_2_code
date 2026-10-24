"""Regenerate the conformal experiment figures in publication quality (English).

Produces two figures used in paper 4 (conformal evidential ECG):
  * coverage_size.{pdf,png} : empirical coverage and mean set size vs target
    coverage, swept over a fine grid of target levels (APS and RAPS), with a
    +/- std band across the 5 training seeds. Replaces the old 2-point French plot.
  * setsize_id_ood.{pdf,png} : mean prediction-set size on ID vs OOD inputs
    (RAPS @ 95%), mean +/- std across seeds.

The coverage curve is recomputed from the saved per-seed EDL checkpoints
(outputs/mitdb_conformal/cnn_edl_seed*.pt); the ID/OOD bar uses the same per-seed pipeline so
both figures are a single, consistent source. Vector PDF + 300 dpi PNG.

Usage:
    .venv/bin/python scripts/make_conformal_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml

from src.data_pipeline import DataConfig, build_dataloaders
from src.models.backbone_simplecnn import CNNEvidential
from src.models import conformal as cp

CKPT_DIR = ROOT / "outputs/mitdb_conformal"
OUT_DIRS = [
    ROOT / "papers/04_intelsyst2026_conformal/figures",
    ROOT / "outputs/mitdb_conformal/figures",
]
SEEDS = [42, 43, 44, 45, 46]
# Fine grid of target coverages for a smooth curve (JSON only had 90/95).
TARGETS = np.array([0.80, 0.825, 0.85, 0.875, 0.90, 0.925,
                    0.95, 0.96, 0.97, 0.98, 0.99])
K_REG, LAM = 1, 0.01

# ---- consistent publication style (serif to match the LaTeX body) ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 120,
})
C_APS, C_RAPS, C_OOD = "#DD8452", "#4C72B0", "#C44E52"


@torch.no_grad()
def collect(model, loader):
    P, Y = [], []
    for x, y in loader:
        P.append(model(x)["probs"].cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/mitdb_conformal.yaml"))
    m = cfg["model"]
    dc = DataConfig(m["input_length"], m["num_classes"], 0, 0, 0, 0,
                    cfg["training"]["batch_size"], cfg["data"]["dataset_type"],
                    cfg["data"]["manifest_root"], cfg["data"]["train_manifest"],
                    cfg["data"]["val_manifest"], cfg["data"]["test_manifest"],
                    cfg["data"]["ood_manifest"])
    print("Loading data ...", flush=True)
    _, va, te, ood = build_dataloaders(dc, cfg["seed"])

    # Collect per-seed probabilities once (forward passes are the expensive part).
    print("Collecting EDL probabilities for", len(SEEDS), "seeds ...", flush=True)
    per_seed = []
    for s in SEEDS:
        ck = CKPT_DIR / f"cnn_edl_seed{s}.pt"
        model = CNNEvidential(m["input_length"], m["hidden_dim"],
                              m["num_classes"], m.get("evidence_cap", 20.0))
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        Pc, Yc = collect(model, va)
        Pi, Yi = collect(model, te)
        Po, Yo = collect(model, ood)
        per_seed.append((Pc, Yc, Pi, Yi, Po, Yo))
        print(f"  seed {s}: cal={len(Yc)} id={len(Yi)} ood={len(Yo)}", flush=True)

    # ---- sweep targets: coverage_id and set_size_id, per method, per seed ----
    methods = ["aps", "raps"]
    cov = {mth: np.zeros((len(SEEDS), len(TARGETS))) for mth in methods}
    siz = {mth: np.zeros((len(SEEDS), len(TARGETS))) for mth in methods}
    for si, (Pc, Yc, Pi, Yi, *_ ) in enumerate(per_seed):
        for ti, target in enumerate(TARGETS):
            alpha = 1.0 - target
            for mth in methods:
                q = cp.calibrate(Pc, Yc, alpha, method=mth, k_reg=K_REG,
                                 lam=LAM, seed=SEEDS[si])
                sets = cp.predict_sets(Pi, q, mth, K_REG, LAM, SEEDS[si])
                cov[mth][si, ti] = cp.coverage(sets, Yi) * 100
                siz[mth][si, ti] = cp.avg_set_size(sets)
        print(f"  swept seed {SEEDS[si]}", flush=True)

    # ---- ID vs OOD set size at RAPS@95 (per seed -> mean+/-std) ----
    id_sz, ood_sz = [], []
    for (Pc, Yc, Pi, Yi, Po, Yo) in per_seed:
        q = cp.calibrate(Pc, Yc, 0.05, method="raps", k_reg=K_REG, lam=LAM, seed=42)
        id_sz.append(cp.avg_set_size(cp.predict_sets(Pi, q, "raps", K_REG, LAM, 42)))
        ood_sz.append(cp.avg_set_size(cp.predict_sets(Po, q, "raps", K_REG, LAM, 42)))
    id_sz, ood_sz = np.array(id_sz), np.array(ood_sz)

    tt = TARGETS * 100
    cov_m = {mth: cov[mth].mean(0) for mth in methods}
    cov_s = {mth: cov[mth].std(0, ddof=1) for mth in methods}
    siz_m = {mth: siz[mth].mean(0) for mth in methods}
    siz_s = {mth: siz[mth].std(0, ddof=1) for mth in methods}
    print(f"\nCheck @95%: RAPS coverage={cov_m['raps'][TARGETS==0.95][0]:.1f}%  "
          f"size={siz_m['raps'][TARGETS==0.95][0]:.2f}  "
          f"| ID={id_sz.mean():.2f}+/-{id_sz.std(ddof=1):.2f}  "
          f"OOD={ood_sz.mean():.2f}+/-{ood_sz.std(ddof=1):.2f}", flush=True)

    # =================== Figure 1: coverage_size (2 panels) ===================
    fig, (axc, axs) = plt.subplots(1, 2, figsize=(7.0, 2.9))

    # (a) empirical coverage vs target
    axc.plot([80, 99], [80, 99], "k--", lw=1.0, label="ideal ($y=x$)", zorder=1)
    for mth, col, mk in [("raps", C_RAPS, "o"), ("aps", C_APS, "s")]:
        axc.plot(tt, cov_m[mth], mk + "-", color=col, ms=4, lw=1.4,
                 label=mth.upper(), zorder=3)
        axc.fill_between(tt, cov_m[mth] - cov_s[mth], cov_m[mth] + cov_s[mth],
                         color=col, alpha=0.18, lw=0, zorder=2)
    axc.set_xlabel("Target coverage (%)")
    axc.set_ylabel("Empirical coverage (%)")
    axc.set_title("(a) Coverage guarantee")
    axc.grid(alpha=0.25)
    axc.legend(loc="upper left", frameon=False)
    axc.set_xlim(80, 99)

    # (b) mean set size vs target
    for mth, col, mk in [("raps", C_RAPS, "o"), ("aps", C_APS, "s")]:
        axs.plot(tt, siz_m[mth], mk + "-", color=col, ms=4, lw=1.4, label=mth.upper())
        axs.fill_between(tt, siz_m[mth] - siz_s[mth], siz_m[mth] + siz_s[mth],
                         color=col, alpha=0.18, lw=0)
    axs.set_xlabel("Target coverage (%)")
    axs.set_ylabel("Mean prediction-set size")
    axs.set_title("(b) Set size")
    axs.grid(alpha=0.25)
    axs.legend(loc="upper left", frameon=False)
    axs.set_xlim(80, 99)

    fig.tight_layout()
    save(fig, "coverage_size")

    # =================== Figure 2: setsize_id_ood (bars) ===================
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    means = [id_sz.mean(), ood_sz.mean()]
    stds = [id_sz.std(ddof=1), ood_sz.std(ddof=1)]
    bars = ax.bar(["ID test", "OOD (class Q)"], means, yerr=stds, capsize=6,
                  color=[C_RAPS, C_OOD], edgecolor="black", linewidth=0.6, width=0.55)
    ax.set_ylabel("Mean prediction-set size  (RAPS @ 95%)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(means) + max(stds) + 0.35)
    for i, (mn, sd) in enumerate(zip(means, stds)):
        ax.text(i, mn + sd + 0.06, f"{mn:.2f}", ha="center", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    save(fig, "setsize_id_ood")

    print("\nDone.")


def save(fig, name):
    for d in OUT_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf/.png to {len(OUT_DIRS)} dirs", flush=True)


if __name__ == "__main__":
    main()
