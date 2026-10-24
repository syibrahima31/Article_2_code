"""Paper 2 (CNRIA 2026) — figures de la revision.

Produit les quatre figures reclamees par les rapporteurs, a partir du cache
Dirichlet (scripts/paper2_reviewer_dump.py) :

  fig_reliability      R2/R3 — diagramme de fiabilite, avant / apres recalibration
  fig_risk_coverage    R2    — precision en fonction de la couverture (+ AURC)
  fig_ood_distributions R2/R3 — distributions completes de U (ID vs OOD) + ROC,
                               en remplacement du graphe a barres d'erreur
  fig_lead_confound    R2    — Delta U et AUROC par sous-ensemble de derivation

Usage:
    python scripts/make_paper2_reviewer_figures.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.paper2_reviewer_analysis import (  # noqa: E402
    CACHE, V5_RECORDS, calibration, ood_metrics, regroup_by_subject,
    risk_coverage, uncertainties,
)

OUT = ROOT / "outputs/paper2_reviewer"        # CSV/JSON de l'analyse (T* y est lu)
FIG = ROOT / "papers/03_cnria2026_inceptiontime_edl/figures"
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"[ok] {name}")


def main(patient_level: bool = True) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    test = np.load(CACHE / "alphas_test.npz")
    ood = np.load(CACHE / "alphas_ood.npz")
    val = np.load(CACHE / "alphas_val.npz")
    a_test, y_test, r_test = test["alphas"], test["labels"], test["records"].astype(str)
    a_val, y_val, r_val = val["alphas"], val["labels"], val["records"].astype(str)
    a_ood, r_ood = ood["alphas"], ood["records"].astype(str)

    # meme regroupement au niveau sujet que l'analyse, sans quoi les figures
    # decriraient un autre jeu de test que les tableaux
    if patient_level:
        _, (a_test, y_test, r_test), moved = regroup_by_subject(
            a_val, y_val, r_val, a_test, y_test, r_test)
        if moved:
            print(f"[split] {moved['records']} deplaces vers le test "
                  f"({moved['n_segments']} segments)")

    u_ens = uncertainties(a_test)
    u_ood = uncertainties(a_ood)
    u_one = uncertainties(a_test[0:1])
    u_one_ood = uncertainties(a_ood[0:1])

    # ── 1. diagramme de fiabilite ────────────────────────────────
    def rescale(a, T):
        return 1.0 + (np.clip(a, 1.0, None) - 1.0) / T

    # T* ajuste sur la validation : lu dans le rapport pour rester synchronise
    # avec les tableaux (il depend du split, donc du regroupement par sujet)
    T = json.loads((OUT / "reviewer_report.json").read_text())[
        "evidence_rescaling"]["T_star_on_val"]
    print(f"[calib] T* = {T:.6f} (lu dans {OUT.name}/reviewer_report.json)")
    a_cal = rescale(a_test.astype(np.float64), T)
    p_cal = (a_cal / a_cal.sum(-1, keepdims=True)).mean(0)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for ax, probs, title in [(axes[0], u_ens["probs"], "Raw (evidence cap)"),
                             (axes[1], p_cal, "After post-hoc rescaling")]:
        c = calibration(probs, y_test)
        b = c["bins"].dropna(subset=["confidence"])
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
        ax.bar(b["confidence"], b["accuracy"], width=0.055, alpha=0.75,
               edgecolor="k", lw=0.4, color="tab:blue", label="Observed accuracy")
        ax.plot(b["confidence"], b["accuracy"], "o-", color="tab:red", ms=3, lw=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence"); ax.set_title(f"{title}\nECE = {c['ece']:.3f}")
    axes[0].set_ylabel("Accuracy")
    axes[0].axvline(0.84, color="tab:orange", ls=":", lw=1.2)
    axes[0].text(0.82, 0.06, "ceiling 0.84 ", color="tab:orange", fontsize=6.5,
                 ha="right")
    axes[0].legend(loc="upper left", fontsize=6)
    save(fig, "reliability_diagram")

    # ── 2. courbe risque-couverture ──────────────────────────────
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for unc, probs, lab, col in [
        (u_one["vacuity"], u_one["probs"], "Single model (seed 42)", "tab:gray"),
        (u_ens["vacuity"], u_ens["probs"], r"Ensemble $\times$5", "tab:blue"),
    ]:
        rc = risk_coverage(unc, (probs.argmax(-1) == y_test).astype(float))
        a = float(np.trapezoid(rc["risk"], rc["coverage"]))
        ax.plot(rc["coverage"], rc["accuracy"] * 100, color=col, lw=1.4,
                label=f"{lab} (AURC = {a:.3f})")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Accuracy on retained cases (%)")
    ax.set_xlim(0.3, 1.0); ax.set_ylim(96.0, 100.0)
    ax.legend(fontsize=6, loc="lower left")
    save(fig, "risk_coverage")

    # ── 3. distributions de U, ROC et risque-couverture ──────────
    #  Une seule figure a trois panneaux : la limite de 6 pages de CNRIA
    #  ne laisse pas la place a trois flottants distincts.
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.15))
    bins = np.linspace(0.15, 0.7, 60)
    axes[0].hist(u_ens["vacuity"], bins=bins, density=True, alpha=0.6,
                 label=f"ID ({len(y_test):,})".replace(",", " "), color="tab:blue")
    axes[0].hist(u_ood["vacuity"], bins=bins, density=True, alpha=0.6,
                 label=f"OOD ({len(r_ood):,})".replace(",", " "), color="tab:red")
    axes[0].set_xlabel("$U = C/S$"); axes[0].set_ylabel("Density")
    axes[0].set_xlim(0.15, 0.7); axes[0].legend(fontsize=5.5)
    axes[0].set_title("Uncertainty, ensemble", fontsize=7.5)

    for u_i, u_o, lab in [(u_one["vacuity"], u_one_ood["vacuity"], "Single"),
                          (u_ens["vacuity"], u_ood["vacuity"], "Ensemble")]:
        yy = np.r_[np.zeros(len(u_i)), np.ones(len(u_o))]
        fpr, tpr, _ = roc_curve(yy, np.r_[u_i, u_o])
        m = ood_metrics(u_i, u_o)
        axes[1].plot(fpr, tpr, lw=1.3, label=f"{lab} ({m['auroc']:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.7)
    axes[1].set_xlabel("False positive rate"); axes[1].set_ylabel("True positive rate")
    axes[1].legend(fontsize=5.5, loc="lower right", title="AUROC", title_fontsize=5.5)
    axes[1].set_title("OOD detection", fontsize=7.5)

    for unc, probs, lab, col in [
        (u_one["vacuity"], u_one["probs"], "Single", "tab:gray"),
        (u_ens["vacuity"], u_ens["probs"], "Ensemble", "tab:blue"),
    ]:
        rc = risk_coverage(unc, (probs.argmax(-1) == y_test).astype(float))
        a = float(np.trapezoid(rc["risk"], rc["coverage"]))
        axes[2].plot(rc["coverage"], rc["accuracy"] * 100, color=col, lw=1.3,
                     label=f"{lab} ({a:.3f})")
    axes[2].set_xlabel("Coverage"); axes[2].set_ylabel("Accuracy retained (%)")
    axes[2].set_xlim(0.3, 1.0); axes[2].set_ylim(96.0, 100.0)
    axes[2].legend(fontsize=5.5, loc="lower left", title="AURC", title_fontsize=5.5)
    axes[2].set_title("Selective prediction", fontsize=7.5)
    fig.tight_layout(pad=0.4)
    save(fig, "uncertainty_panel")

    # ── 4. confusion de derivation ───────────────────────────────
    id_v5 = np.isin(r_test, list(V5_RECORDS))
    ood_v5 = np.isin(r_ood, list(V5_RECORDS))
    subsets = [("All", np.ones_like(id_v5, bool), np.ones_like(ood_v5, bool)),
               ("MLII\n(107, 217)", ~id_v5, ~ood_v5),
               ("V5\n(102, 104)", id_v5, ood_v5)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    x = np.arange(len(subsets))
    deltas = [float(u_one_ood["vacuity"][mo].mean() - u_one["vacuity"][mi].mean())
              for _, mi, mo in subsets]
    aurocs = [ood_metrics(u_one["vacuity"][mi], u_one_ood["vacuity"][mo])["auroc"]
              for _, mi, mo in subsets]
    axes[0].bar(x, deltas, color=["tab:blue", "tab:green", "tab:red"], alpha=0.8,
                edgecolor="k", lw=0.5)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel(r"$\Delta U = U_{\mathrm{OOD}} - U_{\mathrm{ID}}$")
    axes[1].bar(x, aurocs, color=["tab:blue", "tab:green", "tab:red"], alpha=0.8,
                edgecolor="k", lw=0.5)
    axes[1].axhline(0.5, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("OOD detection AUROC"); axes[1].set_ylim(0, 1)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([s[0] for s in subsets], fontsize=7)
    save(fig, "lead_confound")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Figures reviewer Paper 2.")
    ap.add_argument("--split", choices=["patient", "record"], default="patient")
    ap.add_argument("--out", type=Path, default=None,
                    help="repertoire des CSV/JSON d'analyse")
    ap.add_argument("--fig", type=Path, default=None,
                    help="repertoire des figures")
    args = ap.parse_args()

    OUT = args.out or (ROOT / "outputs/paper2_reviewer_patient"
                       if args.split == "patient" else ROOT / "outputs/paper2_reviewer")
    FIG = args.fig or (ROOT / "papers/03_cnria2026_inceptiontime_edl/figures"
                       if args.split == "patient"
                       else ROOT / "papers/03_cnria2026_inceptiontime_edl/figures")
    main(patient_level=args.split == "patient")
