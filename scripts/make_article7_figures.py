"""Article 7 — figures and LaTeX tables from the group-conformal protocol.

Reads outputs/article7/exp{A,B,C,D}*.csv and writes
papers/07_group_conditional/en/{figures,tables}. No number is ever typed
into the manuscript by hand.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "article7"
PAP = ROOT / "papers" / "07_group_conditional" / "en"
FIG, TAB = PAP / "figures", PAP / "tables"

# validated categorical palette (blue / orange / aqua / violet), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"
METHODS = ["marginal", "group", "class", "group_class"]
MLABEL = {"marginal": "Marginal", "group": "Group-Mondrian",
          "class": "Class-Mondrian", "group_class": "Group$\\times$Class"}
SHORT = {"marginal": "marginal", "group": "group", "class": "class",
         "group_class": "group$\\times$class"}
SCHEME = "therapy"
ALPHA = 0.05

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6,
    "grid.color": GRID, "grid.linewidth": 0.5, "figure.dpi": 200,
    "savefig.bbox": "tight", "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
})


def _clean(ax, ylabel=None, xlabel=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def fmt(v, d=3):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def ms(s, d=3):
    return f"${np.mean(s):.{d}f} \\pm {np.std(s, ddof=1):.{d}f}$" if len(s) > 1 else fmt(np.mean(s), d)


# ──────────────────────────────────────────────────────────────────
#  Figure 1 — anatomy of the marginal guarantee (official split)
# ──────────────────────────────────────────────────────────────────

def fig_anatomy(A: pd.DataFrame) -> dict:
    sub = A[(A.alpha == ALPHA) & (A.scheme == SCHEME) & (A.method == "marginal")
            & (A["head"] == "edl")]
    cls = {}
    for _, r in sub.iterrows():
        for k, v in json.loads(r.per_class).items():
            if v["cov"] is not None and v["n"] >= 20:
                cls.setdefault(k, []).append(v["cov"])
    pat = {}
    for _, r in sub.iterrows():
        for k, v in json.loads(r.per_patient).items():
            pat.setdefault(k, []).append(v["cov"])
    marg = sub.coverage.to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4),
                             gridspec_kw={"width_ratios": [1, 2.1]})
    for ax, dat, xlab, col in [(axes[0], cls, "AAMI class", C[0]),
                               (axes[1], pat, "held-out patient (MIT-BIH record)", C[3])]:
        keys = list(dat)
        m = [np.mean(dat[k]) for k in keys]
        e = [np.std(dat[k], ddof=1) for k in keys]
        ax.bar(range(len(keys)), m, yerr=e, color=col, width=0.62, capsize=1.5,
               error_kw=dict(lw=0.6, ecolor=MUTED), zorder=3)
        ax.set_xticks(range(len(keys)), keys)
        ax.axhline(1 - ALPHA, color="#d03b3b", lw=1.0, ls="--", zorder=4,
                   label="target $1-\\alpha = 0.95$")
        ax.axhline(marg.mean(), color=INK, lw=0.8, ls=":", zorder=4,
                   label=f"realised marginal = {marg.mean():.3f}")
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        _clean(ax, "empirical coverage" if ax is axes[0] else None, xlab)
        for i, v in enumerate(m):
            if v < 1 - ALPHA - 0.02:
                ax.text(i, min(v + e[i] + 0.04, 1.12), f"{v:.2f}", ha="center",
                        color=INK, fontsize=6, zorder=5)
        ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.6,
                  borderpad=0.1, labelspacing=0.25)
    fig.savefig(FIG / "fig_anatomy.pdf")
    plt.close(fig)
    return dict(marginal=float(marg.mean()),
                worst_class=min((np.mean(v), k) for k, v in cls.items()),
                worst_patient=min((np.mean(v), k) for k, v in pat.items()))


# ──────────────────────────────────────────────────────────────────
#  Figure 2 — the price of conditional validity
# ──────────────────────────────────────────────────────────────────

def fig_price(Cc: pd.DataFrame) -> None:
    """Grouped bars: what each taxonomy buys (left) and what it costs (right)."""
    sub = Cc[(Cc.alpha == ALPHA) & (Cc.scheme == SCHEME)]
    x = np.arange(len(METHODS))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for j, (col, ylab) in enumerate([("worst_class_cov", "worst-class coverage"),
                                     ("defer", "deferral rate (set size $\\geq 2$)")]):
        ax = axes[j]
        for i, head in enumerate(["edl", "softmax"]):
            m = [sub[(sub["head"] == head) & (sub.method == t)][col].mean() for t in METHODS]
            e = [sub[(sub["head"] == head) & (sub.method == t)][col].std() for t in METHODS]
            ax.bar(x + (i - 0.5) * (w + 0.02), m, w, yerr=e, capsize=1.5,
                   color=C[i], zorder=3, error_kw=dict(lw=0.6, ecolor=MUTED),
                   label="evidential head" if i == 0 else "softmax head")
        if col == "worst_class_cov":
            ax.axhline(1 - ALPHA, color="#d03b3b", lw=1.0, ls="--", zorder=4,
                       label="target $1-\\alpha$")
        ax.set_xticks(x, [SHORT[t] for t in METHODS], fontsize=7)
        ax.set_ylim(0, 1.28)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.legend(frameon=False, loc="upper left", handlelength=1.4,
                  borderpad=0.1, labelspacing=0.25)
        _clean(ax, ylab, "Mondrian taxonomy")
    fig.savefig(FIG / "fig_price.pdf")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────
#  Figure 3 — exchangeability audit
# ──────────────────────────────────────────────────────────────────

def fig_exchange(B: pd.DataFrame, E: pd.DataFrame) -> dict:
    """(a) spread of realised marginal coverage, beat- vs patient-level splits.
    (b) minority-class coverage on one fixed evaluation set, when the calibration
    patients are the evaluation patients themselves or ten other people."""
    sub = B[(B.alpha == ALPHA) & (B["head"] == "edl")]
    seg, pat = sub[sub.regime == "segment"], sub[sub.regime == "patient"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))

    ax = axes[0]
    bins = np.linspace(min(sub.coverage.min(), 0.94), sub.coverage.max(), 44)
    for i, (lab, d) in enumerate([("beat-level split", seg), ("patient-level split", pat)]):
        ax.hist(d.coverage, bins=bins, color=C[i], alpha=0.75, zorder=3,
                label=f"{lab} (s.d. {d.coverage.std():.4f})")
    ax.axvline(1 - ALPHA, color="#d03b3b", lw=1.0, ls="--", zorder=4,
               label="target $1-\\alpha$")
    ax.legend(frameon=False, loc="upper left", handlelength=1.4, borderpad=0.1,
              labelspacing=0.25)
    _clean(ax, "draws", "realised marginal coverage")

    ax = axes[1]
    e = E[(E.alpha == ALPHA) & (E.method == "class")]   # all ten models
    bins = np.linspace(0, 1, 44)
    for i, (arm, lab) in enumerate([("shared", "calibration shares the test patients"),
                                    ("disjoint", "calibration on ten other patients")]):
        d = e[e.arm == arm]
        ax.hist(d.cov_S, bins=bins, color=C[i], alpha=0.75, zorder=3,
                label=f"{lab}\n(mean {d.cov_S.mean():.3f})")
    ax.axvline(1 - ALPHA, color="#d03b3b", lw=1.0, ls="--", zorder=4)
    ax.legend(frameon=False, loc="upper left", handlelength=1.4, borderpad=0.1,
              labelspacing=0.4, fontsize=6)
    _clean(ax, None, "class-S coverage, class-conditional sets")
    fig.savefig(FIG / "fig_exchange.pdf")
    plt.close(fig)

    ec = E[(E.alpha == ALPHA) & (E.method == "class")]
    em = E[(E.alpha == ALPHA) & (E.method == "marginal")]
    return dict(sd_segment=float(seg.coverage.std()), sd_patient=float(pat.coverage.std()),
                ratio=float(pat.coverage.var() / seg.coverage.var()),
                ratio_softmax=float(
                    B[(B.alpha == ALPHA) & (B["head"] == "softmax") & (B.regime == "patient")].coverage.var()
                    / B[(B.alpha == ALPHA) & (B["head"] == "softmax") & (B.regime == "segment")].coverage.var()),
                covS_disjoint_edl=float(
                    E[(E.alpha == ALPHA) & (E.method == "class") & (E["head"] == "edl")
                      & (E.arm == "disjoint")].cov_S.mean()),
                covS_disjoint_softmax=float(
                    E[(E.alpha == ALPHA) & (E.method == "class") & (E["head"] == "softmax")
                      & (E.arm == "disjoint")].cov_S.mean()),
                covS_shared=float(ec[ec.arm == "shared"].cov_S.mean()),
                covS_disjoint=float(ec[ec.arm == "disjoint"].cov_S.mean()),
                covS_disjoint_sd=float(ec[ec.arm == "disjoint"].cov_S.std()),
                marg_shared=float(em[em.arm == "shared"].coverage.mean()),
                marg_disjoint=float(em[em.arm == "disjoint"].coverage.mean()))


# ──────────────────────────────────────────────────────────────────
#  Figure 4 — how many calibration patients a stratum needs
# ──────────────────────────────────────────────────────────────────

def fig_samplesize(D: pd.DataFrame) -> dict:
    """Left: minority-class coverage vs calibration budget. Right: its spread
    across models once the whole calibration pool is used."""
    sub = D[(D.alpha == ALPHA) & (D.method == "class")]
    k = np.array(sorted(sub.m_cal_pat.unique()))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4),
                             gridspec_kw={"width_ratios": [1.5, 1]})

    ax = axes[0]
    for i, (ctrl, lab) in enumerate([("patients", "$m$ calibration patients"),
                                     ("matched_beats", "same beat budget, 10 patients")]):
        g = sub[sub.control == ctrl].groupby("m_cal_pat")
        med = g.cov_S.mean().to_numpy()
        lo, hi = g.cov_S.quantile(0.1).to_numpy(), g.cov_S.quantile(0.9).to_numpy()
        ax.fill_between(k, lo, hi, color=C[i], alpha=0.18, zorder=2)
        ax.plot(k, med, color=C[i], lw=1.6, marker="o" if i == 0 else "s", ms=4,
                ls="-" if i == 0 else "--", zorder=3, label=lab)
    ax.axhline(1 - ALPHA, color="#d03b3b", lw=1.0, ls="--", zorder=4)
    ax.text(1.0, 1 - ALPHA + 0.02, "target $1-\\alpha$", color="#d03b3b", fontsize=6)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=False, loc="lower right")
    _clean(ax, "class-S coverage", "calibration patients $m$")

    ax = axes[1]
    full = sub[(sub.m_cal_pat == k.max()) & (sub.control == "patients")]
    per = full.groupby(["head", "seed"]).cov_S.mean()
    for i, head in enumerate(["edl", "softmax"]):
        v = per.loc[head].to_numpy()
        ax.scatter(np.full(len(v), i) + np.linspace(-0.09, 0.09, len(v)), v,
                   s=26, color=C[i], zorder=3, edgecolor="#fcfcfb", linewidth=0.6)
    ax.axhline(1 - ALPHA, color="#d03b3b", lw=1.0, ls="--", zorder=4)
    ax.set_xticks([0, 1], ["evidential", "softmax"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0, 1.08)
    ax.set_title("full budget ($m=10$)", color=INK)
    _clean(ax, None, "one point per trained model")
    fig.savefig(FIG / "fig_samplesize.pdf")
    plt.close(fig)
    g = sub[sub.control == "patients"].groupby("m_cal_pat")
    return dict(covS_m1=float(g.cov_S.mean().iloc[0]),
                covS_full=float(g.cov_S.mean().iloc[-1]),
                covS_full_sd=float(sub[(sub.m_cal_pat == k.max())
                                       & (sub.control == "patients")]
                                   .groupby(["head", "seed"]).cov_S.mean().std()),
                covS_full_min=float(per.min()), covS_full_max=float(per.max()),
                n_models_below=int((per < 1 - ALPHA).sum()), n_models=int(len(per)))


# ──────────────────────────────────────────────────────────────────
#  Tables
# ──────────────────────────────────────────────────────────────────

def tab_groups(groups: pd.DataFrame, idx: pd.DataFrame) -> None:
    held = idx[idx.split.isin(["val", "test"])].copy()
    held["record"] = held["record"].astype(str)
    gg = groups.set_index("record")
    rows = []
    for scheme, col in [("Sex", "sex"), ("Age", "age_band"),
                        ("Therapy burden", "therapy_burden"),
                        ("Cardiac glycoside", "cardiac_glycoside")]:
        lev = held["record"].map(gg[col].astype(str))
        for l in sorted(lev.unique()):
            m = lev == l
            rows.append((scheme, l.replace("_", " ").replace("A lt60", "$<60$")
                         .replace("B ge60", "$\\geq 60$").replace("T0 none", "none")
                         .replace("T1 mono", "monotherapy").replace("T2 poly", "polytherapy"),
                         held[m]["record"].nunique(), int(m.sum()), 100 * m.mean()))
    with open(TAB / "tab_groups.tex", "w") as f:
        f.write("\\begin{tabular}{llrrr}\n\\toprule\n")
        f.write("Taxonomy & Stratum & Patients & Beats & \\% \\\\\n\\midrule\n")
        prev = None
        for s, l, npat, nseg, pct in rows:
            f.write(f"{s if s != prev else ''} & {l} & {npat} & {nseg} & {pct:.1f} \\\\\n")
            prev = s
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_official(A: pd.DataFrame) -> None:
    sub = A[(A.alpha == ALPHA) & (A.scheme == SCHEME)]
    with open(TAB / "tab_official.tex", "w") as f:
        f.write("\\begin{tabular}{llccccc}\n\\toprule\n")
        f.write("Head & Taxonomy & Coverage & Worst class & Worst patient & "
                "Set size & Deferral \\\\\n\\midrule\n")
        for head in ["edl", "softmax"]:
            for m in METHODS:
                d = sub[(sub["head"] == head) & (sub.method == m)]
                lab = ("EDL" if head == "edl" else "Softmax") if m == METHODS[0] else ""
                f.write(f"{lab} & {MLABEL[m]} & "
                        f"{ms(d.coverage)} & {ms(d.worst_class_cov)} & "
                        f"{ms(d.worst_patient_cov)} & {ms(d.set_size, 2)} & "
                        f"{ms(d.defer)} \\\\\n")
            if head == "edl":
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_conditioning(Cc: pd.DataFrame) -> None:
    sub = Cc[(Cc.alpha == ALPHA) & (Cc.scheme == SCHEME)]
    with open(TAB / "tab_conditioning.tex", "w") as f:
        f.write("\\begin{tabular}{llcccccc}\n\\toprule\n")
        f.write("Head & Taxonomy & Coverage & Worst class & Worst group & Worst cell & "
                "Set size & Deferral \\\\\n\\midrule\n")
        for head in ["edl", "softmax"]:
            for m in METHODS:
                d = sub[(sub["head"] == head) & (sub.method == m)]
                lab = ("EDL" if head == "edl" else "Softmax") if m == METHODS[0] else ""
                f.write(f"{lab} & {MLABEL[m]} & "
                        f"{ms(d.coverage)} & {ms(d.worst_class_cov)} & "
                        f"{ms(d.worst_group_cov)} & {ms(d.worst_cell_cov)} & "
                        f"{ms(d.set_size, 2)} & {ms(d.defer)} \\\\\n")
            if head == "edl":
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_perclass(A: pd.DataFrame) -> None:
    sub = A[(A.alpha == ALPHA) & (A.scheme == SCHEME) & (A["head"] == "edl")]
    data, n_by_class = {}, {}
    for m in ["marginal", "class"]:
        for _, r in sub[sub.method == m].iterrows():
            for k, v in json.loads(r.per_class).items():
                if v["cov"] is not None:
                    data.setdefault((m, k), []).append(v["cov"])
                    n_by_class[k] = v["n"]
    with open(TAB / "tab_perclass.tex", "w") as f:
        f.write("\\begin{tabular}{lrcc}\n\\toprule\n")
        f.write("AAMI class & Beats & Marginal & Class-Mondrian \\\\\n\\midrule\n")
        for c in [k for (mm, k) in data if mm == "marginal"]:
            f.write(f"{c} & {n_by_class[c]} & {ms(data[('marginal', c)])} & "
                    f"{ms(data[('class', c)])} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_samplesize(D: pd.DataFrame) -> None:
    sub = D[(D.alpha == ALPHA) & (D.control == "patients")]
    marg = sub[sub.method == "marginal"].groupby("m_cal_pat")
    cls = sub[sub.method == "class"].groupby("m_cal_pat")
    with open(TAB / "tab_samplesize.tex", "w") as f:
        f.write("\\begin{tabular}{rrrcccc}\n\\toprule\n")
        f.write("$m$ & Beats & S beats & Marginal cov. & Class-cond.\\ cov. & "
                "Class-S cov. & Cells $<$ floor \\\\\n\\midrule\n")
        for m in sorted(sub.m_cal_pat.unique()):
            dm, dc = marg.get_group(m), cls.get_group(m)
            f.write(f"{m} & {dm.n_cal_seg.mean():.0f} & {dm.n_cal_S.mean():.0f} & "
                    f"{dm.coverage.mean():.3f} & {dc.coverage.mean():.3f} & "
                    f"${dc.cov_S.mean():.3f} \\pm {dc.cov_S.std():.3f}$ & "
                    f"{dc.classes_below_floor.mean():.2f} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tab_shared(E: pd.DataFrame) -> None:
    sub = E[E.alpha == ALPHA]
    with open(TAB / "tab_shared.tex", "w") as f:
        f.write("\\begin{tabular}{llrcccc}\n\\toprule\n")
        f.write("Taxonomy & Calibration patients & Cal.\\ beats & Coverage & Class-S & "
                "Class-V & Deferral \\\\\n\\midrule\n")
        for meth in ["marginal", "class"]:
            for arm, lab in [("shared", "shared with test"), ("disjoint", "disjoint")]:
                d = sub[(sub.method == meth) & (sub.arm == arm)]
                f.write(f"{MLABEL[meth] if arm == 'shared' else ''} & {lab} & "
                        f"{d.n_cal.mean():.0f} & {ms(d.coverage)} & {ms(d.cov_S)} & "
                        f"{ms(d.cov_V)} & {ms(d.defer)} \\\\\n")
            if meth == "marginal":
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(OUT / "expA_official_split.csv")
    B = pd.read_csv(OUT / "expB_exchangeability.csv")
    Cc = pd.read_csv(OUT / "expC_conditioning.csv")
    D = pd.read_csv(OUT / "expD_sample_size.csv")
    E = pd.read_csv(OUT / "expE_shared_patients.csv")
    groups = pd.read_csv(OUT / "patient_groups.csv", dtype={"record": str})
    idx = pd.read_csv(OUT / "segments_index.csv", dtype={"record": str})

    summary = dict(anatomy=fig_anatomy(A), exchangeability=fig_exchange(B, E),
                   sample_size=fig_samplesize(D))
    fig_price(Cc)
    tab_groups(groups, idx)
    tab_official(A)
    tab_conditioning(Cc)
    tab_perclass(A)
    tab_samplesize(D)
    tab_shared(E)
    (OUT / "figure_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
