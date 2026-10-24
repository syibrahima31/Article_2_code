"""Figures for Article 6 (identifiability).

Reads the artefacts produced by ``scripts.run_identifiability`` and writes
publication-ready PDFs. Nothing is recomputed here beyond plotting, so the
figures cannot drift from the numbers reported in the tables.

    python -m scripts.make_identifiability_figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-3 of the validated palette (all-pairs CVD-safe).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED = "#1a1a19", "#6b6a63"

CHANNEL_LABELS = {
    "epistemic": r"$U_{\mathrm{ep}}$" + "\n(weights)",
    "distributional": r"$U_{\mathrm{dist}}$" + "\n(vacuity)",
    "aleatoric": r"$U_{\mathrm{al}}$" + "\n(model)",
    "true_aleatoric": r"$H[p(y|x)]$" + "\n(ground truth)",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def _finish(ax: plt.Axes, ylabel: str = "", xlabel: str = "") -> None:
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def fig_response_matrix(sweep_dir: Path, out: Path) -> None:
    """|slope| of each channel against each intervention knob.

    An identifiable decomposition puts one tall bar per group and one short
    one; equal bars mean the channel cannot tell the two causes apart.
    """
    payload = json.loads((sweep_dir / "response_matrix.json").read_text(encoding="utf-8"))
    model, reference = payload["model"], payload["ground_truth_reference"]

    channels = ["epistemic", "distributional", "aleatoric", "true_aleatoric"]
    source = {c: (reference if c == "true_aleatoric" else model) for c in channels}
    d_epistemic = [abs(source[c][f"d_{c}_d_epistemic_level"]) for c in channels]
    d_aleatoric = [abs(source[c][f"d_{c}_d_aleatoric_level"]) for c in channels]

    x = np.arange(len(channels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    bars_e = ax.bar(x - width / 2, d_epistemic, width, color=BLUE, label="epistemic intervention", zorder=3)
    bars_a = ax.bar(x + width / 2, d_aleatoric, width, color=ORANGE, label="aleatoric intervention", zorder=3)

    # Direct value labels: the aqua/low-contrast relief rule, and they let the
    # near-zero epistemic bars be read at all.
    for bars in (bars_e, bars_a):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=7, color=MUTED)

    ax.axvline(2.5, color="#d5d4cd", linewidth=1.0, zorder=1)
    ax.text(3.0, max(d_aleatoric) * 0.55, "reference", ha="center", fontsize=7.5,
            color=MUTED, style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels([CHANNEL_LABELS[c] for c in channels])
    _finish(ax, ylabel="|response| (nats per unit knob)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Which cause moves which channel", fontsize=10, loc="left", pad=8)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def fig_crosstalk(sweep_dir: Path, out: Path) -> None:
    """The model's aleatoric channel against both knobs, versus ground truth.

    Ground truth collapses onto a single curve: it depends on the aleatoric
    knob alone. The model's curves fan out with the epistemic knob, and that
    vertical spread is the cross-talk.
    """
    df = pd.read_csv(sweep_dir / "sweep_runs.csv")
    grouped = df.groupby(["epistemic_level", "aleatoric_level"], as_index=False)[
        ["aleatoric", "true_aleatoric"]
    ].mean()

    e_levels = sorted(grouped["epistemic_level"].unique())
    # Sequential ramp: the epistemic level is a magnitude, not an identity.
    ramp = plt.cm.Blues(np.linspace(0.35, 0.95, len(e_levels)))

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    at_zero: list[float] = []
    for colour, level in zip(ramp, e_levels):
        sub = grouped[grouped["epistemic_level"] == level].sort_values("aleatoric_level")
        ax.plot(sub["aleatoric_level"], sub["aleatoric"], "-o",
                color=colour, linewidth=2, markersize=4, zorder=3,
                label=f"epistemic level {level:g}")
        at_zero.append(float(sub["aleatoric"].iloc[0]))
        # Only the two extremes are direct-labelled; labelling all five collides.
        if level in (e_levels[0], e_levels[-1]):
            ax.annotate(f"e={level:g}", (sub["aleatoric_level"].iloc[-1], sub["aleatoric"].iloc[-1]),
                        textcoords="offset points", xytext=(7, -2), fontsize=8,
                        color=colour, fontweight="bold")

    truth = grouped.groupby("aleatoric_level", as_index=False)["true_aleatoric"].mean()
    ax.plot(truth["aleatoric_level"], truth["true_aleatoric"], "--", color=INK,
            linewidth=1.8, zorder=4, label="ground truth")
    ax.annotate("ground truth", (truth["aleatoric_level"].iloc[-1], truth["true_aleatoric"].iloc[-1]),
                textcoords="offset points", xytext=(7, -3), fontsize=8, color=INK)

    # The whole point of the figure: at a fixed aleatoric level the channel
    # still moves, and it moves because of the *other* knob.
    lo, hi = min(at_zero), max(at_zero)
    ax.annotate("", xy=(-0.015, hi), xytext=(-0.015, lo),
                arrowprops=dict(arrowstyle="<->", color=ORANGE, linewidth=1.4))
    ax.annotate(f"{hi - lo:.2f} nats of \"aleatoric\"\ncaused by the epistemic knob",
                (0.03, lo - 0.04), fontsize=7.5, color=ORANGE, va="top")

    _finish(ax, ylabel=r"$U_{\mathrm{al}}$ (nats)", xlabel="aleatoric level (observation noise)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
    ax.set_xlim(-0.06, 1.2)
    ax.set_title("The aleatoric channel also answers to the epistemic knob",
                 fontsize=10, loc="left", pad=8)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def fig_retrospective(csv_path: Path, out: Path) -> None:
    """Channel magnitudes of the trained MIT-BIH hybrids, per seed.

    Log scale, because the weight channel sits two to three orders of
    magnitude below the other two -- which is the finding.
    """
    df = pd.read_csv(csv_path)
    df = df[df["split"] == "test_id"].copy()
    df["seed"] = df["checkpoint"].str.extract(r"seed(\d+)")
    df = df.sort_values("seed")

    y = np.arange(len(df))
    offsets = (0.26, 0.0, -0.26)
    series = [
        ("u_epistemic", BLUE, r"$U_{\mathrm{ep}}$ (weights)"),
        ("u_distributional", ORANGE, r"$U_{\mathrm{dist}}$ (vacuity)"),
        ("u_aleatoric", AQUA, r"$U_{\mathrm{al}}$"),
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for (column, colour, label), offset in zip(series, offsets):
        ax.scatter(df[column], y + offset, s=46, color=colour, label=label, zorder=3)
        for value, position in zip(df[column], y + offset):
            ax.annotate(f"{value:.4f}", (value, position), textcoords="offset points",
                        xytext=(8, -2.5), fontsize=6.8, color=MUTED)

    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([f"seed {s}" for s in df["seed"]])
    ax.set_xlim(5e-5, 8.0)
    ax.grid(axis="x", color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("uncertainty (nats, log scale)")
    ax.legend(frameon=False, fontsize=8, loc="lower right", ncol=3,
              bbox_to_anchor=(1.0, -0.42))
    ax.set_title("Trained MIT-BIH hybrids: the weight channel is inert",
                 fontsize=10, loc="left", pad=8)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Figures for Article 6.")
    p.add_argument("--sweep-dir", default="outputs/identifiability/sweep")
    p.add_argument("--retro-csv", default="outputs/identifiability/retrospective_diagnostic.csv")
    p.add_argument("--out-dir", default="papers/06_identifiability/en/figures")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep_dir = Path(args.sweep_dir)

    fig_response_matrix(sweep_dir, out_dir / "response_matrix.pdf")
    fig_crosstalk(sweep_dir, out_dir / "crosstalk.pdf")
    fig_retrospective(Path(args.retro_csv), out_dir / "retrospective_channels.pdf")


if __name__ == "__main__":
    main()
