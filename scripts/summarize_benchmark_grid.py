"""Aggregate the Article 4 grid into the tables used in the manuscript.

Reads every ``metrics.json`` written by ``scripts.run_benchmark_grid`` and emits:

* ``all_runs.csv``       — one row per (backbone, method, seed)
* ``summary.csv``        — mean/std over seeds, one row per (backbone, method)
* ``table_main.tex``     — backbone x head, macro-F1 and OOD-AUROC (mean±std)
* ``table_<metric>.tex`` — one full grid per metric in ``--metrics``
* ``coverage.csv``       — which cells are missing, so a partial grid is legible

Usage:
    python -m scripts.summarize_benchmark_grid --root outputs/benchmark_unified
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.models.backbone_registry import BACKBONE_LABELS, BACKBONE_ORDER

METHOD_ORDER = ["softmax", "mc_dropout", "deep_ensemble", "edl", "bnn", "hybrid"]
METHOD_LABELS = {
    "softmax": "Softmax",
    "mc_dropout": "MC Dropout",
    "deep_ensemble": "Deep Ensemble",
    "edl": "EDL",
    "bnn": "BNN",
    "hybrid": "Hybrid (BNN+EDL)",
}
# Metrics where a lower value is better, so the LaTeX bolding picks the min.
LOWER_IS_BETTER = {"brier", "ece", "aurc"}


def load_runs(root: Path) -> pd.DataFrame:
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.rglob("metrics.json"))]
    if not records:
        raise SystemExit(f"No metrics.json under {root}. Run scripts.run_benchmark_grid first.")

    df = pd.DataFrame(records)
    df["backbone"] = pd.Categorical(df["backbone"], categories=BACKBONE_ORDER, ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=METHOD_ORDER, ordered=True)
    return df.sort_values(["backbone", "method", "seed"]).reset_index(drop=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    numeric = [c for c in df.columns if df[c].dtype.kind in "fi" and c != "seed"]
    grouped = df.groupby(["backbone", "method"], observed=True)[numeric]
    summary = grouped.agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def coverage_report(df: pd.DataFrame, expected_seeds: int) -> pd.DataFrame:
    counts = (
        df.groupby(["backbone", "method"], observed=True)["seed"]
        .nunique()
        .reset_index(name="seeds_done")
    )
    counts["seeds_expected"] = expected_seeds
    counts["complete"] = counts["seeds_done"] >= expected_seeds
    return counts


def _fmt(mean: float, std: float, scale: float, decimals: int) -> str:
    if pd.isna(mean):
        return "--"
    if pd.isna(std):
        return f"{mean * scale:.{decimals}f}"
    return f"{mean * scale:.{decimals}f}$\\pm${std * scale:.{decimals}f}"


def latex_grid(summary: pd.DataFrame, metric: str, caption: str, label: str,
               scale: float = 100.0, decimals: int = 1) -> str:
    """One LaTeX table: backbones as rows, uncertainty heads as columns."""
    mean_col, std_col = f"{metric}_mean", f"{metric}_std"
    if mean_col not in summary.columns:
        raise KeyError(f"metric '{metric}' absent from the summary")

    pivot_mean = summary.pivot(index="backbone", columns="method", values=mean_col)
    pivot_std = summary.pivot(index="backbone", columns="method", values=std_col)
    backbones = [b for b in BACKBONE_ORDER if b in pivot_mean.index]
    methods = [m for m in METHOD_ORDER if m in pivot_mean.columns]

    best = pivot_mean.min().min() if metric in LOWER_IS_BETTER else pivot_mean.max().max()

    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{l" + "c" * len(methods) + "}",
        "\\toprule",
        "Backbone & " + " & ".join(METHOD_LABELS[m] for m in methods) + " \\\\",
        "\\midrule",
    ]
    for backbone in backbones:
        cells = []
        for method in methods:
            mean = pivot_mean.loc[backbone, method]
            cell = _fmt(mean, pivot_std.loc[backbone, method], scale, decimals)
            if pd.notna(mean) and mean == best:
                cell = f"\\textbf{{{cell}}}"
            cells.append(cell)
        lines.append(f"{BACKBONE_LABELS[backbone]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def latex_main_table(summary: pd.DataFrame) -> str:
    """Macro-F1 and OOD-AUROC side by side — the headline table of the paper."""
    methods = [m for m in METHOD_ORDER if m in set(summary["method"])]
    backbones = [b for b in BACKBONE_ORDER if b in set(summary["backbone"])]
    indexed = summary.set_index(["backbone", "method"])

    lines = [
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Unified benchmark on MIT-BIH: macro-F1 (\\%) and OOD-AUROC (\\%), "
        "mean$\\pm$std over 5 seeds. Every cell shares one training protocol; only the "
        "backbone (rows) and the uncertainty head (columns) vary.}",
        "\\label{tab:grid_main}",
        "\\begin{tabular}{l" + "cc" * len(methods) + "}",
        "\\toprule",
        "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{METHOD_LABELS[m]}}}" for m in methods) + " \\\\",
        "".join(f"\\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(methods))),
        "Backbone & " + " & ".join("F1 & AUROC" for _ in methods) + " \\\\",
        "\\midrule",
    ]
    for backbone in backbones:
        cells = []
        for method in methods:
            if (backbone, method) in indexed.index:
                row = indexed.loc[(backbone, method)]
                cells.append(_fmt(row["f1_macro_mean"], row["f1_macro_std"], 100.0, 1))
                cells.append(_fmt(row["ood_auroc_mean"], row["ood_auroc_std"], 100.0, 1))
            else:
                cells += ["--", "--"]
        lines.append(f"{BACKBONE_LABELS[backbone]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate the unified benchmark grid.")
    p.add_argument("--root", default="outputs/benchmark_unified")
    p.add_argument("--out", default=None, help="output directory (defaults to --root)")
    p.add_argument("--expected-seeds", type=int, default=5)
    p.add_argument(
        "--metrics",
        nargs="+",
        default=["f1_macro", "accuracy", "ece", "brier", "ood_auroc", "aurc"],
    )
    args = p.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root
    out.mkdir(parents=True, exist_ok=True)

    df = load_runs(root)
    summary = summarize(df)
    coverage = coverage_report(df, args.expected_seeds)

    df.to_csv(out / "all_runs.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    coverage.to_csv(out / "coverage.csv", index=False)

    (out / "table_main.tex").write_text(latex_main_table(summary), encoding="utf-8")
    for metric in args.metrics:
        if f"{metric}_mean" not in summary.columns:
            print(f"[summarize] metric '{metric}' not found, skipped")
            continue
        direction = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
        tex = latex_grid(
            summary,
            metric,
            caption=f"{metric.replace('_', ' ')} (\\%, {direction}), mean$\\pm$std over seeds.",
            label=f"tab:grid_{metric}",
        )
        (out / f"table_{metric}.tex").write_text(tex, encoding="utf-8")

    incomplete = coverage[~coverage["complete"]]
    print(f"[summarize] {len(df)} runs, {len(summary)} (backbone, head) cells -> {out}")
    if len(incomplete):
        print(f"[summarize] {len(incomplete)} incomplete cell(s):")
        print(incomplete.to_string(index=False))

    headline = summary[["backbone", "method", "f1_macro_mean", "ece_mean", "ood_auroc_mean"]]
    print(headline.to_string(index=False))


if __name__ == "__main__":
    main()
