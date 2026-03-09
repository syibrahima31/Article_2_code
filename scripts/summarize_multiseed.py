#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def extract_seed(path: str) -> int | None:
    match = re.search(r"seed(\d+)", path)
    if match is None:
        return None
    return int(match.group(1))


def fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed summary_table.csv files.")
    parser.add_argument(
        "--pattern",
        type=str,
        default="outputs/mitdb_article_seed*/summary_table.csv",
        help="Glob pattern for per-seed summary_table.csv files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/mitdb_multiseed_summary.csv",
        help="Output CSV path with mean/std columns.",
    )
    parser.add_argument(
        "--formatted-output",
        type=str,
        default="outputs/mitdb_multiseed_summary_formatted.csv",
        help="Output CSV path with 'mean +- std' formatted metrics.",
    )
    parser.add_argument(
        "--raw-output",
        type=str,
        default="outputs/mitdb_multiseed_all_runs.csv",
        help="Output CSV path with concatenated per-seed rows.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=4,
        help="Number of decimals in formatted output.",
    )
    args = parser.parse_args()

    files = sorted(Path().glob(args.pattern))
    if not files:
        raise SystemExit(f"No files found for pattern: {args.pattern}")

    frames: list[pd.DataFrame] = []
    fallback_seed = 0
    for file_path in files:
        df = pd.read_csv(file_path)
        seed = extract_seed(str(file_path))
        if seed is None:
            seed = fallback_seed
            fallback_seed += 1

        df["seed"] = seed
        df["source_file"] = str(file_path)
        frames.append(df)

    all_df = pd.concat(frames, ignore_index=True)
    metric_cols = [c for c in all_df.columns if c not in {"model", "seed", "source_file"}]

    summary = all_df.groupby("model", as_index=False)[metric_cols].agg(["mean", "std"])
    summary.columns = ["model"] + [f"{metric}_{stat}" for metric, stat in summary.columns.tolist()[1:]]
    summary = summary.sort_values("model").reset_index(drop=True)

    formatted = pd.DataFrame({"model": summary["model"]})
    for metric in metric_cols:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        formatted[metric] = summary[mean_col].apply(lambda v: fmt(v, args.decimals)) + " +- " + summary[std_col].apply(
            lambda v: fmt(v, args.decimals)
        )

    output_path = Path(args.output)
    formatted_output_path = Path(args.formatted_output)
    raw_output_path = Path(args.raw_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary.to_csv(output_path, index=False)
    formatted.to_csv(formatted_output_path, index=False)
    all_df.to_csv(raw_output_path, index=False)

    print(f"Saved summary: {output_path}")
    print(f"Saved formatted summary: {formatted_output_path}")
    print(f"Saved all runs: {raw_output_path}")
    print()
    print(formatted.to_string(index=False))


if __name__ == "__main__":
    main()
