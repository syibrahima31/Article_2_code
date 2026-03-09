from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SplitConfig:
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    ood_ratio: float
    stratified_group_split: bool


def _validate_ratios(cfg: SplitConfig) -> None:
    ratios = [cfg.train_ratio, cfg.val_ratio, cfg.test_ratio, cfg.ood_ratio]
    if any(r < 0.0 for r in ratios):
        raise ValueError("All ratios must be >= 0.")
    total = sum(ratios)
    if total <= 0.0:
        raise ValueError("At least one ratio must be > 0.")
    if total > 1.0 + 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio + ood_ratio must be <= 1.")


def _normalized_non_ood_ratios(cfg: SplitConfig) -> tuple[float, float, float]:
    total = cfg.train_ratio + cfg.val_ratio + cfg.test_ratio
    if total <= 0.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must be > 0.")
    return cfg.train_ratio / total, cfg.val_ratio / total, cfg.test_ratio / total


def _make_relative_signal_paths(df: pd.DataFrame, metadata_path: Path) -> pd.DataFrame:
    out = df.copy()
    base_dir = metadata_path.parent
    rel_paths = []
    for p in out["signal_path"].astype(str):
        path = Path(p)
        if path.is_absolute():
            try:
                rel_paths.append(str(path.relative_to(base_dir)))
            except ValueError:
                rel_paths.append(str(path))
        else:
            rel_paths.append(str(path))
    out["signal_path"] = rel_paths
    return out


def _split_indices_by_groups(
    groups: np.ndarray,
    n_samples: int,
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_groups = np.array(sorted(set(groups.tolist())))
    rng.shuffle(unique_groups)

    group_to_indices: dict[str, np.ndarray] = {}
    for g in unique_groups:
        idx = np.where(groups == g)[0]
        group_to_indices[str(g)] = idx

    train_target = int(round(n_samples * train_ratio))
    val_target = int(round(n_samples * val_ratio))

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for g in unique_groups:
        idx = group_to_indices[str(g)].tolist()
        if len(train_idx) < train_target:
            train_idx.extend(idx)
        elif len(val_idx) < val_target:
            val_idx.extend(idx)
        else:
            test_idx.extend(idx)

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def _split_indices_by_groups_stratified(
    groups: np.ndarray,
    labels: np.ndarray,
    n_samples: int,
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_groups = np.array(sorted(set(groups.tolist())))
    rng.shuffle(unique_groups)

    group_to_indices: dict[str, np.ndarray] = {}
    group_to_size: dict[str, int] = {}
    group_to_label_counts: dict[str, np.ndarray] = {}

    num_classes = int(labels.max()) + 1
    total_label_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    target_size = np.array(
        [
            n_samples * train_ratio,
            n_samples * val_ratio,
            n_samples * max(0.0, 1.0 - train_ratio - val_ratio),
        ],
        dtype=np.float64,
    )
    target_label_counts = np.vstack(
        [
            total_label_counts * train_ratio,
            total_label_counts * val_ratio,
            total_label_counts * max(0.0, 1.0 - train_ratio - val_ratio),
        ]
    )

    for g in unique_groups:
        idx = np.where(groups == g)[0]
        key = str(g)
        group_to_indices[key] = idx
        group_to_size[key] = len(idx)
        group_labels = labels[idx]
        group_to_label_counts[key] = np.bincount(group_labels, minlength=num_classes).astype(np.float64)

    split_indices: list[list[int]] = [[], [], []]
    split_sizes = np.zeros(3, dtype=np.float64)
    split_label_counts = np.zeros((3, num_classes), dtype=np.float64)

    group_order = sorted(unique_groups.tolist(), key=lambda g: group_to_size[str(g)], reverse=True)
    for g in group_order:
        key = str(g)
        g_size = float(group_to_size[key])
        g_label = group_to_label_counts[key]

        best_split = 0
        best_cost = float("inf")
        for split_id in range(3):
            next_sizes = split_sizes.copy()
            next_sizes[split_id] += g_size
            next_labels = split_label_counts.copy()
            next_labels[split_id] += g_label

            size_cost = np.sum((next_sizes - target_size) ** 2)
            label_cost = np.sum((next_labels - target_label_counts) ** 2)
            cost = size_cost + 2.0 * label_cost
            if cost < best_cost:
                best_cost = cost
                best_split = split_id

        split_indices[best_split].extend(group_to_indices[key].tolist())
        split_sizes[best_split] += g_size
        split_label_counts[best_split] += g_label

    return np.array(split_indices[0]), np.array(split_indices[1]), np.array(split_indices[2])


def _split_indices_flat(
    n_samples: int,
    train_ratio: float,
    val_ratio: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    n_train = int(round(n_samples * train_ratio))
    n_val = int(round(n_samples * val_ratio))

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]
    return train_idx, val_idx, test_idx


def split_metadata(df: pd.DataFrame, cfg: SplitConfig) -> dict[str, pd.DataFrame]:
    _validate_ratios(cfg)
    rng = np.random.default_rng(cfg.seed)

    required = {"signal_path", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in metadata: {sorted(missing)}")

    work = df.copy()
    work["label"] = work["label"].astype(int)

    if "is_ood" in work.columns:
        ood_df = work[work["is_ood"].astype(bool)].copy()
        id_df = work[~work["is_ood"].astype(bool)].copy()
    else:
        if cfg.ood_ratio > 0.0:
            idx = np.arange(len(work))
            rng.shuffle(idx)
            n_ood = int(round(len(work) * cfg.ood_ratio))
            ood_idx = idx[:n_ood]
            id_idx = idx[n_ood:]
            ood_df = work.iloc[ood_idx].copy()
            id_df = work.iloc[id_idx].copy()
        else:
            ood_df = work.iloc[0:0].copy()
            id_df = work.copy()

    train_ratio, val_ratio, _test_ratio = _normalized_non_ood_ratios(cfg)

    if len(id_df) == 0:
        raise ValueError("No in-distribution samples available after OOD split.")

    if "patient_id" in id_df.columns and id_df["patient_id"].notna().any():
        groups = id_df["patient_id"].astype(str).to_numpy()
        labels = id_df["label"].to_numpy()
        if cfg.stratified_group_split:
            train_idx, val_idx, test_idx = _split_indices_by_groups_stratified(
                groups=groups,
                labels=labels,
                n_samples=len(id_df),
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                rng=rng,
            )
        else:
            train_idx, val_idx, test_idx = _split_indices_by_groups(
                groups=groups,
                n_samples=len(id_df),
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                rng=rng,
            )
    else:
        train_idx, val_idx, test_idx = _split_indices_flat(
            n_samples=len(id_df),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            rng=rng,
        )

    train_df = id_df.iloc[train_idx].copy()
    val_df = id_df.iloc[val_idx].copy()
    test_df = id_df.iloc[test_idx].copy()

    return {
        "train": train_df[["signal_path", "label"]].reset_index(drop=True),
        "val": val_df[["signal_path", "label"]].reset_index(drop=True),
        "test": test_df[["signal_path", "label"]].reset_index(drop=True),
        "ood": ood_df[["signal_path", "label"]].reset_index(drop=True),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate ECG manifests with patient-aware splits.")
    parser.add_argument("--metadata", type=str, required=True, help="Path to input metadata CSV.")
    parser.add_argument("--output-dir", type=str, default="data", help="Directory for output manifests.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--ood-ratio", type=float, default=0.0)
    parser.add_argument(
        "--stratified-group-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use patient-aware stratified split when patient_id is available.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metadata_path = Path(args.metadata)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = SplitConfig(
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        ood_ratio=args.ood_ratio,
        stratified_group_split=args.stratified_group_split,
    )

    df = pd.read_csv(metadata_path)
    df = _make_relative_signal_paths(df, metadata_path)
    splits = split_metadata(df, cfg)

    for split_name, split_df in splits.items():
        path = output_dir / f"{split_name}_manifest.csv"
        split_df.to_csv(path, index=False)
        print(f"wrote {path} rows={len(split_df)}")


if __name__ == "__main__":
    main()
