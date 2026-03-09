from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import wfdb
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Missing dependency 'wfdb'. Install it in the active environment with: "
        "`python -m pip install wfdb` or `python -m pip install -r requirements.txt`."
    ) from e

from src.data.prepare_manifests import SplitConfig, split_metadata


@dataclass
class MITDBConfig:
    raw_dir: str
    output_dir: str
    channel: int
    window_size: int
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    ood_ratio: float
    stratified_group_split: bool
    download: bool
    ood_classes: set[str]


AAMI_SYMBOL_TO_CLASS = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
    "|": "Q",
}

AAMI_CLASS_TO_ID = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}


def _zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


def _resolve_records(raw_dir: Path) -> list[str]:
    records_file = raw_dir / "RECORDS"
    if records_file.exists():
        records = [line.strip() for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if records:
            return records

    dat_records = sorted({p.stem for p in raw_dir.glob("*.dat")})
    if dat_records:
        return dat_records

    return []


def _download_mitdb_if_needed(raw_dir: Path, download: bool) -> None:
    if _resolve_records(raw_dir):
        return
    if not download:
        raise FileNotFoundError(
            f"No MITDB records found in {raw_dir}. Enable --download or place WFDB files manually."
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database("mitdb", dl_dir=str(raw_dir))


def _extract_segments(cfg: MITDBConfig) -> pd.DataFrame:
    raw_dir = Path(cfg.raw_dir)
    output_dir = Path(cfg.output_dir)
    segments_dir = output_dir / "segments"

    _download_mitdb_if_needed(raw_dir, cfg.download)

    records = _resolve_records(raw_dir)
    if not records:
        raise RuntimeError(f"Unable to find MITDB records in {raw_dir}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    segments_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    half = cfg.window_size // 2

    for record_name in records:
        record_path = raw_dir / record_name
        record = wfdb.rdrecord(str(record_path), channels=[cfg.channel])
        ann = wfdb.rdann(str(record_path), "atr")

        signal = record.p_signal[:, 0].astype(np.float32)

        for beat_idx, (sample, symbol) in enumerate(zip(ann.sample, ann.symbol)):
            if symbol not in AAMI_SYMBOL_TO_CLASS:
                continue

            cls = AAMI_SYMBOL_TO_CLASS[symbol]
            label_id = AAMI_CLASS_TO_ID[cls]

            start = int(sample) - half
            end = start + cfg.window_size
            if start < 0 or end > len(signal):
                continue

            segment = _zscore(signal[start:end]).astype(np.float32)
            seg_name = f"{record_name}_{int(sample)}_{beat_idx}.npy"
            seg_path = segments_dir / seg_name
            np.save(seg_path, segment)

            rows.append(
                {
                    "signal_path": str(Path("segments") / seg_name),
                    "label": label_id,
                    "patient_id": str(record_name),
                    "symbol": symbol,
                    "aami_class": cls,
                    "is_ood": cls in cfg.ood_classes,
                }
            )

    if not rows:
        raise RuntimeError("No segments extracted. Check channel/window size/data availability.")

    df = pd.DataFrame(rows)
    metadata_path = output_dir / "metadata_mitdb.csv"
    df.to_csv(metadata_path, index=False)

    split_cfg = SplitConfig(
        seed=cfg.seed,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        ood_ratio=cfg.ood_ratio,
        stratified_group_split=cfg.stratified_group_split,
    )

    manifests = split_metadata(df[["signal_path", "label", "patient_id", "is_ood"]], split_cfg)
    for split_name, split_df in manifests.items():
        split_df.to_csv(output_dir / f"{split_name}_manifest.csv", index=False)

    summary = {
        "records": len(records),
        "segments_total": int(len(df)),
        "classes": {k: int(v) for k, v in df["aami_class"].value_counts().to_dict().items()},
        "ood_classes": sorted(cfg.ood_classes),
        "window_size": cfg.window_size,
        "channel": cfg.channel,
    }

    with open(output_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump({"aami_class_to_id": AAMI_CLASS_TO_ID, "symbol_to_aami": AAMI_SYMBOL_TO_CLASS}, f, indent=2)

    with open(output_dir / "summary_mitdb.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Generated MITDB dataset at: {output_dir}")
    print(f"Metadata: {output_dir / 'metadata_mitdb.csv'}")
    print(f"Train/Val/Test/OOD manifests generated in {output_dir}")
    print(f"Summary: {output_dir / 'summary_mitdb.json'}")
    return df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare MIT-BIH Arrhythmia dataset manifests and segments.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/mitdb", help="Directory containing MITDB WFDB files.")
    parser.add_argument("--output-dir", type=str, default="data/mitdb", help="Output directory for segments/manifests.")
    parser.add_argument("--channel", type=int, default=0, help="Signal channel index to use (0 or 1).")
    parser.add_argument("--window-size", type=int, default=500, help="Centered beat window length in samples.")
    parser.add_argument("--seed", type=int, default=42)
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
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download MITDB automatically via wfdb.dl_database if raw files are missing.",
    )
    parser.add_argument(
        "--ood-classes",
        type=str,
        default="Q",
        help="Comma-separated AAMI classes to mark as OOD (subset of N,S,V,F,Q).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    ood_classes = {c.strip() for c in args.ood_classes.split(",") if c.strip()}
    invalid = ood_classes - set(AAMI_CLASS_TO_ID.keys())
    if invalid:
        raise ValueError(f"Invalid OOD class(es): {sorted(invalid)}. Use subset of {sorted(AAMI_CLASS_TO_ID.keys())}.")

    cfg = MITDBConfig(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        channel=args.channel,
        window_size=args.window_size,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        ood_ratio=args.ood_ratio,
        stratified_group_split=args.stratified_group_split,
        download=args.download,
        ood_classes=ood_classes,
    )

    _extract_segments(cfg)


if __name__ == "__main__":
    main()
