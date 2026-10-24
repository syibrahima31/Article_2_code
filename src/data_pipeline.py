from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class DataConfig:
    input_length: int
    num_classes: int
    train_samples: int
    val_samples: int
    test_samples: int
    ood_samples: int
    batch_size: int
    dataset_type: str
    manifest_root: str
    train_manifest: str
    val_manifest: str
    test_manifest: str
    ood_manifest: str


class SyntheticECGDataset(Dataset):
    """Synthetic ECG-like signals for bootstrapping the training pipeline."""

    def __init__(self, num_samples: int, input_length: int, num_classes: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.x = []
        self.y = []
        t = np.linspace(0, 1, input_length)

        for _ in range(num_samples):
            label = int(rng.integers(0, num_classes))
            freq = 2.0 + label * 0.6
            waveform = np.sin(2 * np.pi * freq * t)
            waveform += 0.15 * np.sin(2 * np.pi * (freq * 2.5) * t)
            waveform += rng.normal(0.0, 0.08, size=input_length)
            waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-6)
            self.x.append(waveform.astype(np.float32))
            self.y.append(label)

        self.x = torch.tensor(np.array(self.x), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class SyntheticOODDataset(Dataset):
    """Out-of-distribution ECG-like patterns with stronger corruption and shifted dynamics."""

    def __init__(self, num_samples: int, input_length: int, num_classes: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.x = []
        self.y = []
        t = np.linspace(0, 1, input_length)

        for _ in range(num_samples):
            label = int(rng.integers(0, num_classes))
            freq = 8.0 + rng.uniform(-2.0, 2.0)
            waveform = np.sign(np.sin(2 * np.pi * freq * t))
            waveform += 0.5 * np.sin(2 * np.pi * (freq * 0.5) * t + rng.uniform(0, np.pi))
            waveform += rng.normal(0.0, 0.4, size=input_length)
            waveform = (waveform - waveform.mean()) / (waveform.std() + 1e-6)
            self.x.append(waveform.astype(np.float32))
            self.y.append(label)

        self.x = torch.tensor(np.array(self.x), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class ManifestECGDataset(Dataset):
    """Manifest-based ECG dataset for real data.

    Expected CSV columns:
    - signal_path: path to signal file (.npy, .csv, or .txt)
    - label: integer class id
    """

    def __init__(
        self,
        manifest_path: str | Path,
        input_length: int,
        max_samples: int = 0,
        seed: int = 0,
    ) -> None:
        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")

        df = pd.read_csv(manifest_path)
        required = {"signal_path", "label"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in {manifest_path}: {sorted(missing)}")

        if 0 < max_samples < len(df):
            # Class-stratified subsample, for fast pipeline checks only. Every
            # class keeps at least one segment so that class-weight estimation
            # and macro-F1 stay defined on the reduced set.
            df = _stratified_subsample(df, max_samples, seed)

        self.signal_paths = [str(p) for p in df["signal_path"].tolist()]
        self.labels = [int(y) for y in df["label"].tolist()]
        self.input_length = input_length
        self.base_dir = manifest_path.parent

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = Path(self.signal_paths[idx])
        if not path.is_absolute():
            path = self.base_dir / path

        signal = _load_signal(path)
        signal = _fit_length(signal, self.input_length)
        signal = _zscore(signal)

        x = torch.tensor(signal, dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def _stratified_subsample(df: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = {label: sub.index.to_numpy() for label, sub in df.groupby("label")}
    total = len(df)

    keep: list[np.ndarray] = []
    for label, idx in groups.items():
        quota = max(1, int(round(max_samples * len(idx) / total)))
        quota = min(quota, len(idx))
        keep.append(rng.choice(idx, size=quota, replace=False))

    selected = np.concatenate(keep)
    rng.shuffle(selected)
    return df.loc[selected].reset_index(drop=True)


def _load_signal(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        signal = np.load(path)
    elif suffix in {".csv", ".txt"}:
        signal = np.loadtxt(path, delimiter="," if suffix == ".csv" else None)
    else:
        raise ValueError(f"Unsupported signal extension: {path}")

    signal = np.asarray(signal).reshape(-1)
    return signal.astype(np.float32)


def _fit_length(signal: np.ndarray, input_length: int) -> np.ndarray:
    if signal.shape[0] == input_length:
        return signal
    x_old = np.linspace(0.0, 1.0, signal.shape[0])
    x_new = np.linspace(0.0, 1.0, input_length)
    return np.interp(x_new, x_old, signal).astype(np.float32)


def _zscore(signal: np.ndarray) -> np.ndarray:
    return (signal - signal.mean()) / (signal.std() + 1e-6)


def _build_synthetic_loaders(cfg: DataConfig, seed: int) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    train_ds = SyntheticECGDataset(cfg.train_samples, cfg.input_length, cfg.num_classes, seed)
    val_ds = SyntheticECGDataset(cfg.val_samples, cfg.input_length, cfg.num_classes, seed + 1)
    test_ds = SyntheticECGDataset(cfg.test_samples, cfg.input_length, cfg.num_classes, seed + 2)
    ood_ds = SyntheticOODDataset(cfg.ood_samples, cfg.input_length, cfg.num_classes, seed + 3)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, ood_loader


def _resolve_manifest(root: str, manifest: str) -> Path:
    p = Path(manifest)
    if p.is_absolute():
        return p
    return Path(root) / p


def _build_manifest_loaders(cfg: DataConfig, seed: int = 0) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    train_manifest = _resolve_manifest(cfg.manifest_root, cfg.train_manifest)
    val_manifest = _resolve_manifest(cfg.manifest_root, cfg.val_manifest)
    test_manifest = _resolve_manifest(cfg.manifest_root, cfg.test_manifest)
    ood_manifest = _resolve_manifest(cfg.manifest_root, cfg.ood_manifest)

    # *_samples = 0 (the default) keeps the full split; a positive value
    # subsamples it, which is only meant for fast pipeline checks.
    train_ds = ManifestECGDataset(train_manifest, cfg.input_length, cfg.train_samples, seed)
    val_ds = ManifestECGDataset(val_manifest, cfg.input_length, cfg.val_samples, seed + 1)
    test_ds = ManifestECGDataset(test_manifest, cfg.input_length, cfg.test_samples, seed + 2)
    ood_ds = ManifestECGDataset(ood_manifest, cfg.input_length, cfg.ood_samples, seed + 3)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, ood_loader


def build_dataloaders(cfg: DataConfig, seed: int) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    if cfg.dataset_type == "synthetic":
        return _build_synthetic_loaders(cfg, seed)
    if cfg.dataset_type == "manifest":
        return _build_manifest_loaders(cfg, seed)
    raise ValueError("dataset_type must be 'synthetic' or 'manifest'")
