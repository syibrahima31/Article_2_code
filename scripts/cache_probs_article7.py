"""Article 7 — cache per-segment predictive distributions for the held-out patients.

Runs the five conformal-EDL and five softmax checkpoints of `outputs/mitdb_conformal/` over the
union of the validation and test manifests (19 patients, none of them seen during
training) and over the OOD manifest, and stores the class probabilities together
with the patient identifier of every segment. All downstream conformal analysis
is pure NumPy on this cache, so the group protocol can be re-run without a GPU.

Output: outputs/article7/probs_<head>_seed<seed>.npz  and  segments_index.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import _fit_length, _load_signal, _zscore  # noqa: E402
from src.models.backbone_simplecnn import CNNEvidential, CNNSoftmax  # noqa: E402

DATA = ROOT / "data" / "mitdb"
CKPT = ROOT / "outputs/mitdb_conformal"
OUT = ROOT / "outputs" / "article7"
INPUT_LENGTH, HIDDEN, K, CAP = 500, 128, 5, 20.0
SEEDS = [42, 43, 44, 45, 46]
BATCH = 512


def load_pool() -> pd.DataFrame:
    frames = []
    for split in ["val", "test", "ood"]:
        df = pd.read_csv(DATA / f"{split}_manifest.csv")
        df["split"] = split
        frames.append(df)
    pool = pd.concat(frames, ignore_index=True)
    pool["record"] = pool["signal_path"].str.extract(r"segments/(\d+)_")[0]
    return pool


def load_signals(paths: list[str]) -> np.ndarray:
    X = np.empty((len(paths), INPUT_LENGTH), dtype=np.float32)
    for i, p in enumerate(paths):
        sig = _load_signal(DATA / p)
        X[i] = _zscore(_fit_length(sig, INPUT_LENGTH))
        if (i + 1) % 5000 == 0:
            print(f"  loaded {i + 1}/{len(paths)} segments", flush=True)
    return X


@torch.no_grad()
def infer(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    out = np.empty((len(X), K), dtype=np.float32)
    for s in range(0, len(X), BATCH):
        xb = torch.from_numpy(X[s:s + BATCH])
        out[s:s + BATCH] = model(xb)["probs"].numpy()
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pool = load_pool()
    print(f"{len(pool)} segments, {pool.record.nunique()} records "
          f"({pool.groupby('split').size().to_dict()})", flush=True)
    pool[["signal_path", "label", "split", "record"]].to_csv(
        OUT / "segments_index.csv", index=False)

    X = load_signals(pool["signal_path"].tolist())
    y = pool["label"].to_numpy(dtype=np.int64)

    for head in ["edl", "softmax"]:
        for seed in SEEDS:
            ckpt = CKPT / f"cnn_{head}_seed{seed}.pt"
            model = (CNNEvidential(INPUT_LENGTH, HIDDEN, K, CAP) if head == "edl"
                     else CNNSoftmax(INPUT_LENGTH, HIDDEN, K))
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            probs = infer(model, X)
            np.savez_compressed(OUT / f"probs_{head}_seed{seed}.npz",
                                probs=probs, labels=y,
                                record=pool["record"].to_numpy(),
                                split=pool["split"].to_numpy())
            acc = float((probs.argmax(1) == y)[pool.split != "ood"].mean())
            print(f"[{head} seed={seed}] cached — ID accuracy {acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
