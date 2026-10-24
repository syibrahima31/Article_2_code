"""Paper 2 (CNRIA 2026) — dump des sorties Dirichlet des 5 membres EDL.

Recharge les checkpoints edl_seed{42..46}.pt et sauvegarde, pour les splits
val / test / ood, les parametres alpha de chaque membre ainsi que les
identifiants d'enregistrement MIT-BIH de chaque segment.

Tout le reste de l'analyse reviewer (ECE, AUROC, risk-coverage, decomposition
aleatoire/epistemique, Delta U par enregistrement) se calcule ensuite hors ligne
depuis ce cache, sans reentrainement.

Les segments d'un split sont charges une seule fois en memoire puis reutilises
par les cinq membres, et chaque couple (split, seed) est mis en cache sur disque
des qu'il est calcule : le script peut donc etre interrompu et relance.

Usage:
    python scripts/paper2_reviewer_dump.py [--device mps|cpu|cuda]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import _fit_length, _load_signal, _zscore  # noqa: E402
from src.models.inceptiontime_strict import InceptionTimeEDL  # noqa: E402

CKPT_DIR = ROOT / "outputs/mitdb_inceptiontime_strict/inception_edl"
DATA_DIR = ROOT / "data/mitdb"
OUT_DIR = ROOT / "outputs/paper2_reviewer"
PART_DIR = OUT_DIR / "parts"
SEEDS = [42, 43, 44, 45, 46]
SPLITS = ["val", "test", "ood"]


def load_split(split: str) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Charge un split entier en memoire : (N, 500) float32, labels, records."""
    df = pd.read_csv(DATA_DIR / f"{split}_manifest.csv")
    sigs = np.empty((len(df), 500), dtype=np.float32)
    for i, rel in enumerate(df["signal_path"]):
        sigs[i] = _zscore(_fit_length(_load_signal(DATA_DIR / rel), 500))
    recs = np.array([re.match(r".*?(\d+)_", Path(p).name).group(1)
                     for p in df["signal_path"]])
    return torch.from_numpy(sigs), df["label"].to_numpy(np.int64), recs


def build_model(seed: int, device: str) -> InceptionTimeEDL:
    model = InceptionTimeEDL(input_length=500, num_classes=5,
                             bottleneck_size=32, evidence_cap=20.0)
    state = torch.load(CKPT_DIR / f"edl_seed{seed}.pt", map_location="cpu",
                       weights_only=False)
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def alphas_for(model: InceptionTimeEDL, x: torch.Tensor, device: str,
               batch: int = 256) -> np.ndarray:
    out = [model(x[i:i + batch].to(device))["alpha"].cpu().numpy()
           for i in range(0, len(x), batch)]
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PART_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        final = OUT_DIR / f"alphas_{split}.npz"
        if final.exists():
            print(f"[skip] {split} deja complet", flush=True)
            continue

        x, labels, recs = load_split(split)
        print(f"[{split}] {len(x)} segments charges", flush=True)

        for seed in SEEDS:
            part = PART_DIR / f"{split}_seed{seed}.npy"
            if part.exists():
                print(f"  [skip] {split} seed{seed}", flush=True)
                continue
            a = alphas_for(build_model(seed, args.device), x, args.device)
            np.save(part, a)
            print(f"  {split} seed{seed}: alpha {a.shape}", flush=True)

        np.savez_compressed(
            final,
            alphas=np.stack([np.load(PART_DIR / f"{split}_seed{s}.npy")
                             for s in SEEDS]),   # (5, N, K)
            labels=labels,
            records=recs,
            seeds=np.array(SEEDS),
        )
        print(f"[ok] {split} -> {final}", flush=True)

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
