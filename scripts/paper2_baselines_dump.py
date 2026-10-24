"""Paper 2 (CNRIA 2026) — dump des sorties des baselines controlees.

Pendant de scripts/paper2_reviewer_dump.py pour les deux baselines demandees
par le meta-relecteur du round 2 : meme backbone InceptionTime, meme split,
meme recette d'optimisation que le run EDL de l'article, seule la tete change.

  --run softmax     InceptionTimeStrict (dropout 0) + entropie croisee
  --run mc_dropout  InceptionTimeStrict (dropout 0.25), T passes stochastiques

Pour chaque split (val / test / ood) et chaque seed, on stocke les statistiques
suffisantes pour rejouer hors ligne toutes les comparaisons demandees :

  probs             (M, N, K)  probabilites predictives moyennes
  expected_entropy  (M, N)     E_t H[p_t] ; pour softmax = H[p] (T=1)
  logits            (M, N, K)  passe deterministe (dropout desactive)
                               -> score d'energie -logsumexp(logits)
  labels, records, seeds

De la : MSP (1 - max prob), entropie predictive totale, information mutuelle
(entropie totale - expected_entropy, nulle pour le softmax deterministe),
score d'energie, ECE / Brier / NLL, AUROC OOD, risk-coverage.

Chaque couple (split, seed) est mis en cache sur disque des qu'il est calcule :
le script peut etre interrompu et relance, ce qui compte sur Colab.

Usage:
    python scripts/paper2_baselines_dump.py --run softmax
    python scripts/paper2_baselines_dump.py --run mc_dropout --mc-passes 20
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
from src.models.inceptiontime_strict import InceptionTimeStrict  # noqa: E402

DATA_DIR = ROOT / "data/mitdb"
SEEDS = [42, 43, 44, 45, 46]
SPLITS = ["val", "test", "ood"]
EPS = 1e-12

RUNS = {
    # nom       : (repertoire des checkpoints,             dropout, passes par defaut)
    "softmax":    ("outputs/paper2_baselines/softmax",     0.0,  1),
    "mc_dropout": ("outputs/paper2_baselines/mc_dropout",  0.25, 20),
}


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_split(split: str) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Charge un split entier en memoire : (N, 500) float32, labels, records."""
    df = pd.read_csv(DATA_DIR / f"{split}_manifest.csv")
    sigs = np.empty((len(df), 500), dtype=np.float32)
    for i, rel in enumerate(df["signal_path"]):
        sigs[i] = _zscore(_fit_length(_load_signal(DATA_DIR / rel), 500))
    recs = np.array([re.match(r".*?(\d+)_", Path(p).name).group(1)
                     for p in df["signal_path"]])
    return torch.from_numpy(sigs), df["label"].to_numpy(np.int64), recs


def build_model(ckpt_dir: Path, seed: int, dropout: float,
                device: str) -> InceptionTimeStrict:
    """Recharge un membre. Le checkpoint est nomme par le script d'entrainement
    `{model_type}_seed{seed}.pt`, model_type valant "standard" pour les deux
    baselines (seul le dropout du config les distingue)."""
    model = InceptionTimeStrict(input_length=500, num_classes=5,
                                bottleneck_size=32, dropout=dropout)
    path = ckpt_dir / f"standard_seed{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"checkpoint absent : {path}\n"
            "Lancer d'abord l'entrainement (voir notebooks/colab_paper2_baselines.ipynb).")
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    model.load_state_dict(state)
    return model.to(device).eval()


def _enable_dropout(model: torch.nn.Module) -> None:
    """MC-Dropout : les couches Dropout restent en mode train a l'inference,
    le reste du reseau (BatchNorm compris) reste en eval."""
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


@torch.no_grad()
def forward_member(model: InceptionTimeStrict, x: torch.Tensor, device: str,
                   passes: int, batch: int = 256) -> dict[str, np.ndarray]:
    """Retourne probs moyennes, E_t H[p_t] et logits deterministes."""
    probs_sum, ent_sum, logits_det = [], [], []

    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(device)

        # passe deterministe : dropout desactive (modele en eval)
        model.eval()
        logits_det.append(model(xb).float().cpu().numpy())

        if passes > 1:
            _enable_dropout(model)
        p_acc = torch.zeros(len(xb), 5, device=device, dtype=torch.float64)
        h_acc = torch.zeros(len(xb), device=device, dtype=torch.float64)
        for _ in range(passes):
            p = torch.softmax(model(xb).double(), dim=-1)
            p_acc += p
            h_acc += -(p * torch.log(p.clamp_min(EPS))).sum(-1)
        model.eval()

        probs_sum.append((p_acc / passes).cpu().numpy())
        ent_sum.append((h_acc / passes).cpu().numpy())

    return {
        "probs": np.concatenate(probs_sum).astype(np.float32),
        "expected_entropy": np.concatenate(ent_sum).astype(np.float32),
        "logits": np.concatenate(logits_det).astype(np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", choices=sorted(RUNS), required=True)
    ap.add_argument("--device", default="auto",
                    help="auto (defaut) | cuda | mps | cpu")
    ap.add_argument("--mc-passes", type=int, default=None,
                    help="passes stochastiques (defaut : 1 softmax, 20 mc_dropout)")
    ap.add_argument("--ckpt-dir", type=Path, default=None,
                    help="repertoire des checkpoints (defaut : celui du run)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="repertoire de sortie (defaut : outputs/paper2_baselines/<run>)")
    args = ap.parse_args()

    ckpt_default, dropout, passes_default = RUNS[args.run]
    ckpt_dir = args.ckpt_dir or ROOT / ckpt_default
    out_dir = args.out_dir or ROOT / ckpt_default
    passes = args.mc_passes or passes_default
    device = pick_device(args.device)

    part_dir = out_dir / "parts"
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run] {args.run} | device={device} | dropout={dropout} | passes={passes}",
          flush=True)

    for split in SPLITS:
        final = out_dir / f"probs_{split}.npz"
        if final.exists():
            print(f"[skip] {split} deja complet", flush=True)
            continue

        x, labels, recs = load_split(split)
        print(f"[{split}] {len(x)} segments charges", flush=True)

        for seed in SEEDS:
            part = part_dir / f"{split}_seed{seed}.npz"
            if part.exists():
                print(f"  [skip] {split} seed{seed}", flush=True)
                continue
            # graine fixee : les passes MC sont reproductibles d'un run a l'autre
            torch.manual_seed(seed)
            model = build_model(ckpt_dir, seed, dropout, device)
            o = forward_member(model, x, device, passes)
            np.savez_compressed(part, **o)
            print(f"  {split} seed{seed}: probs {o['probs'].shape}", flush=True)

        parts = [np.load(part_dir / f"{split}_seed{s}.npz") for s in SEEDS]
        np.savez_compressed(
            final,
            probs=np.stack([p["probs"] for p in parts]),                       # (5,N,K)
            expected_entropy=np.stack([p["expected_entropy"] for p in parts]),  # (5,N)
            logits=np.stack([p["logits"] for p in parts]),                      # (5,N,K)
            labels=labels,
            records=recs,
            seeds=np.array(SEEDS),
            mc_passes=np.array(passes),
        )
        print(f"[ok] {split} -> {final}", flush=True)

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
