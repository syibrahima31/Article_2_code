"""Article 4 — unified benchmark runner: backbone x uncertainty head x seed.

Every cell of the grid is trained with the same protocol (same loss schedule,
same imbalance handling, same early stopping, same excluded-class OOD probe), so
the only things that vary across cells are the backbone, the uncertainty head,
and the seed.

The runner is built for interrupted sessions: each cell writes its own
``metrics.json`` and is skipped on a later invocation, so a disconnected Colab
runtime is resumed by re-running the exact same command. ``--shard`` splits the
grid across several machines or sessions.

Examples
--------
    # full grid, GPU
    python -m scripts.run_benchmark_grid --config configs/mitdb_benchmark_unified.yaml --device cuda

    # one shard out of four (run the four in parallel sessions)
    python -m scripts.run_benchmark_grid --shard 1/4 --device cuda

    # quick end-to-end validation of the pipeline
    python -m scripts.run_benchmark_grid --smoke
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data_pipeline import DataConfig, build_dataloaders
from src.models.backbone_registry import BACKBONES
from src.training.experiments import ExperimentConfig, run_experiment
from src.utils.config import load_config
from src.utils.reproducibility import set_seed

METHODS = ["softmax", "mc_dropout", "deep_ensemble", "edl", "bnn", "hybrid"]


# --------------------------------------------------------------------------- #
# grid plumbing
# --------------------------------------------------------------------------- #
def iter_cells(grid: dict[str, Any]) -> Iterator[tuple[str, str, int]]:
    """Yield (backbone, method, seed), seed-major so that a partial run still
    covers the whole grid at fewer seeds rather than a few backbones at all
    seeds."""
    for seed in grid["seeds"]:
        for backbone in grid["backbones"]:
            for method in grid["methods"]:
                yield backbone, method, int(seed)


def cell_dir(root: Path, backbone: str, method: str, seed: int) -> Path:
    return root / backbone / method / f"seed{seed}"


def merged_training_cfg(cfg: dict[str, Any], backbone: str) -> dict[str, Any]:
    """Shared training block, plus any declared per-backbone override."""
    training = dict(cfg["training"])
    overrides = (cfg.get("grid", {}).get("backbone_overrides") or {}).get(backbone) or {}
    training.update(overrides)
    return training


def build_experiment_config(
    cfg: dict[str, Any],
    training: dict[str, Any],
    seed: int,
    device: str,
    out_dir: Path,
) -> ExperimentConfig:
    exp = cfg["experiments"]
    return ExperimentConfig(
        seed=seed,
        epochs=training["epochs"],
        lr=training["lr"],
        beta_max=training["beta_max"],
        beta_warmup_epochs=training["beta_warmup_epochs"],
        phase1_epochs=training["phase1_epochs"],
        early_stopping_patience=training["early_stopping_patience"],
        early_stopping_min_delta=training["early_stopping_min_delta"],
        min_epochs_before_early_stop=training.get("min_epochs_before_early_stop", 1),
        weight_decay=training.get("weight_decay", 0.0),
        max_grad_norm=training.get("max_grad_norm", 0.0),
        use_lr_scheduler=training.get("use_lr_scheduler", False),
        lr_scheduler_factor=training.get("lr_scheduler_factor", 0.5),
        lr_scheduler_patience=training.get("lr_scheduler_patience", 3),
        lr_scheduler_min_lr=training.get("lr_scheduler_min_lr", 1e-6),
        label_smoothing=training.get("label_smoothing", 0.0),
        use_focal_loss=training.get("use_focal_loss", False),
        focal_gamma=training.get("focal_gamma", 1.0),
        focal_alpha=training.get("focal_alpha", 0.0),
        use_class_weights=training.get("use_class_weights", True),
        class_weight_smoothing=training.get("class_weight_smoothing", 1.0),
        max_class_weight=training.get("max_class_weight", 5.0),
        cls_loss_weight_start=training.get("cls_loss_weight_start", 1.0),
        cls_loss_weight_end=training.get("cls_loss_weight_end", 1.0),
        edl_loss_weight_start=training.get("edl_loss_weight_start", 1.0),
        edl_loss_weight_end=training.get("edl_loss_weight_end", 1.0),
        edl_var_weight_start=training.get("edl_var_weight_start", 0.3),
        edl_var_weight_end=training.get("edl_var_weight_end", 1.0),
        edl_evidence_cap=training.get("edl_evidence_cap", 25.0),
        final_finetune_epochs=training.get("final_finetune_epochs", 0),
        final_finetune_lr_factor=training.get("final_finetune_lr_factor", 0.5),
        final_finetune_cls_boost=training.get("final_finetune_cls_boost", 1.0),
        device=device,
        num_classes=cfg["model"]["num_classes"],
        mc_passes=exp["mc_passes"],
        val_mc_passes=exp.get("val_mc_passes", 0),
        ensemble_size=exp["ensemble_size"],
        output_dir=str(out_dir),
        checkpoint_dir=str(out_dir / "checkpoints"),
    )


class LoaderCache:
    """Dataloaders depend only on (batch_size, seed); building them re-reads the
    manifests, so cache them across the ~30 cells that share a configuration."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self._cfg = cfg
        self._cache: dict[tuple[int, int], tuple[DataLoader, ...]] = {}

    def get(self, batch_size: int, seed: int) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
        key = (batch_size, seed)
        if key not in self._cache:
            data_cfg = DataConfig(
                input_length=self._cfg["model"]["input_length"],
                num_classes=self._cfg["model"]["num_classes"],
                train_samples=self._cfg["data"]["train_samples"],
                val_samples=self._cfg["data"]["val_samples"],
                test_samples=self._cfg["data"]["test_samples"],
                ood_samples=self._cfg["data"]["ood_samples"],
                batch_size=batch_size,
                dataset_type=self._cfg["data"]["dataset_type"],
                manifest_root=self._cfg["data"]["manifest_root"],
                train_manifest=self._cfg["data"]["train_manifest"],
                val_manifest=self._cfg["data"]["val_manifest"],
                test_manifest=self._cfg["data"]["test_manifest"],
                ood_manifest=self._cfg["data"]["ood_manifest"],
            )
            self._cache[key] = build_dataloaders(data_cfg, seed)
        return self._cache[key]  # type: ignore[return-value]


def per_class_f1(y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> dict[str, float]:
    f1 = f1_score(
        y_true,
        probs.argmax(axis=1),
        average=None,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    return {f"f1_class_{k}": float(v) for k, v in enumerate(f1)}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run_grid(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    grid = dict(cfg.get("grid") or {})

    grid.setdefault("backbones", list(BACKBONES))
    grid.setdefault("methods", METHODS)
    grid.setdefault("seeds", [cfg["seed"]])
    grid.setdefault("output_root", "outputs/benchmark_unified")

    if args.backbones:
        grid["backbones"] = args.backbones
    if args.methods:
        grid["methods"] = args.methods
    if args.seeds:
        grid["seeds"] = args.seeds

    unknown = set(grid["backbones"]) - set(BACKBONES)
    if unknown:
        raise SystemExit(f"Unknown backbones: {sorted(unknown)}. Available: {sorted(BACKBONES)}")
    unknown = set(grid["methods"]) - set(METHODS)
    if unknown:
        raise SystemExit(f"Unknown methods: {sorted(unknown)}. Available: {METHODS}")

    device = args.device or cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("[grid] cuda requested but unavailable -> cpu")
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        print("[grid] mps requested but unavailable -> cpu")
        device = "cpu"

    if args.smoke:
        # Enough to exercise every code path end to end, not to produce results.
        cfg["training"].update(
            epochs=2,
            min_epochs_before_early_stop=1,
            phase1_epochs=1,
            final_finetune_epochs=0,
        )
        cfg["experiments"].update(mc_passes=2, val_mc_passes=1, ensemble_size=2)
        cfg["data"].update(train_samples=512, val_samples=256, test_samples=256, ood_samples=256)
        cfg["data"]["dataset_type"] = cfg["data"].get("dataset_type", "manifest")
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs

    root = Path(args.output_root or grid["output_root"])
    root.mkdir(parents=True, exist_ok=True)

    cells = list(iter_cells(grid))
    if args.shard:
        index, total = (int(v) for v in args.shard.split("/"))
        if not 1 <= index <= total:
            raise SystemExit(f"--shard {args.shard} is out of range")
        cells = [c for i, c in enumerate(cells) if i % total == index - 1]

    pending = [c for c in cells if args.force or not (cell_dir(root, *c) / "metrics.json").exists()]

    print(f"[grid] device={device}  cells={len(cells)}  pending={len(pending)}  root={root}")
    if args.dry_run:
        for backbone, method, seed in pending:
            print(f"  todo  {backbone:<12} {method:<14} seed={seed}")
        return 0
    if args.limit:
        pending = pending[: args.limit]

    loaders = LoaderCache(cfg)
    failures: list[dict[str, str]] = []
    t_grid = time.time()

    for i, (backbone, method, seed) in enumerate(pending, start=1):
        out_dir = cell_dir(root, backbone, method, seed)
        out_dir.mkdir(parents=True, exist_ok=True)
        training = merged_training_cfg(cfg, backbone)

        tag = f"{backbone}/{method}/seed{seed}"
        print(f"\n[grid] ({i}/{len(pending)}) {tag}")
        t0 = time.time()

        try:
            set_seed(seed)
            train_loader, val_loader, test_loader, ood_loader = loaders.get(training["batch_size"], seed)

            model_cfg = dict(cfg["model"])
            model_cfg["backbone_type"] = backbone
            exp_cfg = build_experiment_config(cfg, training, seed, device, out_dir)

            metrics, payload = run_experiment(
                model_name=method,
                model_cfg=model_cfg,
                exp_cfg=exp_cfg,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                ood_loader=ood_loader,
            )
            metrics.update(per_class_f1(payload["y_test"], payload["p_test"], cfg["model"]["num_classes"]))

            record = {
                "backbone": backbone,
                "method": method,
                "seed": seed,
                "device": device,
                "runtime_s": round(time.time() - t0, 1),
                "torch": torch.__version__,
                "platform": platform.platform(),
                **{k: float(v) for k, v in metrics.items()},
            }
            with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
            with open(out_dir / "config_used.json", "w", encoding="utf-8") as f:
                json.dump({"model": model_cfg, "training": training, "experiment": asdict(exp_cfg)}, f, indent=2)

            if not args.no_save_preds:
                # Test/OOD probabilities are kept so any further metric (conformal
                # sets, identifiability diagnostics) can be recomputed without retraining.
                np.savez_compressed(
                    out_dir / "predictions.npz",
                    y_test=payload["y_test"],
                    p_test=payload["p_test"].astype(np.float32),
                    p_ood=payload["p_ood"].astype(np.float32),
                )
            if args.no_keep_checkpoints:
                for ckpt in (out_dir / "checkpoints").glob("*.pt"):
                    ckpt.unlink()

            print(
                f"[grid] {tag} done in {record['runtime_s']}s  "
                f"acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f} "
                f"ece={metrics['ece']:.4f} ood_auroc={metrics['ood_auroc']:.4f}"
            )

        except Exception as exc:  # one bad cell must not abort a 240-cell grid
            print(f"[grid] FAILED {tag}: {exc}")
            traceback.print_exc()
            failures.append({"cell": tag, "error": repr(exc)})
            with open(out_dir / "error.txt", "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())

    elapsed = time.time() - t_grid
    print(f"\n[grid] finished {len(pending)} cells in {elapsed / 60:.1f} min, {len(failures)} failure(s)")
    if failures:
        with open(root / "failures.json", "w", encoding="utf-8") as f:
            json.dump(failures, f, indent=2)
        for failure in failures:
            print(f"  FAILED {failure['cell']}: {failure['error']}")
    return 1 if failures else 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified benchmark grid (Article 4).")
    p.add_argument("--config", default="configs/mitdb_benchmark_unified.yaml")
    p.add_argument("--device", default=None, help="cpu | cuda | mps (defaults to the config)")
    p.add_argument("--backbones", nargs="+", default=None, help="subset of backbones")
    p.add_argument("--methods", nargs="+", default=None, help="subset of uncertainty heads")
    p.add_argument("--seeds", nargs="+", type=int, default=None, help="subset of seeds")
    p.add_argument("--output-root", default=None)
    p.add_argument("--shard", default=None, metavar="I/N", help="run shard I of N (1-indexed)")
    p.add_argument("--epochs", type=int, default=None, help="override the epoch budget")
    p.add_argument("--limit", type=int, default=None, help="stop after N cells (session budgeting)")
    p.add_argument("--force", action="store_true", help="recompute cells that already have metrics.json")
    p.add_argument("--dry-run", action="store_true", help="list the pending cells and exit")
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run to validate the pipeline")
    p.add_argument("--no-save-preds", action="store_true", help="do not store test/OOD probabilities")
    p.add_argument("--no-keep-checkpoints", action="store_true", help="delete weights after evaluating a cell")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_grid(parse_args()))
