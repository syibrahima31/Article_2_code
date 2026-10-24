"""Reviewer-requested complementary experiments for the CARI 2026 camera-ready.

This script produces the three artifacts asked for by the reviewers of
paper 1 (Hybrid Bayesian--Evidential ECG classification):

  1. ``loss-trace``  -- logs the per-epoch magnitude of every *weighted*
     loss component of the hybrid model (classification, evidential,
     evidential-legacy, and beta*KL). Answers Reviewer 1's request for an
     "analysis of loss magnitudes and their evolution during training" and
     shows empirically that no single term dominates (the KL term stays
     orders of magnitude below the data-fit terms). Saves a CSV and a PNG.

  2. ``ablation``    -- multi-seed component ablation (EDL-only vs BNN-only
     vs full Hybrid), reporting F1-macro and OOD-AUROC as mean +/- std.
     Strengthens Table "Ablation of Main Components" beyond a single seed.

  3. ``balanced``    -- trains the hybrid model under a class-balanced
     sampler (equalized per-class sampling, class weights disabled) and
     reports per-class F1 on the ID test set. Answers Reviewer 1's question
     of whether the minority-class drop is driven by data scarcity or by
     the modeling choice.

It reuses the exact training/loss code of ``src/training/experiments.py``,
so the numbers are consistent with the main paper pipeline.

Designed to run on GPU / Google Colab. Examples::

    python -m scripts.reviewer_experiments loss-trace \
        --config configs/mitdb_article.yaml --device cuda --epochs 40

    python -m scripts.reviewer_experiments ablation \
        --config configs/mitdb_article.yaml --device cuda --seeds 42 43 44

    python -m scripts.reviewer_experiments balanced \
        --config configs/mitdb_article.yaml --device cuda --epochs 40

All outputs are written under ``outputs/mitdb_article/reviewer/``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data_pipeline import DataConfig, build_dataloaders
from src.losses.hybrid_loss import HybridEDLBNNLoss
from src.training.experiments import (
    ExperimentConfig,
    _beta,
    _build_model,
    _classification_loss_from_probs,
    _compute_class_weights,
    _edl_loss,
    _linear_schedule,
    _predict_probs,
    run_experiment,
)
from src.utils.config import load_config
from src.utils.reproducibility import set_seed

OUT_ROOT = Path("outputs/mitdb_article/reviewer")


# --------------------------------------------------------------------------- #
# Config plumbing (mirrors src/main.py so behaviour matches the paper)         #
# --------------------------------------------------------------------------- #
def _resolve_device(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda requested but not available -> falling back to cpu")
        return "cpu"
    return requested


def build_loaders(cfg: dict, seed: int):
    data_cfg = DataConfig(
        input_length=cfg["model"]["input_length"],
        num_classes=cfg["model"]["num_classes"],
        train_samples=cfg["data"]["train_samples"],
        val_samples=cfg["data"]["val_samples"],
        test_samples=cfg["data"]["test_samples"],
        ood_samples=cfg["data"]["ood_samples"],
        batch_size=cfg["training"]["batch_size"],
        dataset_type=cfg["data"]["dataset_type"],
        manifest_root=cfg["data"]["manifest_root"],
        train_manifest=cfg["data"]["train_manifest"],
        val_manifest=cfg["data"]["val_manifest"],
        test_manifest=cfg["data"]["test_manifest"],
        ood_manifest=cfg["data"]["ood_manifest"],
    )
    return build_dataloaders(data_cfg, seed)


def build_exp_cfg(cfg: dict, seed: int, device: str, epochs: int | None) -> ExperimentConfig:
    t = cfg["training"]
    return ExperimentConfig(
        seed=seed,
        epochs=epochs if epochs is not None else t["epochs"],
        lr=t["lr"],
        beta_max=t["beta_max"],
        beta_warmup_epochs=t["beta_warmup_epochs"],
        phase1_epochs=t["phase1_epochs"],
        early_stopping_patience=t.get("early_stopping_patience", 12),
        early_stopping_min_delta=t.get("early_stopping_min_delta", 5e-4),
        min_epochs_before_early_stop=t.get("min_epochs_before_early_stop", 1),
        weight_decay=t.get("weight_decay", 0.0),
        max_grad_norm=t.get("max_grad_norm", 0.0),
        use_lr_scheduler=t.get("use_lr_scheduler", False),
        lr_scheduler_factor=t.get("lr_scheduler_factor", 0.5),
        lr_scheduler_patience=t.get("lr_scheduler_patience", 3),
        lr_scheduler_min_lr=t.get("lr_scheduler_min_lr", 1e-6),
        label_smoothing=t.get("label_smoothing", 0.0),
        use_focal_loss=t.get("use_focal_loss", False),
        focal_gamma=t.get("focal_gamma", 1.0),
        focal_alpha=t.get("focal_alpha", 0.0),
        use_class_weights=t.get("use_class_weights", True),
        class_weight_smoothing=t.get("class_weight_smoothing", 1.0),
        max_class_weight=t.get("max_class_weight", 5.0),
        cls_loss_weight_start=t.get("cls_loss_weight_start", 1.0),
        cls_loss_weight_end=t.get("cls_loss_weight_end", 1.0),
        edl_loss_weight_start=t.get("edl_loss_weight_start", 1.0),
        edl_loss_weight_end=t.get("edl_loss_weight_end", 1.0),
        edl_var_weight_start=t.get("edl_var_weight_start", 0.3),
        edl_var_weight_end=t.get("edl_var_weight_end", 1.0),
        edl_evidence_cap=t.get("edl_evidence_cap", 25.0),
        final_finetune_epochs=t.get("final_finetune_epochs", 0),
        final_finetune_lr_factor=t.get("final_finetune_lr_factor", 0.5),
        final_finetune_cls_boost=t.get("final_finetune_cls_boost", 1.0),
        device=device,
        num_classes=cfg["model"]["num_classes"],
        mc_passes=cfg["experiments"]["mc_passes"],
        ensemble_size=cfg["experiments"]["ensemble_size"],
        output_dir=str(OUT_ROOT),
        checkpoint_dir=str(OUT_ROOT / "checkpoints"),
    )


# --------------------------------------------------------------------------- #
# 1. Loss-component magnitude trace (hybrid model)                            #
# --------------------------------------------------------------------------- #
def experiment_loss_trace(cfg: dict, args) -> None:
    device = _resolve_device(args.device)
    set_seed(args.seed)
    train_loader, val_loader, _, _ = build_loaders(cfg, args.seed)
    exp_cfg = build_exp_cfg(cfg, args.seed, device, args.epochs)
    total_epochs = exp_cfg.epochs + exp_cfg.final_finetune_epochs

    model = _build_model("hybrid", cfg["model"], exp_cfg).to(device)
    optimizer = Adam(model.parameters(), lr=exp_cfg.lr, weight_decay=exp_cfg.weight_decay)
    hybrid_criterion = HybridEDLBNNLoss(num_classes=exp_cfg.num_classes)
    exp_cfg._class_weights_tensor = _compute_class_weights(train_loader, exp_cfg)

    rows: list[dict[str, float]] = []
    for epoch in range(exp_cfg.epochs):
        model.train()
        beta = _beta(epoch, exp_cfg)
        cls_w = _linear_schedule(epoch, total_epochs, exp_cfg.cls_loss_weight_start, exp_cfg.cls_loss_weight_end)
        edl_w = _linear_schedule(epoch, total_epochs, exp_cfg.edl_loss_weight_start, exp_cfg.edl_loss_weight_end)
        var_w = _linear_schedule(epoch, total_epochs, exp_cfg.edl_var_weight_start, exp_cfg.edl_var_weight_end)

        acc = {"cls": 0.0, "edl": 0.0, "edl_legacy": 0.0, "kl": 0.0, "total": 0.0}
        nb = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            cls = _classification_loss_from_probs(out["probs"], y, exp_cfg)
            edl = _edl_loss(
                out["alpha"], y, exp_cfg.num_classes, var_w,
                exp_cfg.edl_evidence_cap, exp_cfg._class_weights_tensor,
            )
            hybrid_total, parts = hybrid_criterion(out["alpha"], y, out["kl"], beta)
            loss = cls_w * cls + edl_w * edl + hybrid_total  # exactly _loss_for_model("hybrid")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if exp_cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), exp_cfg.max_grad_norm)
            optimizer.step()

            # weighted magnitudes (what the optimizer actually sees)
            acc["cls"] += cls_w * float(cls.detach())
            acc["edl"] += edl_w * float(edl.detach())
            acc["edl_legacy"] += float(parts["edl"])          # unweighted legacy EDL term
            acc["kl"] += beta * float(parts["kl"])            # weighted KL contribution
            acc["total"] += float(loss.detach())
            nb += 1

        row = {k: v / max(1, nb) for k, v in acc.items()}
        row.update({"epoch": epoch + 1, "beta": beta, "cls_w": cls_w, "edl_w": edl_w, "var_w": var_w})
        rows.append(row)
        print(
            f"epoch={epoch + 1:3d}/{exp_cfg.epochs} "
            f"cls={row['cls']:.4f} edl={row['edl']:.4f} "
            f"edl_legacy={row['edl_legacy']:.4f} beta*KL={row['kl']:.6f} "
            f"total={row['total']:.4f}"
        )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_ROOT / "loss_components.csv"
    fields = ["epoch", "cls", "edl", "edl_legacy", "kl", "total", "beta", "cls_w", "edl_w", "var_w"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    print(f"[saved] {csv_path}")

    _plot_loss_components(rows)


def _plot_loss_components(rows: list[dict[str, float]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable ({exc}); skipping figure.")
        return

    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(ep, [r["cls"] for r in rows], label=r"$\lambda_{cls}\,\mathcal{L}_{cls}$", lw=2)
    ax.plot(ep, [r["edl"] for r in rows], label=r"$\lambda_{edl}\,\mathcal{L}_{edl}$", lw=2)
    ax.plot(ep, [r["edl_legacy"] for r in rows], label=r"$\mathcal{L}_{edl}$ (legacy)", lw=1.5, ls="--")
    ax.plot(ep, [r["kl"] for r in rows], label=r"$\beta\,\mathrm{KL}$", lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted loss magnitude (log scale)")
    ax.set_title("Evolution of hybrid loss components")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    png = OUT_ROOT / "loss_components.png"
    fig.savefig(png, dpi=200)
    print(f"[saved] {png}")
    print(
        "\n>> Drop this PNG into papers/02_cari2026_hybrid/camera_ready/figures/ "
        "and uncomment the marked block in main.tex to include it."
    )


# --------------------------------------------------------------------------- #
# 2. Multi-seed component ablation                                            #
# --------------------------------------------------------------------------- #
def experiment_ablation(cfg: dict, args) -> None:
    device = _resolve_device(args.device)
    variants = ["edl", "bnn", "hybrid"]  # EDL-only, BNN-only, full Hybrid
    results: dict[str, dict[str, list[float]]] = {v: {"f1_macro": [], "ood_auroc": []} for v in variants}

    for seed in args.seeds:
        set_seed(seed)
        train_loader, val_loader, test_loader, ood_loader = build_loaders(cfg, seed)
        exp_cfg = build_exp_cfg(cfg, seed, device, args.epochs)
        for v in variants:
            print(f"\n=== ablation: variant={v} seed={seed} ===")
            metrics, _ = run_experiment(
                v, cfg["model"], exp_cfg, train_loader, val_loader, test_loader, ood_loader
            )
            results[v]["f1_macro"].append(float(metrics["f1_macro"]))
            results[v]["ood_auroc"].append(float(metrics.get("ood_auroc", np.nan)))

    print("\n" + "=" * 60)
    print(f"COMPONENT ABLATION  (mean +/- std over seeds {args.seeds})")
    print("=" * 60)
    print(f"{'Variant':<12}{'F1-macro':>18}{'OOD-AUROC':>18}")
    for v in variants:
        f1 = np.array(results[v]["f1_macro"])
        au = np.array(results[v]["ood_auroc"])
        print(f"{v:<12}{f1.mean():>10.4f}+/-{f1.std():.4f}{au.mean():>10.4f}+/-{au.std():.4f}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "ablation_multiseed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "f1_macro_mean", "f1_macro_std", "ood_auroc_mean", "ood_auroc_std", "seeds"])
        for v in variants:
            f1 = np.array(results[v]["f1_macro"])
            au = np.array(results[v]["ood_auroc"])
            w.writerow([v, f1.mean(), f1.std(), au.mean(), au.std(), " ".join(map(str, args.seeds))])
    print(f"[saved] {OUT_ROOT / 'ablation_multiseed.csv'}")


# --------------------------------------------------------------------------- #
# 3. Class-balanced setting                                                  #
# --------------------------------------------------------------------------- #
def _balanced_train_loader(train_loader: DataLoader, batch_size: int, seed: int) -> DataLoader:
    ds = train_loader.dataset
    labels = np.asarray(getattr(ds, "labels", getattr(ds, "y", None)))
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    labels = labels.astype(np.int64)
    counts = np.bincount(labels)
    # inverse-frequency sampling weight per sample -> ~uniform class draw
    per_class_w = 1.0 / np.clip(counts, 1, None)
    sample_w = per_class_w[labels]
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=g,
    )
    return DataLoader(ds, batch_size=batch_size, sampler=sampler)


def experiment_balanced(cfg: dict, args) -> None:
    device = _resolve_device(args.device)
    from sklearn.metrics import f1_score

    set_seed(args.seed)
    train_loader, val_loader, test_loader, ood_loader = build_loaders(cfg, args.seed)
    balanced_loader = _balanced_train_loader(train_loader, cfg["training"]["batch_size"], args.seed)

    exp_cfg = build_exp_cfg(cfg, args.seed, device, args.epochs)
    # Isolate the resampling effect: disable inverse-frequency class weighting.
    exp_cfg.use_class_weights = False

    model = _build_model("hybrid", cfg["model"], exp_cfg).to(device)
    optimizer = Adam(model.parameters(), lr=exp_cfg.lr, weight_decay=exp_cfg.weight_decay)
    hybrid_criterion = HybridEDLBNNLoss(num_classes=exp_cfg.num_classes)
    exp_cfg._class_weights_tensor = None
    total_epochs = exp_cfg.epochs + exp_cfg.final_finetune_epochs

    from src.training.experiments import _loss_for_model

    for epoch in range(exp_cfg.epochs):
        model.train()
        beta = _beta(epoch, exp_cfg)
        for x, y in balanced_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = _loss_for_model(
                "hybrid", out, y, exp_cfg, beta, hybrid_criterion,
                epoch=epoch, total_epochs=total_epochs, cls_boost=1.0,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if exp_cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), exp_cfg.max_grad_norm)
            optimizer.step()
        if (epoch + 1) % 5 == 0 or epoch == exp_cfg.epochs - 1:
            print(f"[balanced] epoch={epoch + 1}/{exp_cfg.epochs} done")

    y_true, probs = _predict_probs(model, test_loader, "hybrid", device, exp_cfg.mc_passes)
    y_pred = probs.argmax(axis=1)
    per_class = f1_score(y_true, y_pred, average=None, labels=list(range(exp_cfg.num_classes)), zero_division=0)
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    names = ["N", "S", "V", "F", "Q"][: exp_cfg.num_classes]
    print("\n" + "=" * 44)
    print("CLASS-BALANCED HYBRID  --  per-class F1 (ID test)")
    print("=" * 44)
    for n, f in zip(names, per_class):
        print(f"  {n}: {f:.4f}")
    print(f"  F1-macro: {macro:.4f}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "balanced_per_class_f1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "f1"])
        for n, val in zip(names, per_class):
            w.writerow([n, float(val)])
        w.writerow(["macro", float(macro)])
    print(f"[saved] {OUT_ROOT / 'balanced_per_class_f1.csv'}")


# --------------------------------------------------------------------------- #
# CLI                                                                        #
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Reviewer-requested complementary experiments.")
    sub = p.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/mitdb_article.yaml")
    common.add_argument("--device", default="cuda")
    common.add_argument("--epochs", type=int, default=None, help="override number of epochs")

    p_trace = sub.add_parser("loss-trace", parents=[common])
    p_trace.add_argument("--seed", type=int, default=42)

    p_abl = sub.add_parser("ablation", parents=[common])
    p_abl.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])

    p_bal = sub.add_parser("balanced", parents=[common])
    p_bal.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    cfg = load_config(Path(args.config))

    if args.cmd == "loss-trace":
        experiment_loss_trace(cfg, args)
    elif args.cmd == "ablation":
        experiment_ablation(cfg, args)
    elif args.cmd == "balanced":
        experiment_balanced(cfg, args)


if __name__ == "__main__":
    main()
