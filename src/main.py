from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.data_pipeline import DataConfig, build_dataloaders
from src.training.experiments import ExperimentConfig, run_all_experiments
from src.utils.config import load_config
from src.utils.reproducibility import set_seed


def run(config_path: str = "configs/default.yaml") -> None:
    cfg = load_config(Path(config_path))
    set_seed(cfg["seed"])

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        # repli vers le GPU Apple quand il est disponible : les baselines
        # controlees du round 2 CNRIA tournent ainsi en local, sans Colab
        if torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"[device] {device}")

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
    train_loader, val_loader, test_loader, ood_loader = build_dataloaders(data_cfg, cfg["seed"])

    exp_cfg = ExperimentConfig(
        seed=cfg["seed"],
        epochs=cfg["training"]["epochs"],
        lr=cfg["training"]["lr"],
        beta_max=cfg["training"]["beta_max"],
        beta_warmup_epochs=cfg["training"]["beta_warmup_epochs"],
        phase1_epochs=cfg["training"]["phase1_epochs"],
        early_stopping_patience=cfg["training"]["early_stopping_patience"],
        early_stopping_min_delta=cfg["training"]["early_stopping_min_delta"],
        min_epochs_before_early_stop=cfg["training"].get("min_epochs_before_early_stop", 1),
        weight_decay=cfg["training"].get("weight_decay", 0.0),
        max_grad_norm=cfg["training"].get("max_grad_norm", 0.0),
        use_lr_scheduler=cfg["training"].get("use_lr_scheduler", False),
        lr_scheduler_factor=cfg["training"].get("lr_scheduler_factor", 0.5),
        lr_scheduler_patience=cfg["training"].get("lr_scheduler_patience", 3),
        lr_scheduler_min_lr=cfg["training"].get("lr_scheduler_min_lr", 1e-6),
        label_smoothing=cfg["training"].get("label_smoothing", 0.0),
        use_focal_loss=cfg["training"].get("use_focal_loss", False),
        focal_gamma=cfg["training"].get("focal_gamma", 1.0),
        focal_alpha=cfg["training"].get("focal_alpha", 0.0),
        use_class_weights=cfg["training"].get("use_class_weights", True),
        class_weight_smoothing=cfg["training"].get("class_weight_smoothing", 1.0),
        max_class_weight=cfg["training"].get("max_class_weight", 5.0),
        cls_loss_weight_start=cfg["training"].get("cls_loss_weight_start", 1.0),
        cls_loss_weight_end=cfg["training"].get("cls_loss_weight_end", 1.0),
        edl_loss_weight_start=cfg["training"].get("edl_loss_weight_start", 1.0),
        edl_loss_weight_end=cfg["training"].get("edl_loss_weight_end", 1.0),
        edl_var_weight_start=cfg["training"].get("edl_var_weight_start", 0.3),
        edl_var_weight_end=cfg["training"].get("edl_var_weight_end", 1.0),
        edl_evidence_cap=cfg["training"].get("edl_evidence_cap", 25.0),
        final_finetune_epochs=cfg["training"].get("final_finetune_epochs", 0),
        final_finetune_lr_factor=cfg["training"].get("final_finetune_lr_factor", 0.5),
        final_finetune_cls_boost=cfg["training"].get("final_finetune_cls_boost", 1.0),
        device=device,
        num_classes=cfg["model"]["num_classes"],
        mc_passes=cfg["experiments"]["mc_passes"],
        val_mc_passes=cfg["experiments"].get("val_mc_passes", 0),
        ensemble_size=cfg["experiments"]["ensemble_size"],
        output_dir=cfg["experiments"]["output_dir"],
        checkpoint_dir=cfg["experiments"]["checkpoint_dir"],
    )

    summary = run_all_experiments(
        experiment_names=cfg["experiments"]["names"],
        model_cfg=cfg["model"],
        exp_cfg=exp_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        ood_loader=ood_loader,
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ECG Hybrid UQ experiments.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config file.")
    args = parser.parse_args()
    run(args.config)
