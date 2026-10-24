from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.evaluation.metrics import aggregate_classification_metrics
from src.evaluation.plots import (
    save_confidence_by_correctness,
    save_confidence_error_scatter,
    save_confusion_matrix,
    save_entropy_id_vs_ood,
    save_ood_roc,
    save_reliability_diagram,
    save_risk_coverage,
)
from src.losses.hybrid_loss import HybridEDLBNNLoss
from src.models import BNNOnlyModel, DeterministicSoftmaxModel, EDLOnlyModel, HybridBNNEDLModel, MCDropoutModel
from src.uq.metrics import aurc, error_detection_auroc, ood_detection_metrics, selective_accuracy


@dataclass
class ExperimentConfig:
    seed: int
    epochs: int
    lr: float
    beta_max: float
    beta_warmup_epochs: int
    phase1_epochs: int
    early_stopping_patience: int
    early_stopping_min_delta: float
    min_epochs_before_early_stop: int
    weight_decay: float
    max_grad_norm: float
    use_lr_scheduler: bool
    lr_scheduler_factor: float
    lr_scheduler_patience: int
    lr_scheduler_min_lr: float
    label_smoothing: float
    use_focal_loss: bool
    focal_gamma: float
    focal_alpha: float
    use_class_weights: bool
    class_weight_smoothing: float
    max_class_weight: float
    cls_loss_weight_start: float
    cls_loss_weight_end: float
    edl_loss_weight_start: float
    edl_loss_weight_end: float
    edl_var_weight_start: float
    edl_var_weight_end: float
    edl_evidence_cap: float
    final_finetune_epochs: int
    final_finetune_lr_factor: float
    final_finetune_cls_boost: float
    device: str
    num_classes: int
    mc_passes: int
    ensemble_size: int
    output_dir: str
    checkpoint_dir: str
    # Validation runs every epoch and only feeds model selection / early
    # stopping, so it does not need the full test-time MC budget. 0 means
    # "same as mc_passes" (legacy behaviour).
    val_mc_passes: int = 0

    @property
    def effective_val_mc_passes(self) -> int:
        return self.val_mc_passes if self.val_mc_passes > 0 else self.mc_passes


@dataclass
class EarlyStopState:
    best_score: float
    stale_epochs: int


def _beta(epoch: int, cfg: ExperimentConfig) -> float:
    if epoch < cfg.phase1_epochs:
        return 0.0
    warm_epoch = max(0, epoch - cfg.phase1_epochs + 1)
    return min(cfg.beta_max, cfg.beta_max * warm_epoch / max(1, cfg.beta_warmup_epochs))


def _linear_schedule(epoch: int, total_epochs: int, start: float, end: float) -> float:
    if total_epochs <= 1:
        return end
    t = min(1.0, max(0.0, epoch / (total_epochs - 1)))
    return float(start + (end - start) * t)


def _soft_ce_from_probs(probs: torch.Tensor, targets: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    smoothing = min(max(float(smoothing), 0.0), 0.99)
    y = torch.nn.functional.one_hot(targets, num_classes=num_classes).float()
    if smoothing > 0:
        y = y * (1.0 - smoothing) + smoothing / num_classes
    return -(y * torch.log(probs + 1e-8)).sum(dim=1).mean()


def _classification_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    class_weights = getattr(cfg, "_class_weights_tensor", None)
    if cfg.use_focal_loss:
        ce = torch.nn.functional.cross_entropy(logits, targets, reduction="none", weight=class_weights)
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** cfg.focal_gamma) * ce
        if cfg.focal_alpha > 0:
            focal = cfg.focal_alpha * focal
        return focal.mean()

    return torch.nn.functional.cross_entropy(
        logits,
        targets,
        label_smoothing=cfg.label_smoothing,
        weight=class_weights,
    )


def _classification_loss_from_probs(probs: torch.Tensor, targets: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    class_weights = getattr(cfg, "_class_weights_tensor", None)
    if cfg.use_focal_loss:
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        ce = -torch.log(pt)
        focal = ((1.0 - pt) ** cfg.focal_gamma) * ce
        if class_weights is not None:
            focal = focal * class_weights[targets]
        if cfg.focal_alpha > 0:
            focal = cfg.focal_alpha * focal
        return focal.mean()

    smoothing = min(max(float(cfg.label_smoothing), 0.0), 0.99)
    y = torch.nn.functional.one_hot(targets, num_classes=cfg.num_classes).float()
    if smoothing > 0:
        y = y * (1.0 - smoothing) + smoothing / cfg.num_classes
    per_sample = -(y * torch.log(probs + 1e-8)).sum(dim=1)
    if class_weights is not None:
        per_sample = per_sample * class_weights[targets]
    return per_sample.mean()


def _edl_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    var_weight: float,
    evidence_cap: float,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if evidence_cap > 0:
        alpha = torch.clamp(alpha, max=evidence_cap + 1.0)

    y = torch.nn.functional.one_hot(targets, num_classes=num_classes).float()
    s = alpha.sum(dim=1, keepdim=True)
    probs = alpha / s
    err = ((y - probs) ** 2).sum(dim=1)
    var = (alpha * (s - alpha) / (s * s * (s + 1.0))).sum(dim=1)
    per_sample = err + var_weight * var
    if class_weights is not None:
        per_sample = per_sample * class_weights[targets]
    return per_sample.mean()


def _extract_dataset_labels(loader: DataLoader) -> np.ndarray:
    ds = loader.dataset
    if hasattr(ds, "labels"):
        return np.asarray(getattr(ds, "labels"), dtype=np.int64)
    if hasattr(ds, "y"):
        y = getattr(ds, "y")
        if isinstance(y, torch.Tensor):
            return y.detach().cpu().numpy().astype(np.int64)
        return np.asarray(y, dtype=np.int64)
    raise ValueError("Unable to extract labels from dataset for class-weight estimation.")


def _compute_class_weights(loader: DataLoader, cfg: ExperimentConfig) -> torch.Tensor | None:
    if not cfg.use_class_weights:
        return None
    labels = _extract_dataset_labels(loader)
    counts = np.bincount(labels, minlength=cfg.num_classes).astype(np.float64)
    counts = counts + cfg.class_weight_smoothing
    inv = counts.sum() / (counts * max(1, cfg.num_classes))
    inv = np.clip(inv, 0.0, cfg.max_class_weight)
    inv = inv / max(1e-8, inv.mean())
    return torch.tensor(inv, dtype=torch.float32, device=cfg.device)


def _build_model(name: str, model_cfg: dict[str, int | float], cfg: ExperimentConfig) -> torch.nn.Module:
    # The backbone is shared by every uncertainty head: this is what makes the
    # backbone x head grid a controlled comparison rather than a set of
    # independent models.
    backbone_type = str(model_cfg.get("backbone_type", "mlp"))

    if name in {"softmax", "deep_ensemble"}:
        return DeterministicSoftmaxModel(
            input_length=int(model_cfg["input_length"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_classes=int(model_cfg["num_classes"]),
            backbone_type=backbone_type,
        )
    if name == "mc_dropout":
        return MCDropoutModel(
            input_length=int(model_cfg["input_length"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_classes=int(model_cfg["num_classes"]),
            p=float(model_cfg.get("dropout", 0.2)),
            backbone_type=backbone_type,
        )
    if name == "edl":
        return EDLOnlyModel(
            input_length=int(model_cfg["input_length"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_classes=int(model_cfg["num_classes"]),
            evidence_cap=cfg.edl_evidence_cap if cfg.edl_evidence_cap > 0 else None,
            backbone_type=backbone_type,
        )
    if name == "bnn":
        return BNNOnlyModel(
            input_length=int(model_cfg["input_length"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            num_classes=int(model_cfg["num_classes"]),
            backbone_type=backbone_type,
        )
    if name == "hybrid":
        return HybridBNNEDLModel(
            input_length=int(model_cfg["input_length"]),
            hidden_dim=int(model_cfg["hidden_dim"]),
            bayes_hidden_dim=int(model_cfg["bayes_hidden_dim"]),
            num_classes=int(model_cfg["num_classes"]),
            evidence_cap=cfg.edl_evidence_cap if cfg.edl_evidence_cap > 0 else None,
            backbone_type=backbone_type,
        )
    raise ValueError(f"Unknown model name: {name}")


def _loss_for_model(
    model_name: str,
    out: dict[str, torch.Tensor],
    targets: torch.Tensor,
    cfg: ExperimentConfig,
    beta: float,
    hybrid_criterion: HybridEDLBNNLoss,
    epoch: int,
    total_epochs: int,
    cls_boost: float = 1.0,
) -> torch.Tensor:
    cls_w = cls_boost * _linear_schedule(epoch, total_epochs, cfg.cls_loss_weight_start, cfg.cls_loss_weight_end)
    edl_w = _linear_schedule(epoch, total_epochs, cfg.edl_loss_weight_start, cfg.edl_loss_weight_end)
    var_w = _linear_schedule(epoch, total_epochs, cfg.edl_var_weight_start, cfg.edl_var_weight_end)
    class_weights = getattr(cfg, "_class_weights_tensor", None)

    if model_name in {"softmax", "mc_dropout", "deep_ensemble"}:
        cls = _classification_loss_from_logits(out["logits"], targets, cfg)
        return cls_w * cls

    if model_name == "edl":
        cls = _classification_loss_from_probs(out["probs"], targets, cfg)
        edl = _edl_loss(out["alpha"], targets, cfg.num_classes, var_w, cfg.edl_evidence_cap, class_weights)
        return cls_w * cls + edl_w * edl

    if model_name == "bnn":
        cls = _classification_loss_from_logits(out["logits"], targets, cfg)
        return cls_w * cls + beta * out["kl"]

    if model_name == "hybrid":
        cls = _classification_loss_from_probs(out["probs"], targets, cfg)
        # Keep legacy term as anchor and add explicit CE to boost discrimination.
        hybrid_total, _ = hybrid_criterion(out["alpha"], targets, out["kl"], beta)
        edl = _edl_loss(out["alpha"], targets, cfg.num_classes, var_w, cfg.edl_evidence_cap, class_weights)
        return cls_w * cls + edl_w * edl + hybrid_total

    raise ValueError(f"Unknown model for loss: {model_name}")


@torch.no_grad()
def _predict_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    model_name: str,
    device: str,
    mc_passes: int,
) -> tuple[np.ndarray, np.ndarray]:
    ys = []
    all_probs = []

    if model_name == "mc_dropout":
        model.train()
    else:
        model.eval()

    for x, y in loader:
        x = x.to(device)
        ys.append(y.numpy())

        if model_name in {"mc_dropout", "bnn", "hybrid"}:
            probs_mc = []
            for _ in range(mc_passes):
                out = model(x)
                probs_mc.append(out["probs"].unsqueeze(0))
            probs = torch.cat(probs_mc, dim=0).mean(dim=0)
        else:
            out = model(x)
            probs = out["probs"]

        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(ys)
    probs = np.concatenate(all_probs)
    return y_true, probs


@torch.no_grad()
def _predict_probs_ensemble(
    models: list[torch.nn.Module],
    loader: DataLoader,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    ys = []
    all_probs = []

    for model in models:
        model.eval()

    for x, y in loader:
        x = x.to(device)
        ys.append(y.numpy())

        member_probs = []
        for model in models:
            out = model(x)
            member_probs.append(out["probs"].unsqueeze(0))
        probs = torch.cat(member_probs, dim=0).mean(dim=0)
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(ys)
    probs = np.concatenate(all_probs)
    return y_true, probs


def _final_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    ood_probs: np.ndarray,
    num_classes: int,
) -> dict[str, float]:
    metrics = aggregate_classification_metrics(y_true, probs, num_classes)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.int32)

    metrics["aurc"] = aurc(confidence, correct)
    metrics["selective_accuracy"] = selective_accuracy(confidence, correct, coverage_target=0.8)
    metrics["error_detection_auroc"] = error_detection_auroc(confidence, correct)

    ood_confidence = ood_probs.max(axis=1)
    metrics.update(ood_detection_metrics(confidence, ood_confidence))
    return metrics


def _fit_single_model(
    model_name: str,
    model: torch.nn.Module,
    optimizer: Adam,
    hybrid_criterion: HybridEDLBNNLoss,
    cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    checkpoint_path: Path,
    log_prefix: str,
) -> torch.nn.Module:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    stop_state = EarlyStopState(best_score=-float("inf"), stale_epochs=0)
    scheduler = None
    if cfg.use_lr_scheduler:
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=cfg.lr_scheduler_factor,
            patience=cfg.lr_scheduler_patience,
            min_lr=cfg.lr_scheduler_min_lr,
        )
    cfg._class_weights_tensor = _compute_class_weights(train_loader, cfg)

    total_epochs = cfg.epochs + cfg.final_finetune_epochs

    for epoch in range(cfg.epochs):
        model.train()
        beta = _beta(epoch, cfg)
        running = 0.0

        for x, y in train_loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            out = model(x)
            loss = _loss_for_model(
                model_name,
                out,
                y,
                cfg,
                beta,
                hybrid_criterion,
                epoch=epoch,
                total_epochs=total_epochs,
                cls_boost=1.0,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            running += float(loss.detach())

        y_val, p_val = _predict_probs(model, val_loader, model_name, cfg.device, cfg.effective_val_mc_passes)
        val_metrics = aggregate_classification_metrics(y_val, p_val, cfg.num_classes)
        val_score = val_metrics["f1_macro"]

        avg_loss = running / max(1, len(train_loader))
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"[{log_prefix}] epoch={epoch + 1}/{cfg.epochs} "
            f"loss={avg_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_score:.4f} lr={lr:.6g}"
        )

        if scheduler is not None:
            scheduler.step(val_score)

        if val_score > (stop_state.best_score + cfg.early_stopping_min_delta):
            stop_state.best_score = val_score
            stop_state.stale_epochs = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stop_state.stale_epochs += 1

        if (
            cfg.early_stopping_patience > 0
            and (epoch + 1) >= cfg.min_epochs_before_early_stop
            and stop_state.stale_epochs >= cfg.early_stopping_patience
        ):
            print(f"[{log_prefix}] early stopping at epoch {epoch + 1}")
            break

    if cfg.final_finetune_epochs > 0:
        base_lr = optimizer.param_groups[0]["lr"]
        finetune_lr = base_lr * cfg.final_finetune_lr_factor
        for g in optimizer.param_groups:
            g["lr"] = finetune_lr

        for ft_epoch in range(cfg.final_finetune_epochs):
            model.train()
            beta = _beta(cfg.epochs - 1, cfg)
            running = 0.0
            global_epoch = cfg.epochs + ft_epoch

            for x, y in train_loader:
                x, y = x.to(cfg.device), y.to(cfg.device)
                out = model(x)
                loss = _loss_for_model(
                    model_name,
                    out,
                    y,
                    cfg,
                    beta,
                    hybrid_criterion,
                    epoch=global_epoch,
                    total_epochs=total_epochs,
                    cls_boost=cfg.final_finetune_cls_boost,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                running += float(loss.detach())

            y_val, p_val = _predict_probs(model, val_loader, model_name, cfg.device, cfg.effective_val_mc_passes)
            val_metrics = aggregate_classification_metrics(y_val, p_val, cfg.num_classes)
            val_score = val_metrics["f1_macro"]
            avg_loss = running / max(1, len(train_loader))
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[{log_prefix}:finetune] epoch={ft_epoch + 1}/{cfg.final_finetune_epochs} "
                f"loss={avg_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_score:.4f} lr={lr:.6g}"
            )

            if val_score > (stop_state.best_score + cfg.early_stopping_min_delta):
                stop_state.best_score = val_score
                torch.save(model.state_dict(), checkpoint_path)

    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=cfg.device))
    cfg._class_weights_tensor = None
    return model


def run_experiment(
    model_name: str,
    model_cfg: dict[str, int | float],
    exp_cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    ood_loader: DataLoader,
) -> tuple[dict[str, float], dict[str, Any]]:
    checkpoint_dir = Path(exp_cfg.checkpoint_dir)

    if model_name == "deep_ensemble":
        models: list[torch.nn.Module] = []
        for member in range(exp_cfg.ensemble_size):
            torch.manual_seed(exp_cfg.seed + member)
            model = _build_model("softmax", model_cfg, exp_cfg).to(exp_cfg.device)
            optimizer = Adam(model.parameters(), lr=exp_cfg.lr, weight_decay=exp_cfg.weight_decay)
            hybrid_criterion = HybridEDLBNNLoss(num_classes=exp_cfg.num_classes)

            ckpt = checkpoint_dir / f"deep_ensemble_member_{member + 1}.pt"
            model = _fit_single_model(
                model_name="softmax",
                model=model,
                optimizer=optimizer,
                hybrid_criterion=hybrid_criterion,
                cfg=exp_cfg,
                train_loader=train_loader,
                val_loader=val_loader,
                checkpoint_path=ckpt,
                log_prefix=f"deep_ensemble:{member + 1}/{exp_cfg.ensemble_size}",
            )
            models.append(model)

        y_test, p_test = _predict_probs_ensemble(models, test_loader, exp_cfg.device)
        _, p_ood = _predict_probs_ensemble(models, ood_loader, exp_cfg.device)
        metrics = _final_metrics(y_test, p_test, p_ood, exp_cfg.num_classes)
        payload = {
            "model": model_name,
            "y_test": y_test,
            "p_test": p_test,
            "p_ood": p_ood,
            "id_confidence": p_test.max(axis=1),
            "correct": (p_test.argmax(axis=1) == y_test).astype(np.int32),
            "ood_confidence": p_ood.max(axis=1),
        }
        return metrics, payload

    model = _build_model(model_name, model_cfg, exp_cfg).to(exp_cfg.device)
    optimizer = Adam(model.parameters(), lr=exp_cfg.lr, weight_decay=exp_cfg.weight_decay)
    hybrid_criterion = HybridEDLBNNLoss(num_classes=exp_cfg.num_classes)

    ckpt = checkpoint_dir / f"{model_name}.pt"
    model = _fit_single_model(
        model_name=model_name,
        model=model,
        optimizer=optimizer,
        hybrid_criterion=hybrid_criterion,
        cfg=exp_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoint_path=ckpt,
        log_prefix=model_name,
    )

    y_test, p_test = _predict_probs(model, test_loader, model_name, exp_cfg.device, exp_cfg.mc_passes)
    _, p_ood = _predict_probs(model, ood_loader, model_name, exp_cfg.device, exp_cfg.mc_passes)
    metrics = _final_metrics(y_test, p_test, p_ood, exp_cfg.num_classes)

    payload = {
        "model": model_name,
        "y_test": y_test,
        "p_test": p_test,
        "p_ood": p_ood,
        "id_confidence": p_test.max(axis=1),
        "correct": (p_test.argmax(axis=1) == y_test).astype(np.int32),
        "ood_confidence": p_ood.max(axis=1),
    }
    return metrics, payload


def _save_per_model_artifacts(output_dir: Path, model_name: str, payload: dict[str, Any]) -> None:
    suffix = model_name
    save_confusion_matrix(payload["y_test"], payload["p_test"], output_dir / f"confusion_matrix_{suffix}.png")
    save_reliability_diagram(payload["y_test"], payload["p_test"], output_dir / f"reliability_diagram_{suffix}.png")
    save_risk_coverage(payload["id_confidence"], payload["correct"], output_dir / f"risk_coverage_{suffix}.png")
    save_ood_roc(payload["id_confidence"], payload["ood_confidence"], output_dir / f"ood_roc_{suffix}.png")
    save_confidence_by_correctness(
        payload["id_confidence"],
        payload["correct"],
        output_dir / f"confidence_by_correctness_{suffix}.png",
    )
    save_entropy_id_vs_ood(payload["p_test"], payload["p_ood"], output_dir / f"entropy_id_vs_ood_{suffix}.png")
    save_confidence_error_scatter(
        payload["id_confidence"],
        payload["correct"],
        output_dir / f"confidence_error_scatter_{suffix}.png",
    )


def run_all_experiments(
    experiment_names: list[str],
    model_cfg: dict[str, int | float],
    exp_cfg: ExperimentConfig,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    ood_loader: DataLoader,
) -> pd.DataFrame:
    output_dir = Path(exp_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | str]] = []
    payloads: dict[str, dict[str, Any]] = {}

    for name in experiment_names:
        metrics, payload = run_experiment(name, model_cfg, exp_cfg, train_loader, val_loader, test_loader, ood_loader)
        payloads[name] = payload

        row: dict[str, float | str] = {"model": name}
        row.update(metrics)
        rows.append(row)

        report_path = output_dir / f"classification_report_{name}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        _save_per_model_artifacts(output_dir, name, payload)

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "summary_table.csv", index=False)

    artifact_model = "hybrid" if "hybrid" in payloads else experiment_names[0]
    chosen = payloads[artifact_model]
    chosen_metrics = next(row for row in rows if row["model"] == artifact_model)

    with open(output_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(chosen_metrics, f, indent=2)

    save_confusion_matrix(chosen["y_test"], chosen["p_test"], output_dir / "confusion_matrix.png")
    save_reliability_diagram(chosen["y_test"], chosen["p_test"], output_dir / "reliability_diagram.png")
    save_risk_coverage(chosen["id_confidence"], chosen["correct"], output_dir / "risk_coverage.png")
    save_ood_roc(chosen["id_confidence"], chosen["ood_confidence"], output_dir / "ood_roc.png")
    save_confidence_by_correctness(chosen["id_confidence"], chosen["correct"], output_dir / "confidence_by_correctness.png")
    save_entropy_id_vs_ood(chosen["p_test"], chosen["p_ood"], output_dir / "entropy_id_vs_ood.png")
    save_confidence_error_scatter(chosen["id_confidence"], chosen["correct"], output_dir / "confidence_error_scatter.png")
    return df
