"""InceptionTime training — standard (FocalLoss) + EDL (Evidential).

model_type: "standard" → InceptionTimeStrict  + FocalLoss + Mixup
model_type: "edl"      → InceptionTimeEDL     + EDLLoss   + Mixup

Shared optimisation:
  - WeightedRandomSampler  : oversampling S/V/F
  - LR Warmup 1e-4→1e-3    : 5 epochs → CosineAnnealingLR
  - Mixup (p=0.5, α=0.2)   : 50% des batchs
  - Label smoothing 0.05   : dans FocalLoss (standard) / ignoré en EDL
  - Metric: macro F1        : early stopping + model selection
  - TTA                     : 5 versions bruitées à l'inférence

Usage:
    python scripts/train_inceptiontime_strict.py \\
        --config configs/mitdb_inceptiontime_strict.yaml
"""
from __future__ import annotations

import argparse, json, os, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*padding='same'.*even kernel.*")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data_pipeline import DataConfig, build_dataloaders
from src.models.inceptiontime_strict import InceptionTimeEDL, InceptionTimeStrict
from src.models.transformer_edl import ConvTransformerEDL, TransformerEDL, TransformerStrict
from src.utils.reproducibility import set_seed


# ─────────────────────────────────────────────────────────────────
#  Loss functions
# ─────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """FocalLoss(γ=2) + label smoothing — pour InceptionTimeStrict."""

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.05) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce    = F.cross_entropy(logits, targets,
                                label_smoothing=self.label_smoothing, reduction='none')
        focal = (1.0 - torch.exp(-ce)) ** self.gamma * ce
        return focal.mean()


class EDLLoss(nn.Module):
    """Evidential Deep Learning loss — pour InceptionTimeEDL.

    L = L_fit + λ(epoch) * L_kl

    L_fit = mean[ Σ_k (y_k - p_k)² + p_k(1-p_k)/(S+1) ]
    L_kl  = KL[ Dir(α̃) || Dir(1) ]   (α̃ zeroes out correct-class evidence)

    λ augmente linéairement de 0 → lambda_max sur edl_warmup_epochs epochs.

    Reference: Sensoy et al., NeurIPS 2018.
    """

    def __init__(self, num_classes: int, lambda_max: float = 0.01,
                 warmup_epochs: int = 10) -> None:
        super().__init__()
        self.K             = num_classes
        self.lambda_max    = lambda_max
        self.warmup_epochs = warmup_epochs
        self._epoch        = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch

    def _lambda(self) -> float:
        return min(self.lambda_max,
                   self.lambda_max * self._epoch / max(1, self.warmup_epochs))

    def _fit_loss(self, alpha: torch.Tensor, y_oh: torch.Tensor) -> torch.Tensor:
        S   = alpha.sum(dim=1, keepdim=True)
        p   = alpha / S
        err = (y_oh - p).pow(2)
        var = p * (1 - p) / (S + 1)
        return (err + var).sum(dim=1).mean()

    def _kl_loss(self, alpha: torch.Tensor, y_oh: torch.Tensor) -> torch.Tensor:
        # Zero out evidence for correct class before KL
        alpha_tilde = y_oh + (1 - y_oh) * alpha
        beta        = torch.ones_like(alpha_tilde)
        S_tilde     = alpha_tilde.sum(dim=1, keepdim=True)
        S_beta      = beta.sum(dim=1, keepdim=True)
        kl = (
            torch.lgamma(S_tilde) - torch.lgamma(S_beta)
            - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
            + torch.lgamma(beta).sum(dim=1, keepdim=True)
            + ((alpha_tilde - beta) * (
                torch.digamma(alpha_tilde) - torch.digamma(S_tilde)
            )).sum(dim=1, keepdim=True)
        )
        return kl.mean()

    def forward(self, out: dict[str, torch.Tensor],
                targets: torch.Tensor) -> torch.Tensor:
        alpha = out["alpha"]
        y_oh  = F.one_hot(targets, self.K).float()
        loss  = self._fit_loss(alpha, y_oh) + self._lambda() * self._kl_loss(alpha, y_oh)
        return loss


# ─────────────────────────────────────────────────────────────────
#  WeightedRandomSampler
# ─────────────────────────────────────────────────────────────────

def _make_sampler(loader: DataLoader) -> WeightedRandomSampler:
    labels = []
    for _, y in loader:
        labels.extend(y.tolist())
    labels   = torch.tensor(labels)
    counts   = torch.bincount(labels).float()
    sample_w = (1.0 / counts.clamp(min=1))[labels]
    return WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)


def _rebuild(loader: DataLoader, sampler: WeightedRandomSampler) -> DataLoader:
    return DataLoader(loader.dataset, batch_size=loader.batch_size,
                      sampler=sampler, num_workers=0, pin_memory=False)


# ─────────────────────────────────────────────────────────────────
#  Mixup  (compatible standard ET edl)
# ─────────────────────────────────────────────────────────────────

def _mixup(x: torch.Tensor, y: torch.Tensor, alpha: float):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def _mixup_loss(criterion, out_or_logits, y_a, y_b, lam):
    return lam * criterion(out_or_logits, y_a) + (1 - lam) * criterion(out_or_logits, y_b)


# ─────────────────────────────────────────────────────────────────
#  TTA
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _tta_probs(model: nn.Module, x: torch.Tensor, is_edl: bool,
               n: int = 5, std: float = 0.02) -> torch.Tensor:
    model.eval()

    def _fwd(xin):
        out = model(xin)
        return out["probs"] if is_edl else torch.softmax(out, dim=-1)

    probs = [_fwd(x)]
    for _ in range(n - 1):
        xn = x + torch.randn_like(x) * std
        mu, s = xn.mean(-1, keepdim=True), xn.std(-1, keepdim=True).clamp(min=1e-6)
        probs.append(_fwd((xn - mu) / s))
    return torch.stack(probs).mean(0)


# ─────────────────────────────────────────────────────────────────
#  Evaluation — fonctionne pour les deux modèles
# ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: str,
              is_edl: bool, use_tta: bool = False) -> dict:
    model.eval()
    all_preds, all_labels = [], []
    all_uncertainty = [] if is_edl else None

    for x, y in loader:
        x = x.to(device)
        if use_tta:
            probs = _tta_probs(model, x, is_edl)
        else:
            out   = model(x)
            probs = out["probs"] if is_edl else torch.softmax(out, dim=-1)

        if is_edl and not use_tta:
            all_uncertainty.extend(out["uncertainty"].squeeze(-1).cpu().tolist())

        all_preds.extend(probs.argmax(-1).cpu().tolist())
        all_labels.extend(y.tolist())

    result = {
        "accuracy":       accuracy_score(all_labels, all_preds),
        "f1_macro":       f1_score(all_labels, all_preds, average='macro',    zero_division=0),
        "f1_weighted":    f1_score(all_labels, all_preds, average='weighted', zero_division=0),
        "report":         classification_report(all_labels, all_preds, zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
    }
    if all_uncertainty:
        u = torch.tensor(all_uncertainty)
        result["uncertainty_mean"] = float(u.mean())
        result["uncertainty_std"]  = float(u.std())
    return result


# ─────────────────────────────────────────────────────────────────
#  Train one member
# ─────────────────────────────────────────────────────────────────

def _build_model(cfg: dict, model_type: str, device: str) -> nn.Module:
    """Construit (sans entraîner) le modèle correspondant au model_type.
    Sert à recharger un checkpoint pour la reprise."""
    m_cfg = cfg["model"]
    o_cfg = cfg["optimization"]
    cap = o_cfg.get("edl_evidence_cap", 20.0)
    if model_type == "cat_edl":
        return ConvTransformerEDL(
            input_length=m_cfg["input_length"], num_classes=m_cfg["num_classes"],
            d_model=m_cfg.get("d_model", 128), n_heads=m_cfg.get("n_heads", 4),
            n_layers=m_cfg.get("n_layers", 4), ff_dim=m_cfg.get("ff_dim", 256),
            dropout=m_cfg.get("dropout", 0.1), evidence_cap=cap).to(device)
    if model_type == "transformer_edl":
        return TransformerEDL(
            input_length=m_cfg["input_length"], num_classes=m_cfg["num_classes"],
            d_model=m_cfg.get("d_model", 128), n_heads=m_cfg.get("n_heads", 4),
            n_layers=m_cfg.get("n_layers", 4), ff_dim=m_cfg.get("ff_dim", 256),
            patch_size=m_cfg.get("patch_size", 10), dropout=m_cfg.get("dropout", 0.1),
            evidence_cap=cap).to(device)
    if model_type == "edl":
        return InceptionTimeEDL(
            input_length=m_cfg["input_length"], num_classes=m_cfg["num_classes"],
            bottleneck_size=m_cfg["bottleneck_size"], evidence_cap=cap).to(device)
    return InceptionTimeStrict(
        input_length=m_cfg["input_length"], num_classes=m_cfg["num_classes"],
        bottleneck_size=m_cfg["bottleneck_size"],
        dropout=m_cfg.get("dropout", 0.0)).to(device)


def train_one_member(cfg: dict, seed: int, train_loader: DataLoader,
                     val_loader: DataLoader, device: str,
                     out_dir: Path, model_type: str) -> nn.Module:
    set_seed(seed)
    t_cfg = cfg["training"]
    o_cfg = cfg["optimization"]
    m_cfg = cfg["model"]
    # EDL-family models: InceptionTime, pure Transformer, CAT-Net hybrid
    is_edl = model_type in ("edl", "transformer_edl", "cat_edl")

    # ── Modèle ───────────────────────────────────────────────────
    if model_type == "cat_edl":
        model = ConvTransformerEDL(
            input_length=m_cfg["input_length"],
            num_classes=m_cfg["num_classes"],
            d_model=m_cfg.get("d_model", 128),
            n_heads=m_cfg.get("n_heads", 4),
            n_layers=m_cfg.get("n_layers", 4),
            ff_dim=m_cfg.get("ff_dim", 256),
            dropout=m_cfg.get("dropout", 0.1),
            evidence_cap=o_cfg.get("edl_evidence_cap", 20.0),
        ).to(device)
        criterion = EDLLoss(
            num_classes=m_cfg["num_classes"],
            lambda_max=o_cfg.get("edl_lambda_max", 0.01),
            warmup_epochs=o_cfg.get("edl_warmup_epochs", 10),
        )
        print(f"  Modèle  : ConvTransformerEDL (CAT-Net)", flush=True)
        print(f"  Loss    : EDLLoss  λ_max={o_cfg.get('edl_lambda_max',0.01)}"
              f"  warmup={o_cfg.get('edl_warmup_epochs',10)} ep", flush=True)
    elif model_type == "transformer_edl":
        model = TransformerEDL(
            input_length=m_cfg["input_length"],
            num_classes=m_cfg["num_classes"],
            d_model=m_cfg.get("d_model", 128),
            n_heads=m_cfg.get("n_heads", 4),
            n_layers=m_cfg.get("n_layers", 4),
            ff_dim=m_cfg.get("ff_dim", 256),
            patch_size=m_cfg.get("patch_size", 10),
            dropout=m_cfg.get("dropout", 0.1),
            evidence_cap=o_cfg.get("edl_evidence_cap", 20.0),
        ).to(device)
        criterion = EDLLoss(
            num_classes=m_cfg["num_classes"],
            lambda_max=o_cfg.get("edl_lambda_max", 0.01),
            warmup_epochs=o_cfg.get("edl_warmup_epochs", 10),
        )
        print(f"  Modèle  : TransformerEDL", flush=True)
        print(f"  Loss    : EDLLoss  λ_max={o_cfg.get('edl_lambda_max',0.01)}"
              f"  warmup={o_cfg.get('edl_warmup_epochs',10)} ep", flush=True)
    elif is_edl:
        model = InceptionTimeEDL(
            input_length=m_cfg["input_length"],
            num_classes=m_cfg["num_classes"],
            bottleneck_size=m_cfg["bottleneck_size"],
            evidence_cap=o_cfg.get("edl_evidence_cap", 20.0),
        ).to(device)
        criterion = EDLLoss(
            num_classes=m_cfg["num_classes"],
            lambda_max=o_cfg.get("edl_lambda_max", 0.01),
            warmup_epochs=o_cfg.get("edl_warmup_epochs", 10),
        )
        print(f"  Modèle  : InceptionTimeEDL", flush=True)
        print(f"  Loss    : EDLLoss  λ_max={o_cfg.get('edl_lambda_max',0.01)}"
              f"  warmup={o_cfg.get('edl_warmup_epochs',10)} ep", flush=True)
    else:
        dropout_p = m_cfg.get("dropout", 0.0)
        model = InceptionTimeStrict(
            input_length=m_cfg["input_length"],
            num_classes=m_cfg["num_classes"],
            bottleneck_size=m_cfg["bottleneck_size"],
            dropout=dropout_p,
        ).to(device)
        # focal_loss: false → entropie croisée simple, pour la comparaison
        # contrôlée « même backbone, tête softmax » demandée par les rapporteurs.
        if o_cfg.get("focal_loss", True):
            criterion = FocalLoss(
                gamma=o_cfg["focal_gamma"],
                label_smoothing=o_cfg["label_smoothing"],
            )
            loss_name = (f"FocalLoss  γ={o_cfg['focal_gamma']}"
                         f"  smoothing={o_cfg['label_smoothing']}")
        else:
            criterion = nn.CrossEntropyLoss(
                label_smoothing=o_cfg["label_smoothing"])
            loss_name = f"CrossEntropy  smoothing={o_cfg['label_smoothing']}"
        print(f"  Modèle  : InceptionTimeStrict  (dropout={dropout_p})", flush=True)
        print(f"  Loss    : {loss_name}", flush=True)

    # ── Sampler (contrôlé par optimization.weighted_sampler) ─────
    use_sampler = o_cfg.get("weighted_sampler", True)
    if use_sampler:
        active_loader = _rebuild(train_loader, _make_sampler(train_loader))
        print(f"  Sampler : WeightedRandomSampler ON ✓", flush=True)
    else:
        active_loader = train_loader
        print(f"  Sampler : OFF (shuffle standard)", flush=True)

    # ── Optimiseur + scheduler ────────────────────────────────────
    lr_start = t_cfg["lr_start"]
    lr_max   = t_cfg["lr_max"]
    epochs   = t_cfg["epochs"]
    warmup   = o_cfg["warmup_epochs"]

    optimizer = Adam(model.parameters(), lr=lr_max, weight_decay=t_cfg["weight_decay"])
    sched = SequentialLR(optimizer, schedulers=[
        LinearLR(optimizer, start_factor=lr_start / lr_max, end_factor=1.0, total_iters=warmup),
        CosineAnnealingLR(optimizer, T_max=epochs - warmup, eta_min=1e-6),
    ], milestones=[warmup])
    print(f"  LR      : {lr_start:.0e} → {lr_max:.0e} ({warmup} ep warmup) → Cosine ✓",
          flush=True)

    # ── Mixup ─────────────────────────────────────────────────────
    mixup_prob  = o_cfg["mixup_prob"]
    mixup_alpha = o_cfg["mixup_alpha"]
    print(f"  Mixup   : p={mixup_prob}  α={mixup_alpha} ✓", flush=True)

    # ── Boucle d'entraînement ─────────────────────────────────────
    patience   = t_cfg["early_stopping_patience"]
    min_epochs = t_cfg["min_epochs_before_early_stop"]
    min_delta  = t_cfg["early_stopping_min_delta"]
    max_norm   = t_cfg["max_grad_norm"]

    best_f1, best_state, no_improve = 0.0, None, 0
    ckpt = out_dir / f"{model_type}_seed{seed}.pt"
    n_b  = len(active_loader)
    log_every = max(1, n_b // 5)

    for epoch in range(1, epochs + 1):
        model.train()
        if is_edl:
            criterion.set_epoch(epoch)

        total_loss = 0.0
        for bi, (x, y) in enumerate(active_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            if np.random.random() < mixup_prob:
                x, y_a, y_b, lam = _mixup(x, y, mixup_alpha)
                out  = model(x)
                loss = _mixup_loss(criterion, out, y_a, y_b, lam)
            else:
                out  = model(x)
                loss = criterion(out, y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
            total_loss += loss.item()

            if bi % log_every == 0 or bi == n_b:
                print(f"  [seed={seed}] epoch={epoch}/{epochs} "
                      f"batch={bi}/{n_b} loss={total_loss/bi:.4f}", flush=True)

        sched.step()
        lr_now  = optimizer.param_groups[0]["lr"]
        metrics = _evaluate(model, val_loader, device, is_edl=is_edl)
        val_f1  = metrics["f1_macro"]

        unc_str = ""
        if is_edl and "uncertainty_mean" in metrics:
            unc_str = f"  U={metrics['uncertainty_mean']:.3f}"

        print(f"[seed={seed}] epoch={epoch}/{epochs}  "
              f"loss={total_loss/n_b:.4f}  "
              f"val_acc={metrics['accuracy']:.4f}  "
              f"val_f1={val_f1:.4f}  "
              f"lr={lr_now:.2e}{unc_str}", flush=True)

        if val_f1 > best_f1 + min_delta:
            best_f1, no_improve = val_f1, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, ckpt)
        else:
            no_improve += 1
            if epoch >= min_epochs and no_improve >= patience:
                print(f"[seed={seed}] early stopping — best F1={best_f1:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

def main(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device     = "cuda" if torch.cuda.is_available() else "cpu"
    model_type = cfg.get("model_type", "standard")   # "standard" | "edl" | "transformer_edl"
    out_dir    = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    is_edl     = model_type in ("edl", "transformer_edl", "cat_edl")

    data_cfg = DataConfig(
        input_length=cfg["model"]["input_length"],
        num_classes=cfg["model"]["num_classes"],
        train_samples=0, val_samples=0, test_samples=0, ood_samples=0,
        batch_size=cfg["training"]["batch_size"],
        dataset_type=cfg["data"]["dataset_type"],
        manifest_root=cfg["data"]["manifest_root"],
        train_manifest=cfg["data"]["train_manifest"],
        val_manifest=cfg["data"]["val_manifest"],
        test_manifest=cfg["data"]["test_manifest"],
        ood_manifest=cfg["data"]["ood_manifest"],
    )
    train_loader, val_loader, test_loader, ood_loader = build_dataloaders(data_cfg, cfg["seed"])

    seeds   = cfg["ensemble"]["seeds"]
    members = []

    _ARCH = {
        "cat_edl":         "CAT-Net (Conv stem + Transformer) + EDL",
        "transformer_edl": "Transformer pur (ViT patches) + EDL",
        "edl":             "InceptionTime + EDL",
        "standard":        "InceptionTime + FocalLoss",
    }.get(model_type, model_type)
    print(f"\n{'='*60}")
    print(f"  >>> MODÈLE ENTRAÎNÉ : {_ARCH}")
    print(f"  model_type={model_type}  |  {len(seeds)} membres (seeds {seeds})")
    print(f"  device={device}  epochs={cfg['training']['epochs']}"
          f"  batch={cfg['training']['batch_size']}"
          f"  lr_max={cfg['training'].get('lr_max', cfg['training'].get('lr'))}")
    print(f"{'='*60}\n")

    use_tta_early = cfg["optimization"].get("tta_test", True)
    progress_path = out_dir / "per_seed_progress.json"

    # ── REPRISE : on recharge les seeds DÉJÀ terminés (présents dans le JSON) ──
    progress = []
    if progress_path.exists():
        try:
            with open(progress_path) as f:
                progress = json.load(f)
        except Exception:
            progress = []
    done_seeds = {r["seed"] for r in progress}
    if done_seeds:
        print(f"  ↩ REPRISE : seeds déjà terminés = {sorted(done_seeds)} (seront sautés)\n", flush=True)

    t0_total = time.time()
    for seed in seeds:
        print(f"\n{'─'*50}  seed={seed}")
        t0   = time.time()
        ckpt = out_dir / f"{model_type}_seed{seed}.pt"

        # Un seed n'est "terminé" que s'il est dans le JSON ET son checkpoint existe.
        # (un checkpoint seul = entraînement interrompu en cours -> on ré-entraîne)
        if seed in done_seeds and ckpt.exists():
            print(f"  ↩ seed {seed} déjà terminé — rechargé depuis {ckpt.name}", flush=True)
            member = _build_model(cfg, model_type, device)
            member.load_state_dict(torch.load(ckpt, map_location=device))
            members.append(member.cpu())
            continue  # déjà évalué et dans le JSON, rien à refaire

        # ── Entraînement (neuf ou ré-entraînement d'un seed interrompu) ──
        member = train_one_member(cfg, seed, train_loader, val_loader,
                                  device, out_dir, model_type)
        print(f"  → terminé en {(time.time()-t0)/60:.1f} min")
        members.append(member)

        # ── Évaluation + persistance immédiate (marqueur de complétion) ──
        tm = _evaluate(member.to(device), test_loader, device, is_edl=is_edl, use_tta=use_tta_early)
        om = _evaluate(member.to(device), ood_loader,  device, is_edl=is_edl, use_tta=use_tta_early)
        progress.append({
            "seed": seed, "accuracy": tm["accuracy"], "f1_macro": tm["f1_macro"],
            "f1_weighted": tm["f1_weighted"],
            "u_id": tm.get("uncertainty_mean"), "u_ood": om.get("uncertainty_mean"),
        })
        with open(progress_path, "w") as f:
            json.dump(progress, f, indent=2)
        member.cpu()
        print(f"  ✓ seed {seed} évalué+sauvé (Drive)  Acc={tm['accuracy']:.4f}  F1={tm['f1_macro']:.4f}", flush=True)

    print(f"\nTemps total : {(time.time()-t0_total)/60:.1f} min")

    # ── Evaluation single ─────────────────────────────────────────
    use_tta = cfg["optimization"]["tta_test"]
    print(f"\n=== seed=42  TTA={use_tta} ===")
    best = members[0].to(device)
    test_m = _evaluate(best, test_loader, device, is_edl=is_edl, use_tta=use_tta)
    ood_m  = _evaluate(best, ood_loader,  device, is_edl=is_edl, use_tta=use_tta)
    print(f"Test  Acc={test_m['accuracy']:.4f}  F1={test_m['f1_macro']:.4f}")
    if is_edl and "uncertainty_mean" in test_m:
        print(f"  U_ID ={test_m['uncertainty_mean']:.4f} ± {test_m['uncertainty_std']:.4f}")
    if is_edl and "uncertainty_mean" in ood_m:
        print(f"  U_OOD={ood_m['uncertainty_mean']:.4f} ± {ood_m['uncertainty_std']:.4f}")
    print(test_m["report"])

    # ── Evaluation par seed + mean±std (défendabilité statistique) ─
    print(f"\n=== Per-seed (n={len(members)})  TTA={use_tta} ===")
    per_seed = []
    for sd, mdl in zip(seeds, members):
        tm = _evaluate(mdl.to(device), test_loader, device, is_edl=is_edl, use_tta=use_tta)
        om = _evaluate(mdl.to(device), ood_loader,  device, is_edl=is_edl, use_tta=use_tta)
        row = {
            "seed": sd,
            "accuracy": tm["accuracy"],
            "f1_macro": tm["f1_macro"],
            "f1_weighted": tm["f1_weighted"],
            "u_id": tm.get("uncertainty_mean"),
            "u_ood": om.get("uncertainty_mean"),
        }
        per_seed.append(row)
        u_str = ""
        if row["u_id"] is not None and row["u_ood"] is not None:
            u_str = f"  U_ID={row['u_id']:.4f} U_OOD={row['u_ood']:.4f} dU={row['u_ood']-row['u_id']:+.4f}"
        print(f"  seed={sd}  Acc={row['accuracy']:.4f}  F1={row['f1_macro']:.4f}{u_str}")

    def _ms(key):
        vals = [r[key] for r in per_seed if r[key] is not None]
        if not vals:
            return None, None
        arr = torch.tensor(vals, dtype=torch.float64)
        return float(arr.mean()), float(arr.std(unbiased=True)) if len(vals) > 1 else 0.0

    multiseed = {}
    for k in ("accuracy", "f1_macro", "f1_weighted", "u_id", "u_ood"):
        mu, sd_ = _ms(k)
        multiseed[k] = {"mean": mu, "std": sd_}
    # gap ΔU mean±std (per-seed paired)
    dU = [r["u_ood"] - r["u_id"] for r in per_seed
          if r["u_id"] is not None and r["u_ood"] is not None]
    if dU:
        arrdU = torch.tensor(dU, dtype=torch.float64)
        multiseed["delta_u"] = {"mean": float(arrdU.mean()),
                                 "std": float(arrdU.std(unbiased=True)) if len(dU) > 1 else 0.0}

    print(f"\n  >>> MEAN±STD (n={len(members)}) <<<")
    print(f"  Accuracy    = {multiseed['accuracy']['mean']*100:.2f} ± {multiseed['accuracy']['std']*100:.2f}")
    print(f"  F1-macro    = {multiseed['f1_macro']['mean']*100:.2f} ± {multiseed['f1_macro']['std']*100:.2f}")
    print(f"  F1-weighted = {multiseed['f1_weighted']['mean']*100:.2f} ± {multiseed['f1_weighted']['std']*100:.2f}")
    if multiseed.get("delta_u"):
        print(f"  U_ID  = {multiseed['u_id']['mean']:.4f} ± {multiseed['u_id']['std']:.4f}")
        print(f"  U_OOD = {multiseed['u_ood']['mean']:.4f} ± {multiseed['u_ood']['std']:.4f}")
        print(f"  ΔU    = {multiseed['delta_u']['mean']:+.4f} ± {multiseed['delta_u']['std']:.4f}")

    # ── Evaluation ensemble ───────────────────────────────────────
    print(f"\n=== Ensemble {len(members)} membres  TTA={use_tta} ===")

    @torch.no_grad()
    def eval_ens(loader):
        all_preds, all_labels = [], []
        for x, y in loader:
            x = x.to(device)
            if use_tta:
                probs = torch.stack([_tta_probs(m.to(device), x, is_edl) for m in members]).mean(0)
            else:
                stack = []
                for m in members:
                    o = m.to(device)(x)
                    stack.append(o["probs"] if is_edl else torch.softmax(o, dim=-1))
                probs = torch.stack(stack).mean(0)
            all_preds.extend(probs.argmax(-1).cpu().tolist())
            all_labels.extend(y.tolist())
        return {
            "accuracy":    accuracy_score(all_labels, all_preds),
            "f1_macro":    f1_score(all_labels, all_preds, average='macro',    zero_division=0),
            "f1_weighted": f1_score(all_labels, all_preds, average='weighted', zero_division=0),
            "report":      classification_report(all_labels, all_preds, zero_division=0),
        }

    ens_test = eval_ens(test_loader)
    ens_ood  = eval_ens(ood_loader)
    print(f"Ensemble  Acc={ens_test['accuracy']:.4f}  F1={ens_test['f1_macro']:.4f}")
    print(ens_test["report"])

    # ── Sauvegarde ────────────────────────────────────────────────
    results = {
        "model_type":   model_type,
        "single_model": {"test": test_m,   "ood": ood_m},
        "multiseed":    {"n": len(members), "per_seed": per_seed, "aggregate": multiseed},
        "ensemble":     {"test": ens_test, "ood": ens_ood},
        "config": cfg,
    }
    out_file = out_dir / "results_inceptiontime_strict.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Résultats → {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mitdb_inceptiontime_strict.yaml")
    args = parser.parse_args()
    main(args.config)
