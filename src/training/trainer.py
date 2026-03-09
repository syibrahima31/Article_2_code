from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.evaluation.metrics import classification_metrics
from src.losses.hybrid_loss import HybridEDLBNNLoss


@dataclass
class TrainConfig:
    epochs: int
    lr: float
    beta_max: float
    beta_warmup_epochs: int
    phase1_epochs: int
    device: str
    num_classes: int


class Trainer:
    def __init__(self, model: torch.nn.Module, cfg: TrainConfig) -> None:
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.optimizer = Adam(self.model.parameters(), lr=cfg.lr)
        self.criterion = HybridEDLBNNLoss(num_classes=cfg.num_classes)

    def _beta(self, epoch: int) -> float:
        if epoch < self.cfg.phase1_epochs:
            return 0.0
        warm_epoch = max(0, epoch - self.cfg.phase1_epochs + 1)
        return min(self.cfg.beta_max, self.cfg.beta_max * warm_epoch / max(1, self.cfg.beta_warmup_epochs))

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        for epoch in range(self.cfg.epochs):
            self.model.train()
            beta = self._beta(epoch)
            running = 0.0

            for x, y in train_loader:
                x, y = x.to(self.cfg.device), y.to(self.cfg.device)
                out = self.model(x)
                loss, _ = self.criterion(out["alpha"], y, out["kl"], beta)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
                running += float(loss.detach())

            val_metrics = self.evaluate(val_loader)
            avg_loss = running / max(1, len(train_loader))
            print(
                f"epoch={epoch + 1}/{self.cfg.epochs} "
                f"train_loss={avg_loss:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_metrics['f1_macro']:.4f} beta={beta:.6f}"
            )

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        ys = []
        preds = []

        for x, y in loader:
            x = x.to(self.cfg.device)
            out = self.model(x)
            pred = out["probs"].argmax(dim=1).cpu().numpy()
            preds.append(pred)
            ys.append(y.numpy())

        y_true = np.concatenate(ys)
        y_pred = np.concatenate(preds)
        return classification_metrics(y_true, y_pred)

    @torch.no_grad()
    def mc_inference(self, x: torch.Tensor, passes: int = 20) -> torch.Tensor:
        self.model.train()  # keep Bayesian sampling active
        x = x.to(self.cfg.device)
        probs = []
        for _ in range(passes):
            out = self.model(x)
            probs.append(out["probs"].unsqueeze(0))
        return torch.cat(probs, dim=0)
