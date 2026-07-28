from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import random
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import NormalizationState
from .losses import LossState
from .metrics import MetricResult, compute_metrics


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        cfg: ExperimentConfig,
        loss_fn: torch.nn.Module,
        loss_state: LossState,
        output_dir: Path,
        normalization: NormalizationState,
        split_metadata: dict,
        device: torch.device,
    ):
        self.model = model
        self.cfg = cfg
        self.output_dir = output_dir
        self.normalization = normalization
        self.split_metadata = split_metadata
        self.device = device
        tc = cfg.training
        self.loss_fn = loss_fn.to(device)
        self.loss_state = loss_state

        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No trainable parameters. Use zero_shot without calling Trainer.fit().")
        self.optimizer = torch.optim.AdamW(
            params, lr=tc.learning_rate, weight_decay=tc.weight_decay
        )
        warmup = LinearLR(
            self.optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=max(1, min(tc.warmup_epochs, tc.epochs - 1)),
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(tc.epochs - tc.warmup_epochs, 1),
            eta_min=0.0,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[max(1, min(tc.warmup_epochs, tc.epochs - 1))],
        )

    def _predict_batch(self, batch, train: bool):
        x, m, y, vm, _, _ = batch
        x, m, y, vm = x.to(self.device), m.to(self.device), y.to(self.device), vm.to(self.device)
        logits = self.model(x, m, vm)
        pred = F.softmax(logits / self.cfg.training.temperature, dim=-1)
        loss = self.loss_fn(pred, y)
        return loss, pred, y

    def _run_epoch(self, loader: DataLoader, train: bool) -> tuple[float, MetricResult]:
        self.model.train(train)
        total_loss = 0.0
        preds, trues = [], []
        for batch in loader:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                loss, pred, y = self._predict_batch(batch, train=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.training.gradient_clip)
                self.optimizer.step()
            else:
                with torch.no_grad():
                    loss, pred, y = self._predict_batch(batch, train=False)
            total_loss += float(loss.item()) * y.size(0)
            preds.append(pred.detach().cpu().numpy())
            trues.append(y.detach().cpu().numpy())
        y_pred = np.concatenate(preds)
        y_true = np.concatenate(trues)
        metrics = compute_metrics(y_true, y_pred, self.cfg.component_names)
        return total_loss / len(loader.dataset), metrics

    def _checkpoint_payload(self, epoch: int, valid_loss: float, valid_metrics: MetricResult) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "valid_loss": valid_loss,
            "valid_metrics": valid_metrics.summary,
            "experiment_config": self.cfg.to_dict(),
            "model_config": asdict(self.cfg.model),
            "component_names": self.cfg.component_names,
            "input_mode": self.cfg.input_mode,
            "normalization": {
                "meteo_names": self.normalization.meteo_names,
                "mean": self.normalization.mean.tolist(),
                "std": self.normalization.std.tolist(),
            },
            "split_metadata": self.split_metadata,
        }

    def fit(self, train_loader: DataLoader, valid_loader: DataLoader) -> Path:
        history = []
        best_score = -np.inf if self.cfg.training.selection_metric == "valid_r2" else np.inf
        best_path = self.output_dir / "best.pt"
        wait = 0

        for epoch in range(1, self.cfg.training.epochs + 1):
            train_loss, train_metrics = self._run_epoch(train_loader, train=True)
            valid_loss, valid_metrics = self._run_epoch(valid_loader, train=False)
            self.scheduler.step()

            row = {
                "epoch": epoch,
                "lr": self.optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "train_r2": train_metrics.summary["r2"],
                "valid_r2": valid_metrics.summary["r2"],
                "train_mae": train_metrics.summary["mae"],
                "valid_mae": valid_metrics.summary["mae"],
            }
            history.append(row)
            print(
                f"[{self.cfg.experiment_name}] epoch={epoch:03d} "
                f"train_loss={train_loss:.6f} valid_loss={valid_loss:.6f} "
                f"train_R2={train_metrics.summary['r2']:.4f} valid_R2={valid_metrics.summary['r2']:.4f}"
            )

            payload = self._checkpoint_payload(epoch, valid_loss, valid_metrics)
            torch.save(payload, self.output_dir / "last.pt")

            if self.cfg.training.selection_metric == "valid_r2":
                current = valid_metrics.summary["r2"]
                improved = np.isfinite(current) and current > best_score
            else:
                current = valid_loss
                improved = current < best_score

            if improved:
                best_score = current
                wait = 0
                torch.save(payload, best_path)
            else:
                wait += 1

            if self.cfg.training.early_stopping_patience > 0 and wait >= self.cfg.training.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}.")
                break

        pd.DataFrame(history).to_csv(self.output_dir / "training_history.csv", index=False)
        if not best_path.exists():
            raise RuntimeError("No best checkpoint was saved.")
        return best_path


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    component_names: list[str],
    temperature: float,
    device: torch.device,
) -> tuple[MetricResult, pd.DataFrame]:
    model.eval()
    preds, trues, sites, indices = [], [], [], []
    with torch.no_grad():
        for x, m, y, vm, batch_sites, batch_indices in loader:
            x, m, vm = x.to(device), m.to(device), vm.to(device)
            logits = model(x, m, vm)
            pred = F.softmax(logits / temperature, dim=-1)
            preds.append(pred.cpu().numpy())
            trues.append(y.numpy())
            sites.extend(batch_sites)
            indices.extend(batch_indices.numpy().tolist())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(trues)
    metrics = compute_metrics(y_true, y_pred, component_names)

    pred_df = pd.DataFrame(y_pred, columns=[f"{c}_pred" for c in component_names])
    true_df = pd.DataFrame(y_true, columns=[f"{c}_true" for c in component_names])
    meta_df = pd.DataFrame({"site": sites, "original_index": indices})
    return metrics, pd.concat([meta_df, pred_df, true_df], axis=1)


def save_metric_result(result: MetricResult, prefix: str, output_dir: Path) -> None:
    with open(output_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2, ensure_ascii=False)
    pd.DataFrame(result.per_component).to_csv(output_dir / f"{prefix}_component_metrics.csv", index=False)
