from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class AitchisonLoss(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.clamp_min(self.eps)
        target = target.clamp_min(self.eps)
        pred_clr = torch.log(pred) - torch.log(pred).mean(dim=-1, keepdim=True)
        target_clr = torch.log(target) - torch.log(target).mean(dim=-1, keepdim=True)
        return torch.sqrt(torch.mean((pred_clr - target_clr) ** 2, dim=-1) + self.eps).mean()


@dataclass
class LossState:
    backend: str
    metadata: dict[str, Any]


class CompositeCompositionLoss(nn.Module):
    """Self-contained Aitchison + component-balanced MSE + compositional CE."""

    def __init__(
        self,
        component_weights: np.ndarray,
        aitchison_weight: float = 1.0,
        mse_weight: float = 0.5,
        cross_entropy_weight: float = 0.5,
        eps: float = 1e-8,
    ):
        super().__init__()
        weights = np.asarray(component_weights, dtype=np.float32)
        weights = weights / max(float(weights.mean()), eps)
        self.register_buffer("component_weights", torch.from_numpy(weights))
        self.aitchison = AitchisonLoss(eps=eps)
        self.aitchison_weight = aitchison_weight
        self.mse_weight = mse_weight
        self.cross_entropy_weight = cross_entropy_weight
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        aitchison = self.aitchison(pred, target)
        mse = (((pred - target) ** 2) * self.component_weights).mean()
        ce = -(target * torch.log(pred.clamp_min(self.eps)) * self.component_weights).sum(dim=-1).mean()
        return (
            self.aitchison_weight * aitchison
            + self.mse_weight * mse
            + self.cross_entropy_weight * ce
        )


class LegacyProjectCompositeLoss(nn.Module):
    """Exact call pattern used by the uploaded training script."""

    def __init__(
        self,
        fixed_table: torch.Tensor,
        t_min: float,
        t_max: float,
        num_bins: int,
        aitchison_weight: float,
        mse_weight: float,
        cross_entropy_weight: float,
    ):
        super().__init__()
        try:
            from Model_Convotional.loss.balanced_mse import BalancedMSELoss
            from Model_Convotional.loss.balanced_ce import BalancedCrossEntropyLoss
            from Model_Convotional.loss.loss_fn import AitchisonLoss as ProjectAitchisonLoss
        except ImportError as exc:
            raise ImportError(
                "loss_backend='legacy_project' requires the original Model_Convotional.loss package "
                "to be importable. Use loss_backend='self_contained' for the standalone implementation."
            ) from exc

        self.aitchison = ProjectAitchisonLoss()
        self.mse = BalancedMSELoss(
            num_bins=num_bins, fixed_table=fixed_table, t_min=t_min, t_max=t_max
        )
        self.cross_entropy = BalancedCrossEntropyLoss(
            num_bins=num_bins, fixed_table=fixed_table, t_min=t_min, t_max=t_max
        )
        self.aitchison_weight = aitchison_weight
        self.mse_weight = mse_weight
        self.cross_entropy_weight = cross_entropy_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (
            self.aitchison_weight * self.aitchison(pred, target)
            + self.mse_weight * self.mse(pred, target)
            + self.cross_entropy_weight * self.cross_entropy(pred, target)
        )


def _component_weights(labels: np.ndarray, eps: float = 1e-6, power: float = 0.5) -> np.ndarray:
    mean_fraction = labels.mean(axis=0)
    weights = np.power(mean_fraction + eps, -power)
    weights = np.clip(weights, 0.25, 8.0)
    return (weights / weights.mean()).astype(np.float32)


def _legacy_weight_table(
    labels: np.ndarray, num_bins: int, alpha: float, eps: float = 1e-6
) -> tuple[np.ndarray, float, float]:
    flat = labels.reshape(-1)
    t_min, t_max = float(flat.min()), float(flat.max())
    span = max(t_max - t_min, eps)
    norm = (flat - t_min) / span
    bin_idx = np.clip((norm * (num_bins - 1)).astype(int), 0, num_bins - 1)
    counts = np.bincount(bin_idx, minlength=num_bins).astype(np.float32) + 1.0
    freq = counts / counts.sum()
    table = np.power(freq, -alpha).astype(np.float32)
    return table, t_min, t_max


def build_loss(labels: np.ndarray, training_cfg) -> tuple[nn.Module, LossState]:
    labels = np.asarray(labels, dtype=np.float32)
    if training_cfg.loss_backend == "legacy_project":
        table, t_min, t_max = _legacy_weight_table(
            labels, training_cfg.legacy_num_bins, training_cfg.legacy_alpha
        )
        loss = LegacyProjectCompositeLoss(
            fixed_table=torch.from_numpy(table),
            t_min=t_min,
            t_max=t_max,
            num_bins=training_cfg.legacy_num_bins,
            aitchison_weight=training_cfg.aitchison_weight,
            mse_weight=training_cfg.mse_weight,
            cross_entropy_weight=training_cfg.cross_entropy_weight,
        )
        state = LossState(
            backend="legacy_project",
            metadata={
                "weight_table": table.tolist(),
                "t_min": t_min,
                "t_max": t_max,
                "num_bins": training_cfg.legacy_num_bins,
                "alpha": training_cfg.legacy_alpha,
            },
        )
        return loss, state

    weights = _component_weights(labels)
    loss = CompositeCompositionLoss(
        weights,
        aitchison_weight=training_cfg.aitchison_weight,
        mse_weight=training_cfg.mse_weight,
        cross_entropy_weight=training_cfg.cross_entropy_weight,
    )
    state = LossState(
        backend="self_contained",
        metadata={"component_weights": weights.tolist()},
    )
    return loss, state
