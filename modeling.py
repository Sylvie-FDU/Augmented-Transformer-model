from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .config import ExperimentConfig, ModelConfig
from .prototype_model import FeatureTransformerModel


class LogitCalibrationAdapter(nn.Module):
    """Identity-initialized residual calibration in component-logit space."""

    def __init__(self, num_components: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_components, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_components),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits + self.net(logits)


class TransferableCompositionModel(nn.Module):
    def __init__(self, backbone: FeatureTransformerModel, num_components: int, adapter_hidden: int):
        super().__init__()
        self.backbone = backbone
        self.adapter = LogitCalibrationAdapter(num_components, adapter_hidden)

    def forward(self, x: torch.Tensor, meteo: torch.Tensor, valid_mask: torch.Tensor | None = None):
        logits = self.backbone(x, meteo, valid_mask)
        return self.adapter(logits)


def build_model(cfg: ExperimentConfig, d_meteo: int) -> TransferableCompositionModel:
    mc = cfg.model
    backbone = FeatureTransformerModel(
        d_model=mc.d_model,
        num_components=len(cfg.component_names),
        d_meteo=d_meteo,
        fuse_mult=mc.fuse_mult,
        n_layers=mc.num_layers,
        n_head=mc.n_head,
        dim_feedforward=mc.dim_feedforward,
        num_prototypes=mc.num_prototypes,
        dropout=mc.dropout,
        fusion_mode=mc.fusion_mode,
        encoder_type=mc.encoder_type,
        use_gate=mc.use_gate,
        use_residual=mc.use_residual,
        component_wise_gate=mc.component_wise_gate,
        use_film=mc.use_film,
        use_sparsity_mask=mc.use_sparsity_mask,
        sparsity_mask_mode=mc.sparsity_mask_mode,
        sparsity_threshold=mc.sparsity_threshold,
        sparsity_temperature=mc.sparsity_temperature,
        use_dynamic_rsf=mc.use_dynamic_rsf,
        use_complexity_feat=mc.use_complexity_feat,
        use_polarity_ratio=mc.use_polarity_ratio,
    )
    return TransferableCompositionModel(backbone, len(cfg.component_names), mc.adapter_hidden)


def _extract_state_dict(checkpoint_obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        return checkpoint_obj["model_state_dict"]
    if isinstance(checkpoint_obj, dict) and all(torch.is_tensor(v) for v in checkpoint_obj.values()):
        return checkpoint_obj
    raise ValueError("Checkpoint does not contain a model_state_dict.")


def load_checkpoint_flexible(
    model: TransferableCompositionModel,
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    state = _extract_state_dict(checkpoint)

    # New framework checkpoint.
    if any(key.startswith("backbone.") for key in state):
        incompatible = model.load_state_dict(state, strict=False)
    else:
        # Legacy checkpoint saved directly from FeatureTransformerModel.
        mapped = {f"backbone.{key}": value for key, value in state.items()}
        incompatible = model.load_state_dict(mapped, strict=False)

    allowed_missing = {k for k in incompatible.missing_keys if k.startswith("adapter.")}
    unexpected = list(incompatible.unexpected_keys)
    other_missing = [k for k in incompatible.missing_keys if k not in allowed_missing]
    if other_missing or unexpected:
        raise RuntimeError(
            "Checkpoint/model mismatch. "
            f"Missing keys={other_missing[:20]}, unexpected keys={unexpected[:20]}. "
            "Ensure input_mode and model configuration match the source checkpoint."
        )
    return checkpoint if isinstance(checkpoint, dict) else {}


def configure_trainable_parameters(model: TransferableCompositionModel, mode: str) -> dict[str, int]:
    for p in model.parameters():
        p.requires_grad = False

    if mode == "zero_shot":
        pass
    elif mode == "head_only":
        for p in model.backbone.out_proj.parameters():
            p.requires_grad = True
    elif mode == "adapter":
        for p in model.adapter.parameters():
            p.requires_grad = True
    elif mode == "partial":
        modules = [
            model.backbone.p_attn,
            model.backbone.meteo_fuse,
            model.backbone.out_proj,
            model.adapter,
        ]
        for module in modules:
            for p in module.parameters():
                p.requires_grad = True
        if hasattr(model.backbone, "meteo_gate"):
            model.backbone.meteo_gate.requires_grad = True
    elif mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        raise ValueError(f"Unknown tuning mode: {mode}")

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": total, "trainable_parameters": trainable}
