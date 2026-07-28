from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal
import json


SplitMode = Literal["random", "blocked_time", "rolling_time", "leave_season_out", "cross_site"]
TuneMode = Literal["zero_shot", "head_only", "adapter", "partial", "full"]
InitMode = Literal["scratch", "pretrained"]
SamplingMode = Literal["random", "chronological", "representative"]
InputMode = Literal["spectra_only", "spectra_physical_meteo", "spectra_all_meteo"]


DEFAULT_METEO_NAMES = [
    "T", "WS", "WD", "P", "RH", "O3", "SO2", "CO", "NO2", "PM2.5", "PM10"
]

METEO_GROUPS = {
    "spectra_only": [],
    "spectra_physical_meteo": ["T", "WS", "WD", "P", "RH"],
    "spectra_all_meteo": DEFAULT_METEO_NAMES,
}


@dataclass
class SiteSpec:
    name: str
    feat_path: str
    meteo_path: str
    label_path: str
    mask_path: str | None = None
    timestamps_path: str | None = None
    seasons_path: str | None = None
    meteo_names: list[str] = field(default_factory=lambda: DEFAULT_METEO_NAMES.copy())

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "SiteSpec":
        return cls(**obj)


@dataclass
class ModelConfig:
    d_model: int = 512
    n_head: int = 2
    num_layers: int = 2
    dim_feedforward: int | None = None
    num_prototypes: int = 8
    dropout: float = 0.0721
    fuse_mult: int = 2
    encoder_type: str = "hybrid"
    fusion_mode: str = "mul"
    use_gate: bool = True
    use_residual: bool = True
    component_wise_gate: bool = False
    use_film: bool = False
    use_sparsity_mask: bool = False
    sparsity_mask_mode: str = "soft"
    sparsity_threshold: float = 1e-4
    sparsity_temperature: float = 2.0
    use_dynamic_rsf: bool = False
    use_complexity_feat: bool = False
    use_polarity_ratio: bool = False
    adapter_hidden: int = 64


@dataclass
class TrainingConfig:
    epochs: int = 120
    batch_size: int = 16
    learning_rate: float = 3.5903e-5
    weight_decay: float = 5.6033e-8
    warmup_epochs: int = 22
    gradient_clip: float = 1.0
    temperature: float = 2.0
    num_workers: int = 0
    early_stopping_patience: int = 20
    selection_metric: Literal["valid_r2", "valid_loss"] = "valid_r2"
    aitchison_weight: float = 1.0
    mse_weight: float = 0.5
    cross_entropy_weight: float = 0.5
    loss_backend: Literal["self_contained", "legacy_project"] = "self_contained"
    legacy_num_bins: int = 15
    legacy_alpha: float = 1.0


@dataclass
class ExperimentConfig:
    experiment_name: str
    output_root: str = "outputs"
    seed: int = 42

    source_site: str = "PY"
    target_site: str | None = None
    split_mode: SplitMode = "random"

    train_ratio: float = 0.60
    valid_ratio: float = 0.20
    test_ratio: float = 0.20
    temporal_gap_hours: float = 0.0

    rolling_fold: int = 0
    rolling_initial_train_ratio: float = 0.50
    rolling_valid_ratio: float = 0.10
    rolling_test_ratio: float = 0.10
    rolling_step_ratio: float = 0.10

    held_out_season: str | None = None

    target_partition_mode: Literal["random", "blocked_time"] = "random"
    target_calibration_pool_ratio: float = 0.40
    target_valid_ratio: float = 0.20
    target_test_ratio: float = 0.40
    target_fraction: float = 0.0  # fraction of all target samples, not of the pool
    target_sampling: SamplingMode = "random"

    input_mode: InputMode = "spectra_all_meteo"
    min_valid_particles: int = 5
    normalize_targets: bool = True

    init_mode: InitMode = "scratch"
    checkpoint_path: str | None = None
    legacy_norm_stats_path: str | None = None
    tuning_mode: TuneMode = "full"

    replay_source: bool = False
    source_replay_ratio: float = 0.0  # source samples / target labeled samples

    meteo_norm_mode: Literal["current_train", "source_checkpoint", "target_calibration"] = "current_train"

    component_names: list[str] = field(default_factory=lambda: [
        "Cl-", "NO3-", "SO42-", "Na+", "NH4+", "K+", "Mg2+", "Ca2+",
        "EC", "OC", "Mn", "Fe", "Cu", "Zn", "Pb"
    ])

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "ExperimentConfig":
        obj = dict(obj)
        obj["model"] = ModelConfig(**obj.get("model", {}))
        obj["training"] = TrainingConfig(**obj.get("training", {}))
        return cls(**obj)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if self.input_mode not in METEO_GROUPS:
            raise ValueError(f"Unknown input_mode={self.input_mode}")
        if self.init_mode == "pretrained" and not self.checkpoint_path:
            raise ValueError("checkpoint_path is required when init_mode='pretrained'.")
        if self.split_mode == "cross_site" and not self.target_site:
            raise ValueError("target_site is required for cross_site experiments.")
        if self.tuning_mode == "zero_shot" and self.target_fraction != 0:
            raise ValueError("zero_shot requires target_fraction=0.")
        if self.target_fraction < 0 or self.target_fraction > 1:
            raise ValueError("target_fraction must be in [0, 1].")
        if self.split_mode in {"random", "blocked_time"}:
            total = self.train_ratio + self.valid_ratio + self.test_ratio
            if abs(total - 1.0) > 1e-6:
                raise ValueError("train_ratio + valid_ratio + test_ratio must equal 1.")
        if self.split_mode == "leave_season_out" and not self.held_out_season:
            raise ValueError("held_out_season is required for leave_season_out.")
        if self.split_mode == "cross_site":
            total = self.target_calibration_pool_ratio + self.target_valid_ratio + self.target_test_ratio
            if abs(total - 1.0) > 1e-6:
                raise ValueError("Target pool/valid/test ratios must equal 1.")
            if self.target_fraction > self.target_calibration_pool_ratio + 1e-9:
                raise ValueError(
                    "target_fraction is defined relative to all target samples and cannot exceed "
                    "target_calibration_pool_ratio."
                )


def load_manifest(path: str | Path) -> dict[str, SiteSpec]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    sites_obj = raw.get("sites", raw)
    return {name: SiteSpec.from_dict({"name": name, **spec}) for name, spec in sites_obj.items()}


def load_experiment_file(path: str | Path) -> list[ExperimentConfig]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    items = raw["experiments"] if isinstance(raw, dict) and "experiments" in raw else raw
    if isinstance(items, dict):
        items = [items]
    configs = [ExperimentConfig.from_dict(item) for item in items]
    for cfg in configs:
        cfg.validate()
    return configs
