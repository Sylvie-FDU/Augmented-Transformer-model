from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import ExperimentConfig, SiteSpec
from .data import (
    NormalizationState,
    SiteStore,
    UnifiedParticleDataset,
    fit_normalization,
    particle_collate,
)
from .engine import Trainer, evaluate, save_metric_result, set_seed
from .losses import build_loss
from .modeling import build_model, configure_trainable_parameters, load_checkpoint_flexible
from .splits import SplitBundle, build_split


def _make_loader(dataset, cfg: ExperimentConfig, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=shuffle,
        num_workers=cfg.training.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.training.num_workers > 0,
        collate_fn=particle_collate,
    )


def _extract_train_labels(
    stores: dict[str, SiteStore], split: SplitBundle, normalize_targets: bool
) -> np.ndarray:
    labels = np.stack([
        np.asarray(stores[ref.site].y[ref.index], dtype=np.float32).reshape(-1)
        for ref in split.train
    ])
    if normalize_targets:
        labels = np.clip(labels, 0.0, None)
        denom = labels.sum(axis=1, keepdims=True)
        if np.any(denom <= 0):
            raise ValueError("At least one training target has a non-positive component sum.")
        labels = labels / denom
    return labels


def _normalization_from_checkpoint(checkpoint: dict[str, Any]) -> NormalizationState | None:
    obj = checkpoint.get("normalization") if isinstance(checkpoint, dict) else None
    if not obj:
        return None
    return NormalizationState(
        meteo_names=[str(x) for x in obj["meteo_names"]],
        mean=np.asarray(obj["mean"], dtype=np.float32),
        std=np.asarray(obj["std"], dtype=np.float32),
    )


def _choose_normalization(
    stores: dict[str, SiteStore],
    split: SplitBundle,
    cfg: ExperimentConfig,
    checkpoint_obj: dict[str, Any] | None,
) -> NormalizationState:
    if cfg.input_mode == "spectra_only":
        return NormalizationState([], np.zeros(1, np.float32), np.ones(1, np.float32))

    if cfg.meteo_norm_mode == "source_checkpoint":
        state = _normalization_from_checkpoint(checkpoint_obj or {})
        if state is not None:
            return state
        if cfg.legacy_norm_stats_path:
            return NormalizationState.from_npz(cfg.legacy_norm_stats_path)
        raise ValueError(
            "source_checkpoint normalization requested, but checkpoint has no normalization state. "
            "Use a checkpoint produced by this framework or provide legacy_norm_stats_path."
        )

    if cfg.meteo_norm_mode == "target_calibration":
        target_refs = [ref for ref in split.train if ref.site == cfg.target_site]
        if not target_refs:
            raise ValueError("target_calibration normalization requires labeled target training samples.")
        return fit_normalization(stores, target_refs, cfg.input_mode)

    return fit_normalization(stores, split.train, cfg.input_mode)


def _save_refs(path: Path, refs) -> None:
    pd.DataFrame(
        {"site": [r.site for r in refs], "original_index": [r.index for r in refs]}
    ).to_csv(path, index=False)




def _source_replay_candidates_from_checkpoint(cfg: ExperimentConfig) -> np.ndarray | None:
    if not cfg.checkpoint_path:
        return None
    candidate_file = Path(cfg.checkpoint_path).resolve().parent / "train_indices.csv"
    if not candidate_file.exists():
        return None
    df = pd.read_csv(candidate_file)
    if not {"site", "original_index"}.issubset(df.columns):
        return None
    rows = df[df["site"].astype(str) == cfg.source_site]
    if rows.empty:
        return None
    return rows["original_index"].to_numpy(dtype=np.int64)

def run_experiment(site_specs: dict[str, SiteSpec], cfg: ExperimentConfig) -> dict[str, Any]:
    cfg.validate()
    set_seed(cfg.seed)

    required_sites = {cfg.source_site}
    if cfg.target_site:
        required_sites.add(cfg.target_site)
    missing = required_sites - set(site_specs)
    if missing:
        raise KeyError(f"Sites absent from manifest: {sorted(missing)}")

    stores = {name: SiteStore(site_specs[name]) for name in required_sites}
    valid_indices = {
        name: store.valid_indices(cfg.min_valid_particles)
        for name, store in stores.items()
    }
    source_replay_candidates = _source_replay_candidates_from_checkpoint(cfg)
    split = build_split(stores, valid_indices, cfg, source_replay_candidates=source_replay_candidates)

    output_dir = Path(cfg.output_root) / cfg.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2, ensure_ascii=False)
    with open(output_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(split.metadata, f, indent=2, ensure_ascii=False)
    _save_refs(output_dir / "train_indices.csv", split.train)
    _save_refs(output_dir / "valid_indices.csv", split.valid)
    _save_refs(output_dir / "test_indices.csv", split.test)
    _save_refs(output_dir / "target_calibration_pool_indices.csv", split.target_calibration_pool)

    d_meteo = 1 if cfg.input_mode == "spectra_only" else len(stores[cfg.source_site].selected_meteo_columns(cfg.input_mode)[1])
    model = build_model(cfg, d_meteo=d_meteo)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    checkpoint_obj: dict[str, Any] | None = None
    if cfg.init_mode == "pretrained":
        checkpoint_obj = load_checkpoint_flexible(model, cfg.checkpoint_path, map_location=device)
        checkpoint_input_mode = checkpoint_obj.get("input_mode") if isinstance(checkpoint_obj, dict) else None
        if checkpoint_input_mode and checkpoint_input_mode != cfg.input_mode:
            raise ValueError(
                f"Checkpoint input_mode={checkpoint_input_mode}, experiment input_mode={cfg.input_mode}. "
                "Train a source checkpoint with the same input ablation."
            )

    parameter_counts = configure_trainable_parameters(model, cfg.tuning_mode)
    with open(output_dir / "parameter_counts.json", "w", encoding="utf-8") as f:
        json.dump(parameter_counts, f, indent=2)

    norm_state = _choose_normalization(stores, split, cfg, checkpoint_obj)
    norm_state.to_npz(output_dir / "normalization_stats.npz")

    valid_ds = UnifiedParticleDataset(stores, split.valid, cfg.input_mode, norm_state, cfg.normalize_targets)
    test_ds = UnifiedParticleDataset(stores, split.test, cfg.input_mode, norm_state, cfg.normalize_targets)
    valid_loader = _make_loader(valid_ds, cfg, shuffle=False)
    test_loader = _make_loader(test_ds, cfg, shuffle=False)

    if cfg.tuning_mode != "zero_shot":
        train_ds = UnifiedParticleDataset(stores, split.train, cfg.input_mode, norm_state, cfg.normalize_targets)
        train_loader = _make_loader(train_ds, cfg, shuffle=True)
        train_labels = _extract_train_labels(stores, split, cfg.normalize_targets)
        loss_fn, loss_state = build_loss(train_labels, cfg.training)
        with open(output_dir / "loss_state.json", "w", encoding="utf-8") as f:
            json.dump({"backend": loss_state.backend, **loss_state.metadata}, f, indent=2)

        trainer = Trainer(
            model=model,
            cfg=cfg,
            loss_fn=loss_fn,
            loss_state=loss_state,
            output_dir=output_dir,
            normalization=norm_state,
            split_metadata=split.metadata,
            device=device,
        )
        best_path = trainer.fit(train_loader, valid_loader)
        load_checkpoint_flexible(model, best_path, map_location=device)

    valid_metrics, valid_predictions = evaluate(
        model, valid_loader, cfg.component_names, cfg.training.temperature, device
    )
    test_metrics, test_predictions = evaluate(
        model, test_loader, cfg.component_names, cfg.training.temperature, device
    )
    save_metric_result(valid_metrics, "valid", output_dir)
    save_metric_result(test_metrics, "test", output_dir)
    valid_predictions.to_csv(output_dir / "valid_predictions.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    result = {
        "experiment": cfg.experiment_name,
        "seed": cfg.seed,
        "split_mode": cfg.split_mode,
        "init_mode": cfg.init_mode,
        "tuning_mode": cfg.tuning_mode,
        "target_fraction": cfg.target_fraction,
        "target_sampling": cfg.target_sampling,
        "input_mode": cfg.input_mode,
        "train_n": len(split.train),
        "valid_n": len(split.valid),
        "test_n": len(split.test),
        "test_r2": test_metrics.summary["r2"],
        "test_mae": test_metrics.summary["mae"],
        "test_mape": test_metrics.summary["mape"],
        "test_cosine_similarity": test_metrics.summary["cosine_similarity"],
        **parameter_counts,
    }
    with open(output_dir / "result_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result
