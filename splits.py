from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from sklearn.decomposition import PCA

from .config import ExperimentConfig
from .data import SampleRef, SiteStore, refs_from_indices


@dataclass
class SplitBundle:
    train: list[SampleRef]
    valid: list[SampleRef]
    test: list[SampleRef]
    target_calibration_pool: list[SampleRef]
    metadata: dict


def _ratio_counts(n: int, ratios: Sequence[float]) -> list[int]:
    raw = np.asarray(ratios, dtype=float) * n
    counts = np.floor(raw).astype(int)
    remainder = n - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    return counts.tolist()


def _apply_gap(
    store: SiteStore,
    train: np.ndarray,
    valid: np.ndarray,
    test: np.ndarray,
    gap_hours: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if gap_hours <= 0:
        return train, valid, test
    if store.timestamps is None:
        gap = int(round(gap_hours))
        train = train[:-gap] if gap < len(train) else np.empty(0, dtype=np.int64)
        valid = valid[gap:-gap] if 2 * gap < len(valid) else np.empty(0, dtype=np.int64)
        test = test[gap:] if gap < len(test) else np.empty(0, dtype=np.int64)
        return train, valid, test

    delta = np.timedelta64(int(round(gap_hours * 3600)), "s")
    if len(train) and len(valid):
        boundary = store.timestamps[valid[0]]
        train = train[store.timestamps[train] < boundary - delta]
        valid = valid[store.timestamps[valid] >= boundary + delta]
    if len(valid) and len(test):
        boundary = store.timestamps[test[0]]
        valid = valid[store.timestamps[valid] < boundary - delta]
        test = test[store.timestamps[test] >= boundary + delta]
    return train, valid, test


def _single_site_split(store: SiteStore, valid_indices: np.ndarray, cfg: ExperimentConfig) -> SplitBundle:
    rng = np.random.default_rng(cfg.seed)
    site = store.spec.name

    if cfg.split_mode == "random":
        ordered = rng.permutation(valid_indices)
        n_train, n_valid, n_test = _ratio_counts(
            len(ordered), [cfg.train_ratio, cfg.valid_ratio, cfg.test_ratio]
        )
        train = ordered[:n_train]
        valid = ordered[n_train:n_train + n_valid]
        test = ordered[n_train + n_valid:n_train + n_valid + n_test]

    elif cfg.split_mode == "blocked_time":
        ordered = store.chronological_order(valid_indices)
        n_train, n_valid, n_test = _ratio_counts(
            len(ordered), [cfg.train_ratio, cfg.valid_ratio, cfg.test_ratio]
        )
        train = ordered[:n_train]
        valid = ordered[n_train:n_train + n_valid]
        test = ordered[n_train + n_valid:n_train + n_valid + n_test]
        train, valid, test = _apply_gap(store, train, valid, test, cfg.temporal_gap_hours)

    elif cfg.split_mode == "rolling_time":
        ordered = store.chronological_order(valid_indices)
        n = len(ordered)
        train_end = int(math.floor(cfg.rolling_initial_train_ratio * n))
        valid_n = max(1, int(math.floor(cfg.rolling_valid_ratio * n)))
        test_n = max(1, int(math.floor(cfg.rolling_test_ratio * n)))
        step_n = max(1, int(math.floor(cfg.rolling_step_ratio * n)))
        train_end += cfg.rolling_fold * step_n
        valid_start = train_end
        valid_end = valid_start + valid_n
        test_end = valid_end + test_n
        if test_end > n:
            raise ValueError(
                f"rolling_fold={cfg.rolling_fold} exceeds available data: test_end={test_end}, n={n}"
            )
        train = ordered[:train_end]
        valid = ordered[valid_start:valid_end]
        test = ordered[valid_end:test_end]
        train, valid, test = _apply_gap(store, train, valid, test, cfg.temporal_gap_hours)

    elif cfg.split_mode == "leave_season_out":
        if store.seasons is None:
            raise ValueError("leave_season_out requires timestamps_path or seasons_path")
        season_values = np.char.lower(np.asarray(store.seasons, dtype=str))
        held = cfg.held_out_season.lower()
        test = valid_indices[season_values[valid_indices] == held]
        remaining = valid_indices[season_values[valid_indices] != held]
        remaining = store.chronological_order(remaining)
        n_valid = max(1, int(round(cfg.valid_ratio * len(remaining))))
        train = remaining[:-n_valid]
        valid = remaining[-n_valid:]
        test = store.chronological_order(test)
        if len(test) == 0:
            raise ValueError(f"No samples found for held_out_season={cfg.held_out_season}")

    else:
        raise ValueError(f"Unsupported single-site split_mode={cfg.split_mode}")

    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError(f"Empty split generated: train={len(train)}, valid={len(valid)}, test={len(test)}")

    return SplitBundle(
        train=refs_from_indices(site, train),
        valid=refs_from_indices(site, valid),
        test=refs_from_indices(site, test),
        target_calibration_pool=[],
        metadata={
            "mode": cfg.split_mode,
            "site": site,
            "train_n": len(train),
            "valid_n": len(valid),
            "test_n": len(test),
        },
    )


def _partition_target(
    store: SiteStore,
    indices: np.ndarray,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cfg.target_partition_mode == "blocked_time":
        ordered = store.chronological_order(indices)
    else:
        rng = np.random.default_rng(cfg.seed + 1009)
        ordered = rng.permutation(indices)

    n_pool, n_valid, n_test = _ratio_counts(
        len(ordered),
        [cfg.target_calibration_pool_ratio, cfg.target_valid_ratio, cfg.target_test_ratio],
    )
    pool = ordered[:n_pool]
    valid = ordered[n_pool:n_pool + n_valid]
    test = ordered[n_pool + n_valid:n_pool + n_valid + n_test]
    return pool, valid, test


def _summary_features(store: SiteStore, pool: np.ndarray, input_mode: str) -> np.ndarray:
    """Unlabelled target features for representative nested selection."""
    rows = []
    meteo_cols, _ = store.selected_meteo_columns(input_mode)
    for idx in pool:
        vm = store.valid_mask_for_index(int(idx))
        x = np.asarray(store.x[int(idx)], dtype=np.float32)
        if vm.any():
            mean_spec = x[vm].mean(axis=0)
            count = float(vm.sum())
        else:
            mean_spec = np.zeros(x.shape[-1], dtype=np.float32)
            count = 0.0
        meteo = np.asarray(store.m[int(idx), meteo_cols], dtype=np.float32) if meteo_cols else np.empty(0)
        rows.append(np.concatenate([mean_spec, meteo, np.asarray([np.log1p(count)], dtype=np.float32)]))
    matrix = np.stack(rows).astype(np.float64)
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    matrix = (matrix - mean) / std
    n_comp = min(32, matrix.shape[0] - 1, matrix.shape[1])
    if n_comp >= 2:
        matrix = PCA(n_components=n_comp, random_state=0).fit_transform(matrix)
    return matrix


def _farthest_point_order(features: np.ndarray) -> np.ndarray:
    n = len(features)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    centroid = features.mean(axis=0)
    first = int(np.argmin(((features - centroid) ** 2).sum(axis=1)))
    order = [first]
    min_dist = ((features - features[first]) ** 2).sum(axis=1)
    min_dist[first] = -np.inf
    for _ in range(1, n):
        nxt = int(np.argmax(min_dist))
        order.append(nxt)
        dist = ((features - features[nxt]) ** 2).sum(axis=1)
        min_dist = np.minimum(min_dist, dist)
        min_dist[order] = -np.inf
    return np.asarray(order, dtype=np.int64)


def _target_sampling_order(
    store: SiteStore,
    pool: np.ndarray,
    cfg: ExperimentConfig,
) -> np.ndarray:
    if cfg.target_sampling == "random":
        rng = np.random.default_rng(cfg.seed + 2027)
        return rng.permutation(pool)
    if cfg.target_sampling == "chronological":
        return store.chronological_order(pool)
    if cfg.target_sampling == "representative":
        features = _summary_features(store, pool, cfg.input_mode)
        local_order = _farthest_point_order(features)
        return pool[local_order]
    raise ValueError(f"Unknown target_sampling={cfg.target_sampling}")


def _cross_site_split(
    source_store: SiteStore,
    source_valid: np.ndarray,
    target_store: SiteStore,
    target_valid: np.ndarray,
    cfg: ExperimentConfig,
    source_replay_candidates: np.ndarray | None = None,
) -> SplitBundle:
    pool, valid_idx, test_idx = _partition_target(target_store, target_valid, cfg)
    ranked_pool = _target_sampling_order(target_store, pool, cfg)

    requested_n = int(round(cfg.target_fraction * len(target_valid)))
    if cfg.target_fraction > 0:
        requested_n = max(1, requested_n)
    if requested_n > len(pool):
        raise ValueError(f"Requested {requested_n} target labels but calibration pool contains {len(pool)}")
    labeled = ranked_pool[:requested_n]

    if cfg.tuning_mode == "zero_shot":
        train_refs: list[SampleRef] = []
    else:
        train_refs = refs_from_indices(target_store.spec.name, labeled)

    replay_n = 0
    if cfg.replay_source and cfg.source_replay_ratio > 0 and len(labeled) > 0:
        candidates = source_valid if source_replay_candidates is None else np.intersect1d(
            source_valid, np.asarray(source_replay_candidates, dtype=np.int64)
        )
        replay_n = min(len(candidates), int(round(cfg.source_replay_ratio * len(labeled))))
        rng = np.random.default_rng(cfg.seed + 3037)
        replay = rng.choice(candidates, size=replay_n, replace=False)
        train_refs.extend(refs_from_indices(source_store.spec.name, replay))

    if cfg.tuning_mode != "zero_shot" and len(train_refs) == 0:
        raise ValueError("Fine-tuning/scratch cross-site experiment has no target training samples.")

    return SplitBundle(
        train=train_refs,
        valid=refs_from_indices(target_store.spec.name, valid_idx),
        test=refs_from_indices(target_store.spec.name, test_idx),
        target_calibration_pool=refs_from_indices(target_store.spec.name, pool),
        metadata={
            "mode": "cross_site",
            "source_site": source_store.spec.name,
            "target_site": target_store.spec.name,
            "target_total_n": len(target_valid),
            "calibration_pool_n": len(pool),
            "target_labeled_n": len(labeled),
            "target_valid_n": len(valid_idx),
            "target_test_n": len(test_idx),
            "target_sampling": cfg.target_sampling,
            "source_replay_n": replay_n,
        },
    )


def build_split(
    stores: dict[str, SiteStore],
    valid_indices: dict[str, np.ndarray],
    cfg: ExperimentConfig,
    source_replay_candidates: np.ndarray | None = None,
) -> SplitBundle:
    if cfg.split_mode == "cross_site":
        return _cross_site_split(
            stores[cfg.source_site],
            valid_indices[cfg.source_site],
            stores[cfg.target_site],
            valid_indices[cfg.target_site],
            cfg,
            source_replay_candidates=source_replay_candidates,
        )
    return _single_site_split(stores[cfg.source_site], valid_indices[cfg.source_site], cfg)
