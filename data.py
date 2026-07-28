from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import METEO_GROUPS, SiteSpec


@dataclass(frozen=True)
class SampleRef:
    site: str
    index: int


@dataclass
class NormalizationState:
    meteo_names: list[str]
    mean: np.ndarray
    std: np.ndarray

    def to_npz(self, path: str | Path) -> None:
        np.savez(
            path,
            meteo_names=np.asarray(self.meteo_names, dtype=object),
            mean=self.mean.astype(np.float32),
            std=self.std.astype(np.float32),
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> "NormalizationState":
        obj = np.load(path, allow_pickle=True)
        return cls(
            meteo_names=[str(x) for x in obj["meteo_names"].tolist()],
            mean=np.asarray(obj["mean"], dtype=np.float32),
            std=np.asarray(obj["std"], dtype=np.float32),
        )


class SiteStore:
    """Memory-mapped site data. No sample is dropped inside this class."""

    def __init__(self, spec: SiteSpec):
        self.spec = spec
        self.x = np.load(spec.feat_path, mmap_mode="r")
        self.m = np.load(spec.meteo_path, mmap_mode="r")
        self.y = np.load(spec.label_path, mmap_mode="r")
        self.mask = np.load(spec.mask_path, mmap_mode="r") if spec.mask_path else None

        if self.m.ndim == 3 and self.m.shape[1] == 1:
            self.m = self.m[:, 0, :]
        if self.y.ndim == 3 and self.y.shape[1] == 1:
            self.y = self.y[:, 0, :]
        elif self.y.ndim == 2:
            pass
        else:
            self.y = np.squeeze(self.y)

        n = self.x.shape[0]
        if self.m.shape[0] != n or self.y.shape[0] != n:
            raise ValueError(f"Length mismatch at site {spec.name}: x={n}, meteo={self.m.shape[0]}, y={self.y.shape[0]}")
        if self.mask is not None and self.mask.shape[0] != n:
            raise ValueError(f"Mask length mismatch at site {spec.name}")
        if self.m.shape[-1] != len(spec.meteo_names):
            raise ValueError(
                f"Site {spec.name}: meteo columns={self.m.shape[-1]} but meteo_names={len(spec.meteo_names)}"
            )

        self.timestamps = self._load_optional_vector(spec.timestamps_path, n, "timestamps")
        self.seasons = self._load_optional_vector(spec.seasons_path, n, "seasons")
        if self.timestamps is not None:
            self.timestamps = self._parse_timestamps(self.timestamps)
        if self.seasons is None and self.timestamps is not None:
            self.seasons = np.asarray([self._season_from_month(ts.astype("datetime64[M]").astype(int) % 12 + 1)
                                       for ts in self.timestamps], dtype=object)

    @staticmethod
    def _load_optional_vector(path: str | None, n: int, name: str) -> np.ndarray | None:
        if path is None:
            return None
        p = Path(path)
        if p.suffix.lower() == ".npy":
            arr = np.load(p, allow_pickle=True)
        elif p.suffix.lower() in {".csv", ".txt"}:
            arr = np.genfromtxt(p, delimiter=",", dtype=str)
            if arr.ndim > 1:
                arr = arr[:, -1]
        else:
            raise ValueError(f"Unsupported {name} file: {path}")
        arr = np.asarray(arr).reshape(-1)
        if len(arr) != n:
            raise ValueError(f"{name} length mismatch: {len(arr)} != {n}")
        return arr

    @staticmethod
    def _parse_timestamps(values: np.ndarray) -> np.ndarray:
        try:
            return values.astype("datetime64[ns]")
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamps must be numpy datetime64-compatible ISO strings") from exc

    @staticmethod
    def _season_from_month(month: int) -> str:
        if month in (12, 1, 2):
            return "winter"
        if month in (3, 4, 5):
            return "spring"
        if month in (6, 7, 8):
            return "summer"
        return "autumn"

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[0])

    def valid_mask_for_index(self, idx: int) -> np.ndarray:
        if self.mask is not None:
            return np.asarray(self.mask[idx], dtype=bool)
        return np.abs(np.asarray(self.x[idx])).sum(axis=-1) > 0

    def valid_indices(self, min_valid_particles: int, chunk_size: int = 256) -> np.ndarray:
        if min_valid_particles <= 0:
            return np.arange(self.n_samples, dtype=np.int64)
        keep: list[np.ndarray] = []
        for start in range(0, self.n_samples, chunk_size):
            end = min(start + chunk_size, self.n_samples)
            if self.mask is not None:
                counts = np.asarray(self.mask[start:end], dtype=bool).sum(axis=1)
            else:
                chunk = np.asarray(self.x[start:end])
                counts = (np.abs(chunk).sum(axis=-1) > 0).sum(axis=1)
            local = np.flatnonzero(counts >= min_valid_particles) + start
            keep.append(local.astype(np.int64))
        return np.concatenate(keep) if keep else np.empty(0, dtype=np.int64)

    def selected_meteo_columns(self, input_mode: str) -> tuple[list[int], list[str]]:
        names = METEO_GROUPS[input_mode]
        if not names:
            return [], []
        missing = [name for name in names if name not in self.spec.meteo_names]
        if missing:
            raise ValueError(f"Site {self.spec.name} misses meteorological columns: {missing}")
        indices = [self.spec.meteo_names.index(name) for name in names]
        return indices, names

    def chronological_order(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if self.timestamps is None:
            return np.sort(indices)
        order = np.argsort(self.timestamps[indices], kind="stable")
        return indices[order]


class UnifiedParticleDataset(Dataset):
    def __init__(
        self,
        stores: dict[str, SiteStore],
        refs: Sequence[SampleRef],
        input_mode: str,
        norm_state: NormalizationState,
        normalize_targets: bool = True,
    ):
        self.stores = stores
        self.refs = list(refs)
        self.input_mode = input_mode
        self.norm_state = norm_state
        self.normalize_targets = normalize_targets

        # All sites must map to the same selected meteorological names.
        for store in stores.values():
            _, selected_names = store.selected_meteo_columns(input_mode)
            if selected_names != norm_state.meteo_names:
                raise ValueError(
                    f"Meteorological feature order mismatch at {store.spec.name}: "
                    f"{selected_names} != {norm_state.meteo_names}"
                )

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, item: int):
        ref = self.refs[item]
        store = self.stores[ref.site]
        idx = ref.index

        x = np.asarray(store.x[idx], dtype=np.float32).copy()
        y = np.asarray(store.y[idx], dtype=np.float32).reshape(-1).copy()
        if self.normalize_targets:
            y = np.clip(y, 0.0, None)
            total = float(y.sum())
            if total <= 0:
                raise ValueError(f"Non-positive target sum at site={ref.site}, index={idx}")
            y = y / total
        vm = store.valid_mask_for_index(idx).copy()

        meteo_cols, _ = store.selected_meteo_columns(self.input_mode)
        if meteo_cols:
            m = np.asarray(store.m[idx, meteo_cols], dtype=np.float32).reshape(-1)
            m = (m - self.norm_state.mean) / self.norm_state.std
        else:
            # Existing model requires a meteorological tensor. A single zero channel
            # preserves the spectra-only path while keeping fusion residuals active.
            m = np.zeros(1, dtype=np.float32)

        return (
            torch.from_numpy(x),
            torch.from_numpy(m.copy()),
            torch.from_numpy(y),
            torch.from_numpy(vm.astype(bool)),
            ref.site,
            int(idx),
        )


def particle_collate(batch):
    """Pad particle dimension N dynamically so sites may use different N maxima."""
    xs, ms, ys, masks, sites, indices = zip(*batch)
    max_n = max(x.shape[0] for x in xs)
    feat_dim = xs[0].shape[-1]
    if any(x.shape[-1] != feat_dim for x in xs):
        raise ValueError("All sites must use the same spectral feature dimension.")

    x_out = torch.zeros(len(batch), max_n, feat_dim, dtype=torch.float32)
    mask_out = torch.zeros(len(batch), max_n, dtype=torch.bool)
    for i, (x, mask) in enumerate(zip(xs, masks)):
        n = x.shape[0]
        x_out[i, :n] = x
        mask_out[i, :n] = mask

    return (
        x_out,
        torch.stack(ms),
        torch.stack(ys),
        mask_out,
        list(sites),
        torch.tensor(indices, dtype=torch.long),
    )


def fit_normalization(
    stores: dict[str, SiteStore],
    refs: Sequence[SampleRef],
    input_mode: str,
) -> NormalizationState:
    if not refs:
        raise ValueError("Cannot fit normalization without training references.")
    first_store = stores[refs[0].site]
    _, selected_names = first_store.selected_meteo_columns(input_mode)
    if not selected_names:
        return NormalizationState(meteo_names=[], mean=np.zeros(1, np.float32), std=np.ones(1, np.float32))

    rows = []
    for ref in refs:
        store = stores[ref.site]
        cols, names = store.selected_meteo_columns(input_mode)
        if names != selected_names:
            raise ValueError(f"Meteo order mismatch at {ref.site}")
        rows.append(np.asarray(store.m[ref.index, cols], dtype=np.float64))
    matrix = np.stack(rows)
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    near_zero = std < 1e-6
    if near_zero.any():
        warnings.warn(f"Near-zero meteo std for {[selected_names[i] for i in np.flatnonzero(near_zero)]}")
        std[near_zero] = 1.0
    return NormalizationState(selected_names, mean.astype(np.float32), std.astype(np.float32))


def refs_from_indices(site: str, indices: Iterable[int]) -> list[SampleRef]:
    return [SampleRef(site, int(i)) for i in indices]
