from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score


@dataclass
class MetricResult:
    summary: dict
    per_component: list[dict]


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        return float(r2_score(y_true, y_pred))
    except ValueError:
        return float("nan")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, component_names: list[str]) -> MetricResult:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    overall_r2 = safe_r2(y_true, y_pred)
    summary = {
        "r2": overall_r2,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
        "cosine_similarity": float(np.mean(
            np.sum(y_true * y_pred, axis=1)
            / (np.linalg.norm(y_true, axis=1) * np.linalg.norm(y_pred, axis=1) + 1e-12)
        )),
    }
    rows = []
    for i, name in enumerate(component_names):
        rows.append({
            "component": name,
            "r2": safe_r2(y_true[:, i], y_pred[:, i]),
            "mae": float(mean_absolute_error(y_true[:, i], y_pred[:, i])),
            "bias": float(np.mean(y_pred[:, i] - y_true[:, i])),
        })
    return MetricResult(summary=summary, per_component=rows)
