"""Funções vetoriais de métricas de predição, ranking e além da acurácia."""

from __future__ import annotations

import numpy as np


def compute_rating_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calcula MAE e RMSE sobre pares avaliados."""
    if len(y_true) == 0:
        return {"mae": float("nan"), "rmse": float("nan")}
    err = y_true.astype(np.float64) - y_pred.astype(np.float64)
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
    }


def compute_ild_batch(topk_indices: np.ndarray, item_features_l2: np.ndarray, k: int) -> np.ndarray:
    """Calcula ILD@k (distância média de cosseno 1 - cos) usando identidade algébrica O(B*k*D)."""
    if k < 2:
        return np.zeros(len(topk_indices), dtype=np.float64)
    vecs = item_features_l2[topk_indices[:, :k]]  # (B, k, D)
    sum_vec = vecs.sum(axis=1)
    sq_sum = (sum_vec * sum_vec).sum(axis=1)
    self_sq = (vecs * vecs).sum(axis=(1, 2))
    mean_cos = (sq_sum - self_sq) / (k * (k - 1))
    return 1.0 - mean_cos


def gini_index(counts: np.ndarray) -> float:
    """Calcula o índice de Gini sobre a distribuição de contagens em todo o catálogo."""
    total = counts.sum()
    n = len(counts)
    if n == 0 or total == 0:
        return 0.0
    sorted_c = np.sort(counts.astype(np.float64))
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * sorted_c) / (n * total)) - (n + 1.0) / n)


def compute_aggregate_diversity(topk_indices: np.ndarray, n_items: int, k: int = 10) -> dict[str, float]:
    """Calcula cobertura de catálogo, entropia de Shannon (bits) e Gini em Top-k."""
    if len(topk_indices) == 0:
        return {f"coverage@{k}": 0.0, f"entropy@{k}": 0.0, f"gini@{k}": 0.0}
    recs = topk_indices[:, :k].ravel()
    counts = np.bincount(recs, minlength=n_items)
    nonzero = counts[counts > 0]
    probs = nonzero / counts.sum()
    return {
        f"coverage@{k}": float(len(nonzero) / n_items),
        f"entropy@{k}": float(-np.sum(probs * np.log2(probs))),
        f"gini@{k}": gini_index(counts),
    }
