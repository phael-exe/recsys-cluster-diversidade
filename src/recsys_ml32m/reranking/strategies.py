"""Algoritmos de reordenação Top-K sem cluster vs. guiados por clusters (MMR, SMMR e Cotas)."""

from __future__ import annotations

from typing import Literal

import numpy as np


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    s_min = float(scores.min())
    s_max = float(scores.max())
    if s_max - s_min < 1e-12:
        return np.ones_like(scores, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min)).astype(np.float32)


def rerank_no_cluster(
    cand_items: np.ndarray,
    cand_scores: np.ndarray,
    item_clusters: np.ndarray | None = None,
    top_k: int = 10,
) -> np.ndarray:
    """Baseline padrão sem diversificação por clusters."""
    return cand_items[:top_k].astype(np.int32)


def _compute_mmr_step_utilities(
    rel_norm: np.ndarray,
    cand_clusters: np.ndarray,
    selected_mask: np.ndarray,
    cluster_counts: np.ndarray,
    n_selected: int,
    lam: float,
    penalty_mode: Literal["count", "binary"] = "count",
) -> np.ndarray:
    """Calcula utilidade vetorial MMR = lam * rel - (1 - lam) * penalidade_de_cluster."""
    if n_selected == 0 or lam >= 1.0 - 1e-12:
        return np.where(selected_mask, -np.inf, rel_norm)

    if penalty_mode == "binary":
        penalties = (cluster_counts[cand_clusters] > 0).astype(np.float32)
    elif penalty_mode == "count":
        penalties = cluster_counts[cand_clusters] * np.float32(1.0 / float(n_selected))
    else:
        raise ValueError(f"Modo de penalidade inválido: {penalty_mode}")

    utils = lam * rel_norm - (1.0 - lam) * penalties
    utils[selected_mask] = -np.inf
    return utils


def rerank_mmr_cluster(
    cand_items: np.ndarray,
    cand_scores: np.ndarray,
    item_clusters: np.ndarray,
    top_k: int = 10,
    lam: float = 0.5,
    penalty_mode: Literal["count", "binary"] = "count",
) -> np.ndarray:
    """Reordenação gulosa MMR guiada por clusters variando `lam` em [0, 1]."""
    n_cand = len(cand_items)
    eff_k = min(top_k, n_cand)
    if eff_k == 0:
        return np.empty(0, dtype=np.int32)
    if lam >= 1.0 - 1e-12:
        return cand_items[:eff_k].astype(np.int32)

    rel_norm = _normalize_scores(cand_scores)
    cand_clusters = item_clusters[cand_items]
    cluster_counts = np.zeros(int(cand_clusters.max()) + 1, dtype=np.float32)
    selected_mask = np.zeros(n_cand, dtype=bool)
    chosen = np.empty(eff_k, dtype=np.int32)

    for step in range(eff_k):
        utils = _compute_mmr_step_utilities(
            rel_norm, cand_clusters, selected_mask, cluster_counts, step, lam=lam, penalty_mode=penalty_mode
        )
        best_pos = int(np.argmax(utils))
        selected_mask[best_pos] = True
        chosen[step] = cand_items[best_pos]
        cluster_counts[cand_clusters[best_pos]] += 1.0

    return chosen


def rerank_smmr_cluster(
    cand_items: np.ndarray,
    cand_scores: np.ndarray,
    item_clusters: np.ndarray,
    top_k: int = 10,
    lam: float = 0.5,
    temperature: float = 0.15,
    penalty_mode: Literal["count", "binary"] = "count",
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sampling-Based MMR (inspirado em Liakhnovich et al., SIGIR 2025) via Softmax."""
    n_cand = len(cand_items)
    eff_k = min(top_k, n_cand)
    if eff_k == 0:
        return np.empty(0, dtype=np.int32)

    generator = rng if rng is not None else np.random.default_rng(42)
    rel_norm = _normalize_scores(cand_scores)
    cand_clusters = item_clusters[cand_items]
    cluster_counts = np.zeros(int(cand_clusters.max()) + 1, dtype=np.float32)
    selected_mask = np.zeros(n_cand, dtype=bool)
    chosen = np.empty(eff_k, dtype=np.int32)
    inv_temp = 1.0 / max(temperature, 1e-4)

    for step in range(eff_k):
        utils = _compute_mmr_step_utilities(
            rel_norm, cand_clusters, selected_mask, cluster_counts, step, lam=lam, penalty_mode=penalty_mode
        )
        avail_idx = np.flatnonzero(~selected_mask)
        logits = utils[avail_idx] * inv_temp
        logits = logits - logits.max()
        probs = np.exp(logits)
        probs_sum = float(probs.sum())
        if not np.isfinite(probs_sum) or probs_sum <= 0.0:
            picked_pos = int(avail_idx[0])
        else:
            probs = probs / probs_sum
            picked_pos = int(generator.choice(avail_idx, p=probs))

        selected_mask[picked_pos] = True
        chosen[step] = cand_items[picked_pos]
        cluster_counts[cand_clusters[picked_pos]] += 1.0

    return chosen


def rerank_cluster_quota(
    cand_items: np.ndarray,
    cand_scores: np.ndarray,
    item_clusters: np.ndarray,
    top_k: int = 10,
    max_per_cluster: int = 2,
) -> np.ndarray:
    """Cotas por cluster: limita a `max_per_cluster` filmes do mesmo grupo no Top-K."""
    n_cand = len(cand_items)
    eff_k = min(top_k, n_cand)
    if eff_k == 0:
        return np.empty(0, dtype=np.int32)

    cand_clusters = item_clusters[cand_items]
    cluster_counts = np.zeros(int(cand_clusters.max()) + 1, dtype=np.int32)
    selected: list[int] = []
    overflow: list[int] = []

    for idx in range(n_cand):
        cid = int(cand_clusters[idx])
        if cluster_counts[cid] < max_per_cluster:
            selected.append(int(cand_items[idx]))
            cluster_counts[cid] += 1
            if len(selected) == eff_k:
                break
        else:
            overflow.append(int(cand_items[idx]))

    if len(selected) < eff_k:
        selected.extend(overflow[: eff_k - len(selected)])

    return np.array(selected, dtype=np.int32)
