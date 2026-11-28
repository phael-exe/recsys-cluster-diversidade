"""Algoritmos não supervisionados de clusterização de filmes na escala ML-32M."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import normalize

from recsys_ml32m.data import PreparedDataset


@dataclass
class ClusteringResult:
    """Resultado padronizado de uma execução de clusterização sobre os `n_items` filmes."""

    name: str
    labels: np.ndarray
    n_clusters: int
    fit_sec: float
    metadata: dict = field(default_factory=dict)

    def save(self, path_prefix) -> None:
        from pathlib import Path
        import json

        out = Path(path_prefix)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out.with_suffix(".npy"), self.labels.astype(np.int32))
        meta = {
            "name": self.name,
            "n_items": int(len(self.labels)),
            "n_clusters": int(self.n_clusters),
            "fit_sec": self.fit_sec,
            **self.metadata,
        }
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def _canonicalize_labels(raw_labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Remapeia rótulos para `0..C-1` em ordem decrescente de tamanho do cluster."""
    unique_ids, counts = np.unique(raw_labels, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    sorted_ids = unique_ids[order]
    mapping = np.empty(int(sorted_ids.max()) + 1, dtype=np.int32)
    for new_id, old_id in enumerate(sorted_ids):
        mapping[int(old_id)] = new_id
    return mapping[raw_labels], len(sorted_ids)


def _l2_normalize_dense(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (mat / norms).astype(np.float32)


def fit_latent_kmeans(
    item_embeddings: np.ndarray,
    n_clusters: int = 20,
    l2_normalize: bool = True,
    use_minibatch: bool = False,
    seed: int = 42,
    name: str | None = None,
) -> ClusteringResult:
    """Clusteriza filmes no espaço latente `Q` usando K-Means ou Mini-Batch K-Means."""
    t0 = time.perf_counter()
    feats = _l2_normalize_dense(item_embeddings) if l2_normalize else item_embeddings.astype(np.float32)
    eff_k = min(n_clusters, len(feats))

    if use_minibatch:
        km = MiniBatchKMeans(n_clusters=eff_k, batch_size=4096, n_init=10, random_state=seed)
    else:
        km = KMeans(n_clusters=eff_k, n_init=10, random_state=seed)
    raw_labels = km.fit_predict(feats)
    labels, n_active = _canonicalize_labels(raw_labels)
    elapsed = round(time.perf_counter() - t0, 3)

    return ClusteringResult(
        name=name or f"{'mb_' if use_minibatch else ''}kmeans_k{eff_k}",
        labels=labels,
        n_clusters=n_active,
        fit_sec=elapsed,
        metadata={
            "algorithm": "minibatch_kmeans" if use_minibatch else "kmeans",
            "requested_k": int(n_clusters),
            "l2_normalize": l2_normalize,
            "inertia": float(km.inertia_),
        },
    )


def fit_nmf_dominant(
    nmf_item_embeddings: np.ndarray,
    name: str = "nmf_dominant",
) -> ClusteringResult:
    """Agrupa filmes pelo fator latente não-negativo dominante (`argmax_k Q[i, k]`)."""
    t0 = time.perf_counter()
    if (nmf_item_embeddings < -1e-6).any():
        raise ValueError("NMF dominante requer matriz Q não-negativa.")
    raw_labels = np.argmax(nmf_item_embeddings, axis=1).astype(np.int32)
    labels, n_active = _canonicalize_labels(raw_labels)
    elapsed = round(time.perf_counter() - t0, 3)
    return ClusteringResult(
        name=name,
        labels=labels,
        n_clusters=n_active,
        fit_sec=elapsed,
        metadata={
            "algorithm": "nmf_dominant_factor",
            "total_factors": int(nmf_item_embeddings.shape[1]),
            "active_clusters": int(n_active),
        },
    )


def build_sparse_item_user_matrix(
    dataset: PreparedDataset,
    positive_only: bool = False,
    positive_threshold: float = 4.0,
) -> csr_matrix:
    """Constrói matriz esparsa item × usuário normalizada L2 nas linhas."""
    if positive_only:
        mask = dataset.train_rating >= positive_threshold
        rows = dataset.train_item[mask]
        cols = dataset.train_user[mask]
        vals = np.ones(int(mask.sum()), dtype=np.float32)
    else:
        rows = dataset.train_item
        cols = dataset.train_user
        vals = dataset.train_rating.astype(np.float32)

    mat = csr_matrix((vals, (rows, cols)), shape=(dataset.n_items, dataset.n_users), dtype=np.float32)
    return normalize(mat, norm="l2", axis=1, copy=False)


def fit_sparse_spherical_kmeans(
    item_user_csr: csr_matrix,
    n_clusters: int = 20,
    max_iter: int = 25,
    tol: float = 1e-4,
    seed: int = 42,
    name: str | None = None,
) -> ClusteringResult:
    """Spherical K-Means exato sobre matriz esparsa item × usuário (similaridade do cosseno)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    x_norm = normalize(item_user_csr.astype(np.float32), norm="l2", axis=1, copy=True)
    n_items, n_dims = x_norm.shape
    eff_k = min(n_clusters, n_items)

    # Inicialização com itens não-nulos aleatórios (normalizados L2)
    row_nnz = np.diff(x_norm.indptr)
    valid_pool = np.flatnonzero(row_nnz > 0)
    if len(valid_pool) < eff_k:
        valid_pool = np.arange(n_items)
    init_idx = rng.choice(valid_pool, size=eff_k, replace=False)
    centroids = x_norm[init_idx].toarray().astype(np.float32)
    centroids = _l2_normalize_dense(centroids)

    labels = np.zeros(n_items, dtype=np.int32)
    prev_obj = -1.0
    n_iter_run = 0

    for it in range(1, max_iter + 1):
        n_iter_run = it
        sims = x_norm @ centroids.T  # (n_items, eff_k)
        labels = np.argmax(sims, axis=1).astype(np.int32)
        max_sims = sims[np.arange(n_items), labels]
        obj = float(np.mean(max_sims))

        # Reconstroi centroides via soma esparsa por grupo
        group_mat = csr_matrix(
            (np.ones(n_items, dtype=np.float32), (labels, np.arange(n_items))),
            shape=(eff_k, n_items),
            dtype=np.float32,
        )
        new_centroids = (group_mat @ x_norm).toarray().astype(np.float32)

        # Trata clusters vazios realocando para os itens menos representados
        counts = np.bincount(labels, minlength=eff_k)
        empty = np.flatnonzero(counts == 0)
        if len(empty) > 0:
            worst_items = np.argsort(max_sims)[: len(empty)]
            new_centroids[empty] = x_norm[worst_items].toarray().astype(np.float32)

        centroids = _l2_normalize_dense(new_centroids)
        if abs(obj - prev_obj) < tol:
            prev_obj = obj
            break
        prev_obj = obj

    canon_labels, n_active = _canonicalize_labels(labels)
    elapsed = round(time.perf_counter() - t0, 3)
    return ClusteringResult(
        name=name or f"spherical_kmeans_k{eff_k}",
        labels=canon_labels,
        n_clusters=n_active,
        fit_sec=elapsed,
        metadata={
            "algorithm": "sparse_spherical_kmeans",
            "requested_k": int(n_clusters),
            "n_iter": n_iter_run,
            "mean_cosine_to_centroid": round(prev_obj, 6),
        },
    )


def fit_louvain_graph(
    item_features: np.ndarray,
    top_m: int = 20,
    min_sim: float = 0.25,
    resolution: float = 1.0,
    min_community_size: int = 10,
    seed: int = 42,
    name: str | None = None,
) -> ClusteringResult:
    """Detecção de comunidades via Louvain em grafo esparso Top-M de cosseno (Keerthika et al., 2026)."""
    t0 = time.perf_counter()
    n_items = len(item_features)
    feats_np = _l2_normalize_dense(item_features)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats_t = torch.from_numpy(feats_np).to(device=device, dtype=torch.float32)
    eff_m = min(top_m + 1, n_items)

    graph = nx.Graph()
    graph.add_nodes_from(range(n_items))

    batch_size = 1024
    edge_dict: dict[tuple[int, int], float] = {}
    with torch.no_grad():
        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            sims = feats_t[start:end] @ feats_t.T
            vals, idx = torch.topk(sims, k=eff_m, dim=1, largest=True, sorted=True)
            vals_np = vals.cpu().numpy()
            idx_np = idx.cpu().numpy()
            for local_r in range(end - start):
                u = start + local_r
                for v, w in zip(idx_np[local_r], vals_np[local_r]):
                    v_int = int(v)
                    w_flt = float(w)
                    if v_int == u or w_flt < min_sim:
                        continue
                    key = (u, v_int) if u < v_int else (v_int, u)
                    prev = edge_dict.get(key)
                    if prev is None or w_flt > prev:
                        edge_dict[key] = w_flt

    graph.add_weighted_edges_from((u, v, w) for (u, v), w in edge_dict.items())
    communities = nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
    modularity = float(nx.community.modularity(graph, communities, weight="weight"))

    raw_labels = np.empty(n_items, dtype=np.int32)
    for cid, members in enumerate(communities):
        raw_labels[list(members)] = cid

    # Opcionalmente agrupa micro-comunidades (< min_community_size) ao centroide principal mais próximo
    counts = np.bincount(raw_labels)
    large_cids = np.flatnonzero(counts >= min_community_size)
    n_raw = len(communities)
    if 0 < len(large_cids) < n_raw:
        centroids = np.vstack([feats_np[raw_labels == cid].mean(axis=0) for cid in large_cids])
        centroids = _l2_normalize_dense(centroids)
        small_mask = ~np.isin(raw_labels, large_cids)
        if small_mask.any():
            reassigned = np.argmax(feats_np[small_mask] @ centroids.T, axis=1)
            raw_labels[small_mask] = large_cids[reassigned]

    labels, n_active = _canonicalize_labels(raw_labels)
    elapsed = round(time.perf_counter() - t0, 3)
    return ClusteringResult(
        name=name or f"louvain_m{top_m}_res{resolution:g}",
        labels=labels,
        n_clusters=n_active,
        fit_sec=elapsed,
        metadata={
            "algorithm": "louvain_topk_cosine",
            "top_m": int(top_m),
            "min_sim": float(min_sim),
            "resolution": float(resolution),
            "min_community_size": int(min_community_size),
            "raw_communities": int(n_raw),
            "n_edges": int(graph.number_of_edges()),
            "modularity": round(modularity, 6),
        },
    )
