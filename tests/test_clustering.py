"""Testes unitários dos algoritmos de clusterização e inspeção (Fase 2)."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys_ml32m.clustering import (
    build_cluster_profiles,
    fit_latent_kmeans,
    fit_louvain_graph,
    fit_nmf_dominant,
    fit_sparse_spherical_kmeans,
    summarize_clustering,
)


def _make_clustered_data():
    rng = np.random.default_rng(123)
    # 3 blocos distintos em R^6
    c1 = np.tile([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], (15, 1)) + rng.normal(0, 0.05, size=(15, 6))
    c2 = np.tile([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (15, 1)) + rng.normal(0, 0.05, size=(15, 6))
    c3 = np.tile([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], (15, 1)) + rng.normal(0, 0.05, size=(15, 6))
    feats = np.vstack([c1, c2, c3]).astype(np.float32)

    catalog = pd.DataFrame(
        {
            "movieId": np.arange(1, 46, dtype=np.int32),
            "title": [f"Movie {i}" for i in range(1, 46)],
            "genres": ["Action"] * 15 + ["Comedy"] * 15 + ["Drama"] * 15,
            "n_notas_treino": np.arange(50, 95, dtype=np.int32),
        }
    )
    return feats, catalog


def test_latent_kmeans_louvain_and_nmf_dominant(tmp_path: Path):
    feats, catalog = _make_clustered_data()
    res_km = fit_latent_kmeans(feats, n_clusters=3, seed=42)
    assert res_km.n_clusters == 3
    assert set(np.unique(res_km.labels)) == {0, 1, 2}

    summ = summarize_clustering(res_km, features=feats, sample_size=45)
    assert summ["silhouette_cosine"] > 0.7

    profs = build_cluster_profiles(res_km, catalog, features=feats, top_n_clusters=3, top_n_movies=3)
    assert len(profs) == 3

    res_km.save(tmp_path / "km")
    assert (tmp_path / "km.npy").is_file() and (tmp_path / "km.json").is_file()

    # NMF dominante
    pos_feats = np.clip(feats, 0.0, None)
    res_nmf = fit_nmf_dominant(pos_feats)
    assert res_nmf.n_clusters == 3

    # Louvain em grafo Top-K
    res_louvain = fit_louvain_graph(feats, top_m=8, min_sim=0.5, min_community_size=5, seed=42)
    assert res_louvain.n_clusters == 3


def test_sparse_spherical_kmeans():
    # 12 itens em 3 grupos esparsos ortogonais
    rows = []
    cols = []
    for g in range(3):
        for offset in range(4):
            item = g * 4 + offset
            for u in range(g * 5, (g + 1) * 5):
                rows.append(item)
                cols.append(u)
    mat = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(12, 15))
    res = fit_sparse_spherical_kmeans(mat, n_clusters=3, seed=42)
    assert res.n_clusters == 3
    assert len(np.unique(res.labels[:4])) == 1
    assert len(np.unique(res.labels[4:8])) == 1
    assert len(np.unique(res.labels[8:12])) == 1
