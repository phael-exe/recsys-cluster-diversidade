"""Testes unitários das estratégias de reordenação, avaliação e loader de artefatos."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys_ml32m.data import EvalSplit, PreparedDataset
from recsys_ml32m.models import LoadedArtifactModel, PureSVD
from recsys_ml32m.reranking import (
    evaluate_reranked_lists,
    extract_candidate_pool,
    rerank_cluster_quota,
    rerank_mmr_cluster,
    rerank_no_cluster,
    rerank_smmr_cluster,
    run_reranker_over_pool,
)


def test_mmr_smmr_and_cluster_quota_behaviors():
    cand_items = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    cand_scores = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0], dtype=np.float32)
    # Primeiros 4 candidatos são do cluster 0; últimos 2 são dos clusters 1 e 2
    clusters = np.array([0, 0, 0, 0, 1, 2], dtype=np.int32)

    base = rerank_no_cluster(cand_items, cand_scores, top_k=4)
    assert base.tolist() == [0, 1, 2, 3]

    # lambda=1.0 equivale ao ranking sem cluster
    mmr_rel = rerank_mmr_cluster(cand_items, cand_scores, clusters, top_k=4, lam=1.0)
    assert mmr_rel.tolist() == [0, 1, 2, 3]

    # lambda=0.3 prioriza trazer clusters diferentes [0, 4, 5, ...]
    mmr_div = rerank_mmr_cluster(cand_items, cand_scores, clusters, top_k=4, lam=0.3, penalty_mode="binary")
    assert set(clusters[mmr_div].tolist()) == {0, 1, 2}

    # Cota máxima de 1 por cluster coloca 0 (cluster 0), 4 (cluster 1), 5 (cluster 2) e completa com overflow 1
    quota = rerank_cluster_quota(cand_items, cand_scores, clusters, top_k=4, max_per_cluster=1)
    assert quota.tolist() == [0, 4, 5, 1]

    # SMMR reproduzível com seed
    r1 = rerank_smmr_cluster(cand_items, cand_scores, clusters, top_k=4, lam=0.5, rng=np.random.default_rng(42))
    r2 = rerank_smmr_cluster(cand_items, cand_scores, clusters, top_k=4, lam=0.5, rng=np.random.default_rng(42))
    assert np.array_equal(r1, r2)


def test_artifact_loader_and_reranking_pipeline(tmp_path: Path):
    ds = PreparedDataset(
        user_ids=np.array([1, 2], dtype=np.int32),
        item_ids=np.array([10, 20, 30, 40, 50], dtype=np.int32),
        train_user=np.array([0, 0, 1, 1], dtype=np.int32),
        train_item=np.array([0, 1, 2, 3], dtype=np.int32),
        train_rating=np.array([5.0, 4.5, 5.0, 4.0], dtype=np.float32),
        item_counts=np.array([1, 1, 1, 1, 1], dtype=np.int32),
        total_train_ratings=4,
        catalog=pd.DataFrame(
            {
                "movieId": [10, 20, 30, 40, 50],
                "title": ["A", "B", "C", "D", "E"],
                "genres": ["Action", "Action", "Comedy", "Drama", "Sci-Fi"],
            }
        ),
        genre_matrix=np.eye(5, dtype=np.float32),
        genre_vocab=["G1", "G2", "G3", "G4", "G5"],
        auditoria={},
        validation=EvalSplit(
            name="validacao",
            rating_user=np.array([0], dtype=np.int32),
            rating_item=np.array([4], dtype=np.int32),
            rating_value=np.array([5.0], dtype=np.float32),
            eval_users=np.array([0], dtype=np.int32),
            positives_by_user=csr_matrix(([1], ([0], [4])), shape=(1, 5), dtype=np.uint8),
            seen_by_user=csr_matrix(([1, 1], ([0, 0], [0, 1])), shape=(1, 5), dtype=np.uint8),
        ),
    )

    svd = PureSVD(n_factors=2)
    svd.fit(ds, verbose=False)
    saved_dir = svd.save_artifacts(tmp_path / "svd", ds)

    loaded = LoadedArtifactModel(saved_dir, device="cpu")
    loaded.validate_alignment(ds)
    pool = extract_candidate_pool(loaded, ds, pool_size=3)
    assert pool.cand_items.shape == (1, 3)
    # Itens vistos 0 e 1 não podem aparecer nos candidatos do usuário 0
    assert set(pool.cand_items[0]).isdisjoint({0, 1})

    clusters = np.array([0, 0, 1, 1, 2], dtype=np.int32)
    recs = run_reranker_over_pool(pool, lambda it, sc: rerank_mmr_cluster(it, sc, clusters, top_k=3, lam=0.5))
    metrics = evaluate_reranked_lists(recs, ds, cluster_labels=clusters, max_k=3)
    assert "distinct_clusters@3" in metrics and metrics["distinct_clusters@3"] >= 1.0
