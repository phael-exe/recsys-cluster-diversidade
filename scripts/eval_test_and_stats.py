"""Avaliação final única no conjunto de teste congelado (4.275 usuários) + testes estatísticos pareados (Wilcoxon e IC 95%)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from recsys_ml32m.baselines import MostPopularBaseline
from recsys_ml32m.data import EvalSplit, PreparedDataset, load_prepared_dataset
from recsys_ml32m.evaluation.metrics import compute_aggregate_diversity, compute_ild_batch
from recsys_ml32m.models import LoadedArtifactModel
from recsys_ml32m.reranking import (
    extract_candidate_pool,
    rerank_cluster_quota,
    rerank_mmr_cluster,
    rerank_no_cluster,
    rerank_smmr_cluster,
    run_reranker_over_pool,
)


def per_user_metrics(
    topk_indices: np.ndarray,
    dataset: PreparedDataset,
    split: EvalSplit,
    cluster_labels: np.ndarray | None = None,
    k: int = 10,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Calcula métricas agregadas e vetores por usuário para testes estatísticos pareados."""
    n_eval = topk_indices.shape[0]
    recs = topk_indices[:, :k]

    discounts = 1.0 / np.log2(np.arange(1, k + 1) + 1.0)
    cum_idcg = np.cumsum(discounts)
    item_probs = np.maximum(dataset.item_counts, 1) / float(max(dataset.total_train_ratings, 1))
    self_info = -np.log2(item_probs)

    pos_csr = split.positives_by_user
    n_pos = np.diff(pos_csr.indptr).astype(np.float64)
    pos_sets = [set(pos_csr.indices[pos_csr.indptr[u] : pos_csr.indptr[u + 1]].tolist()) for u in range(n_eval)]

    hits = np.fromiter(
        (1.0 if int(item) in pos_sets[u] else 0.0 for u in range(n_eval) for item in recs[u]),
        dtype=np.float64,
        count=n_eval * k,
    ).reshape(n_eval, k)

    hit_counts = hits.sum(axis=1)
    prec_u = hit_counts / k
    rec_u = hit_counts / np.maximum(n_pos, 1.0)
    dcg = np.sum(hits * discounts[None, :], axis=1)
    ideal_len = np.minimum(n_pos, k).astype(np.int64)
    idcg = np.where(ideal_len > 0, cum_idcg[np.maximum(ideal_len - 1, 0)], 1.0)
    ndcg_u = dcg / idcg
    nov_u = self_info[recs].mean(axis=1)

    ild_u = np.empty(n_eval, dtype=np.float64)
    for start in range(0, n_eval, 512):
        end = min(start + 512, n_eval)
        ild_u[start:end] = compute_ild_batch(recs[start:end], dataset.genre_matrix, k=k)

    summary: dict[str, float] = {
        "precision@10": float(np.mean(prec_u)),
        "recall@10": float(np.mean(rec_u)),
        "ndcg@10": float(np.mean(ndcg_u)),
        "ild_genre@10": float(np.mean(ild_u)),
        "novelty@10": float(np.mean(nov_u)),
    }
    summary.update(compute_aggregate_diversity(recs, dataset.n_items, k=k))

    if cluster_labels is not None:
        rec_clusters = cluster_labels[recs]
        distinct_u = np.array([len(np.unique(row)) for row in rec_clusters], dtype=np.float64)
        max_share_u = np.array([int(np.bincount(row).max()) for row in rec_clusters], dtype=np.float64)
        summary["distinct_clusters@10"] = float(np.mean(distinct_u))
        summary["max_per_cluster@10"] = float(np.mean(max_share_u))

    return summary, {
        "ndcg@10": ndcg_u,
        "ild_genre@10": ild_u,
        "precision@10": prec_u,
        "novelty@10": nov_u,
    }


def paired_wilcoxon_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Calcula diferença média (a - b), IC 95% pareado e p-valor de Wilcoxon bilateral."""
    diff = a - b
    mean_diff = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
    ci_low = mean_diff - 1.959964 * se
    ci_high = mean_diff + 1.959964 * se
    nonzero = np.count_nonzero(diff)
    if nonzero == 0:
        p_val = 1.0
        stat = 0.0
    else:
        res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        stat = float(res.statistic)
        p_val = float(res.pvalue)
    pct_diff = (mean_diff / float(np.mean(b)) * 100.0) if float(np.mean(b)) != 0.0 else 0.0
    return {
        "delta_mean": mean_diff,
        "delta_pct": pct_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "wilcoxon_stat": stat,
        "p_value": p_val,
        "n_changed_users": int(nonzero),
    }


def main() -> None:
    t0 = time.perf_counter()
    zip_path = Path("data/ml32m_preparado_ee1cff3601a62ff7.zip")
    models_dir = Path("artifacts/colab_ml32m_v2/models")
    clusters_dir = Path("artifacts/fase2_3_completo/clusters")
    out_dir = Path("artifacts/teste_final")
    docs_assets_dir = Path("docs/assets/teste_final")
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_assets_dir.mkdir(parents=True, exist_ok=True)

    print("1) Carregando dataset preparado (split de TESTE congelado)...")
    dataset = load_prepared_dataset(zip_path, include_test=True)
    test_split = dataset.test
    assert test_split is not None
    print(f"   Usuários avaliáveis no teste: {len(test_split.eval_users):,} | Filmes elegíveis: {dataset.n_items:,}")

    # Carrega clusterizações salvas na Fase 2 (usando exatamente os arquivos da execução completa)
    cluster_files = {
        "louvain_svd_r0.8": clusters_dir / "louvain_svd_r0.npy",
        "bpr_kmeans_k10": clusters_dir / "bpr_kmeans_k10.npy",
        "bpr_kmeans_k20": clusters_dir / "bpr_kmeans_k20.npy",
        "bpr_kmeans_k30": clusters_dir / "bpr_kmeans_k30.npy",
        "nmf_dominant": clusters_dir / "nmf_dominant.npy",
        "sparse_spherical_k20": clusters_dir / "sparse_spherical_k20.npy",
        "sparse_spherical_k30": clusters_dir / "sparse_spherical_k30.npy",
    }
    clusters: dict[str, np.ndarray] = {}
    for name, fpath in cluster_files.items():
        meta = json.loads(fpath.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["name"] == name, f"Mismatch em {fpath}: esperado {name}, encontrado {meta['name']}"
        clusters[name] = np.load(fpath).astype(np.int32)

    rows: list[dict] = []
    stat_rows: list[dict] = []

    # Baseline não personalizado MostPopular no teste
    print("2) Avaliando baseline MostPopular no teste...")
    mp = MostPopularBaseline()
    mp.fit(dataset)
    mp_pool = extract_candidate_pool(mp, dataset, split=test_split, pool_size=10)
    mp_summary, _ = per_user_metrics(mp_pool.cand_items, dataset, test_split, cluster_labels=None, k=10)
    rows.append({
        "base_model": "most_popular",
        "label": "most_popular_baseline",
        "clustering": "none",
        "strategy": "no_cluster",
        "param": "-",
        **mp_summary,
    })

    # Configurações pré-selecionadas na validação para avaliação única no teste
    plan: dict[str, list[tuple[str, str, str, str, object]]] = {
        "pure_svd": [
            ("baseline_sem_cluster", "louvain_svd_r0.8", "no_cluster", "-", None),
            ("louvain_r0.8 + quota max=2 (principal)", "louvain_svd_r0.8", "cluster_quota", "max=2", 2),
            ("louvain_r0.8 + mmr lam=0.50 (>=95% NDCG)", "louvain_svd_r0.8", "mmr_cluster", "lam=0.50", 0.50),
            ("louvain_r0.8 + quota max=1 (>=90% NDCG)", "louvain_svd_r0.8", "cluster_quota", "max=1", 1),
            ("bpr_kmeans_k10 + mmr lam=0.85 (suave)", "bpr_kmeans_k10", "mmr_cluster", "lam=0.85", 0.85),
            ("nmf_dominant + quota max=2", "nmf_dominant", "cluster_quota", "max=2", 2),
            ("bpr_kmeans_k20 + smmr lam=0.30 (cobertura)", "bpr_kmeans_k20", "smmr_cluster", "lam=0.30", 0.30),
            ("sparse_spherical_k20 + mmr lam=0.50 (ctrl H2)", "sparse_spherical_k20", "mmr_cluster", "lam=0.50", 0.50),
            ("sparse_spherical_k30 + quota max=2 (ctrl H2)", "sparse_spherical_k30", "cluster_quota", "max=2", 2),
        ],
        "bpr_mf": [
            ("baseline_sem_cluster", "louvain_svd_r0.8", "no_cluster", "-", None),
            ("bpr_kmeans_k30 + mmr lam=0.70 (suave)", "bpr_kmeans_k30", "mmr_cluster", "lam=0.70", 0.70),
            ("louvain_r0.8 + mmr lam=0.30 (>=95% NDCG)", "louvain_svd_r0.8", "mmr_cluster", "lam=0.30", 0.30),
            ("louvain_r0.8 + quota max=2", "louvain_svd_r0.8", "cluster_quota", "max=2", 2),
            ("bpr_kmeans_k30 + smmr lam=0.30 (cobertura)", "bpr_kmeans_k30", "smmr_cluster", "lam=0.30", 0.30),
            ("sparse_spherical_k20 + mmr lam=0.30 (ctrl H2)", "sparse_spherical_k20", "mmr_cluster", "lam=0.30", 0.30),
        ],
        "weighted_mf": [
            ("baseline_sem_cluster", "louvain_svd_r0.8", "no_cluster", "-", None),
            ("bpr_kmeans_k20 + mmr lam=0.70 (suave)", "bpr_kmeans_k20", "mmr_cluster", "lam=0.70", 0.70),
            ("louvain_r0.8 + mmr lam=0.30 (>=95% NDCG)", "louvain_svd_r0.8", "mmr_cluster", "lam=0.30", 0.30),
            ("louvain_r0.8 + quota max=2", "louvain_svd_r0.8", "cluster_quota", "max=2", 2),
            ("nmf_dominant + smmr lam=0.30 (cobertura)", "nmf_dominant", "smmr_cluster", "lam=0.30", 0.30),
        ],
    }

    per_user_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for base_name, configs in plan.items():
        print(f"3) Extraindo pool Top-200 no teste para {base_name}...")
        model = LoadedArtifactModel(models_dir / base_name)
        model.validate_alignment(dataset)
        pool = extract_candidate_pool(model, dataset, split=test_split, pool_size=200)

        base_vecs: dict[str, np.ndarray] | None = None
        for label, cl_name, strat, param_str, param_val in configs:
            cl_labels = clusters[cl_name]
            if strat == "no_cluster":
                recs = run_reranker_over_pool(pool, lambda c, s: rerank_no_cluster(c, s, top_k=10), top_k=10)
            elif strat == "mmr_cluster":
                lam = float(param_val)
                recs = run_reranker_over_pool(
                    pool, lambda c, s, l=cl_labels, la=lam: rerank_mmr_cluster(c, s, l, top_k=10, lam=la), top_k=10
                )
            elif strat == "smmr_cluster":
                lam = float(param_val)
                rng = np.random.default_rng(42)
                recs = run_reranker_over_pool(
                    pool,
                    lambda c, s, l=cl_labels, la=lam, r=rng: rerank_smmr_cluster(
                        c, s, l, top_k=10, lam=la, temperature=0.12, rng=r
                    ),
                    top_k=10,
                )
            elif strat == "cluster_quota":
                qmax = int(param_val)
                recs = run_reranker_over_pool(
                    pool, lambda c, s, l=cl_labels, m=qmax: rerank_cluster_quota(c, s, l, top_k=10, max_per_cluster=m), top_k=10
                )
            else:
                raise ValueError(strat)

            summary, vecs = per_user_metrics(recs, dataset, test_split, cluster_labels=cl_labels, k=10)
            per_user_store[(base_name, label)] = vecs
            rows.append({
                "base_model": base_name,
                "label": label,
                "clustering": "none" if strat == "no_cluster" else cl_name,
                "strategy": strat,
                "param": param_str,
                **summary,
            })

            if strat == "no_cluster":
                base_vecs = vecs
            else:
                assert base_vecs is not None
                for metric in ("ndcg@10", "ild_genre@10"):
                    st = paired_wilcoxon_stats(vecs[metric], base_vecs[metric])
                    stat_rows.append({
                        "base_model": base_name,
                        "comparison": f"{label} vs. no_cluster",
                        "metric": metric,
                        "mean_a": float(np.mean(vecs[metric])),
                        "mean_b": float(np.mean(base_vecs[metric])),
                        **st,
                    })

    # Comparações diretas H2 (Espaço latente Louvain vs. Matriz Esparsa Spherical) no teste
    h2_pairs = [
        ("pure_svd", "louvain_r0.8 + mmr lam=0.50 (>=95% NDCG)", "sparse_spherical_k20 + mmr lam=0.50 (ctrl H2)"),
        ("pure_svd", "louvain_r0.8 + quota max=2 (principal)", "sparse_spherical_k30 + quota max=2 (ctrl H2)"),
        ("bpr_mf", "louvain_r0.8 + mmr lam=0.30 (>=95% NDCG)", "sparse_spherical_k20 + mmr lam=0.30 (ctrl H2)"),
    ]
    for base_name, lat_label, sp_label in h2_pairs:
        for metric in ("ndcg@10", "ild_genre@10"):
            st = paired_wilcoxon_stats(per_user_store[(base_name, lat_label)][metric], per_user_store[(base_name, sp_label)][metric])
            stat_rows.append({
                "base_model": base_name,
                "comparison": f"[H2] {lat_label} vs. {sp_label}",
                "metric": metric,
                "mean_a": float(np.mean(per_user_store[(base_name, lat_label)][metric])),
                "mean_b": float(np.mean(per_user_store[(base_name, sp_label)][metric])),
                **st,
            })

    res_df = pd.DataFrame(rows)
    stats_df = pd.DataFrame(stat_rows)

    res_df.to_csv(out_dir / "test_results.csv", index=False)
    stats_df.to_csv(out_dir / "wilcoxon_stats.csv", index=False)
    res_df.to_csv(docs_assets_dir / "test_results.csv", index=False)
    stats_df.to_csv(docs_assets_dir / "wilcoxon_stats.csv", index=False)

    print(f"\nConcluído em {time.perf_counter() - t0:.1f}s!")
    print("\n=== RESULTADOS NO TESTE CONGELADO (4.275 usuários) ===")
    cols = ["base_model", "label", "precision@10", "ndcg@10", "ild_genre@10", "coverage@10", "gini@10", "distinct_clusters@10"]
    print(res_df[cols].to_string(index=False))

    print("\n=== TESTES ESTATÍSTICOS PAREADOS (WILCOXON + IC 95%) ===")
    scols = ["base_model", "comparison", "metric", "delta_mean", "delta_pct", "ci95_low", "ci95_high", "p_value"]
    print(stats_df[scols].to_string(index=False))


if __name__ == "__main__":
    main()
