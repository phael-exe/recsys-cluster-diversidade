"""Pipeline completo das Fases 2 (Clusterização e Inspeção) e 3 (Reordenação e Diversidade)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recsys_ml32m.clustering import (
    ClusteringResult,
    build_cluster_profiles,
    fit_latent_kmeans,
    fit_louvain_graph,
    fit_nmf_dominant,
    fit_sparse_spherical_kmeans,
    plot_cluster_comparison,
    plot_clusters_2d,
    summarize_clustering,
)
from recsys_ml32m.clustering.algorithms import build_sparse_item_user_matrix
from recsys_ml32m.data import load_prepared_dataset
from recsys_ml32m.models import LoadedArtifactModel
from recsys_ml32m.reranking import (
    build_qualitative_examples,
    evaluate_reranked_lists,
    extract_candidate_pool,
    plot_pareto_frontier,
    rerank_cluster_quota,
    rerank_mmr_cluster,
    rerank_no_cluster,
    rerank_smmr_cluster,
    run_reranker_over_pool,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Executa clusterização de filmes (Fase 2) e reordenação com diversidade (Fase 3)."
    )
    parser.add_argument("--zip-path", type=Path, default=Path("data/ml32m_preparado_ee1cff3601a62ff7.zip"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/colab_ml32m_v2/models"))
    parser.add_argument("--base-model", default="pure_svd", help="Recomendador base para candidatos Top-C.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/fase2_3_v0"))
    parser.add_argument("--k-clusters", type=int, default=20, help="Número de clusters principal (K-Means / Spherical).")
    parser.add_argument("--k-sweep", nargs="+", type=int, default=[10, 20, 30, 50], help="Varredura de k para SVD+KMeans.")
    parser.add_argument("--pool-size", type=int, default=200, help="Candidatos Top-C extraídos por usuário.")
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.85, 0.70, 0.50, 0.30, 0.15])
    parser.add_argument("--quotas", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--pilot-users", type=int, default=None)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _format_qualitative_md(examples: list[dict], clustering_name: str) -> str:
    lines = [f"# Exemplos Qualitativos — Sem Cluster vs. Com Cluster ({clustering_name})\n"]
    for ex in examples:
        lines.append(f"## Usuário `{ex['user_id']}` (positivos na validação: {ex['n_val_positives']})\n")
        lines.append("**Amostra de filmes bem avaliados no treino (`rating >= 4.0`):**")
        for item in ex["train_positives_sample"]:
            lines.append(f"- {item}")
        lines.append("")
        for strat_name, recs in ex["lists"].items():
            lines.append(f"### Lista: `{strat_name}`")
            lines.append("| # | Título | Gêneros | Cluster | Hit Val |")
            lines.append("| :---: | :--- | :--- | :---: | :---: |")
            for r in recs:
                hit = "✓" if r["hit_val"] else ""
                lines.append(f"| {r['rank']} | {r['title']} | {r['genres']} | C{r['cluster']} | {hit} |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clusters_dir = args.output_dir / "clusters"
    profiles_dir = args.output_dir / "profiles"
    clusters_dir.mkdir(parents=True, exist_ok=True)
    profiles_dir.mkdir(parents=True, exist_ok=True)

    print(f"Carregando dataset: {args.zip_path} (pilot_users={args.pilot_users})")
    dataset = load_prepared_dataset(
        args.zip_path,
        pilot_users=args.pilot_users,
        include_test=args.eval_test,
        seed=args.seed,
    )
    split = dataset.test if (args.eval_test and dataset.test is not None) else dataset.validation

    base_model = LoadedArtifactModel(args.models_dir / args.base_model)
    base_model.validate_alignment(dataset)
    q_base = base_model.get_item_embeddings()

    # Carrega também BPRMF e NMF quando disponíveis para comparar agrupamentos
    bpr_dir = args.models_dir / "bpr_mf"
    nmf_dir = args.models_dir / "nmf"
    q_bpr = LoadedArtifactModel(bpr_dir).get_item_embeddings() if bpr_dir.is_dir() else None
    q_nmf = LoadedArtifactModel(nmf_dir).get_item_embeddings() if nmf_dir.is_dir() else None

    # --- FASE 2A: Varredura de k para SVD + K-Means ---
    print("\n=== Fase 2A: Varredura de k (PureSVD + K-Means) ===")
    sweep_rows: list[dict] = []
    for k in args.k_sweep:
        res_k = fit_latent_kmeans(q_base, n_clusters=k, l2_normalize=True, seed=args.seed)
        summ_k = summarize_clustering(res_k, features=q_base, sample_size=5000, seed=args.seed)
        sweep_rows.append(summ_k)
        print(f"  k={k}: sil_cos={summ_k['silhouette_cosine']:.4f} | max_pct={summ_k['pct_largest_cluster']*100:.1f}%")
    pd.DataFrame(sweep_rows).to_csv(args.output_dir / "k_sweep_svd_kmeans.csv", index=False)

    # --- FASE 2B: Comparação dos Métodos de Clusterização ---
    print("\n=== Fase 2B: Ajustando métodos de clusterização ===")
    clusterings: list[tuple[ClusteringResult, np.ndarray]] = []

    res_svd_km = fit_latent_kmeans(
        q_base, n_clusters=args.k_clusters, l2_normalize=True, seed=args.seed, name=f"svd_kmeans_k{args.k_clusters}"
    )
    clusterings.append((res_svd_km, q_base))

    if q_bpr is not None:
        res_bpr_km = fit_latent_kmeans(
            q_bpr, n_clusters=args.k_clusters, l2_normalize=True, seed=args.seed, name=f"bpr_kmeans_k{args.k_clusters}"
        )
        clusterings.append((res_bpr_km, q_bpr))

    if q_nmf is not None:
        res_nmf_dom = fit_nmf_dominant(q_nmf, name="nmf_dominant")
        clusterings.append((res_nmf_dom, q_nmf))

    sparse_item_user = build_sparse_item_user_matrix(dataset, positive_only=True, positive_threshold=4.0)
    res_spherical = fit_sparse_spherical_kmeans(
        sparse_item_user,
        n_clusters=args.k_clusters,
        seed=args.seed,
        name=f"sparse_spherical_k{args.k_clusters}",
    )
    clusterings.append((res_spherical, q_base))

    res_louvain = fit_louvain_graph(
        q_base,
        top_m=20,
        min_sim=0.25,
        resolution=1.0,
        min_community_size=15,
        seed=args.seed,
        name="louvain_svd_m20",
    )
    clusterings.append((res_louvain, q_base))

    cluster_summaries: list[dict] = []
    for res, feat_mat in clusterings:
        res.save(clusters_dir / res.name)
        summ = summarize_clustering(res, features=feat_mat, sample_size=5000, seed=args.seed)
        cluster_summaries.append(summ)
        prof_df = build_cluster_profiles(res, dataset.catalog, features=feat_mat, top_n_clusters=15, top_n_movies=5)
        prof_df.to_csv(profiles_dir / f"profiles_{res.name}.csv", index=False)
        plot_clusters_2d(feat_mat, res, dataset.catalog, profiles_dir / f"pca_2d_{res.name}.png", seed=args.seed)
        print(
            f"  {res.name}: C={res.n_clusters} | fit={res.fit_sec:.2f}s | "
            f"sil_cos={summ['silhouette_cosine']:.4f} | max_cluster={summ['pct_largest_cluster']*100:.1f}%"
        )

    clust_summary_df = pd.DataFrame(cluster_summaries)
    clust_summary_df.to_csv(args.output_dir / "clustering_summary.csv", index=False)
    plot_cluster_comparison(clust_summary_df, args.output_dir / "cluster_comparison.png")

    # --- FASE 3: Reordenação (Sem Cluster vs. MMR vs. SMMR vs. Cotas) ---
    print(f"\n=== Fase 3: Extraindo Top-{args.pool_size} candidatos de {base_model.name} ({split.name}) ===")
    pool = extract_candidate_pool(base_model, dataset, split=split, pool_size=args.pool_size, batch_size=256)

    rerank_rows: list[dict] = []
    # Baseline sem cluster (avaliado usando os rótulos do SVD+KMeans apenas para contar clusters distintos)
    base_recs = run_reranker_over_pool(pool, lambda items, scores: rerank_no_cluster(items, scores, top_k=10))
    base_metrics = evaluate_reranked_lists(base_recs, dataset, split=split, cluster_labels=res_svd_km.labels, max_k=10)
    rerank_rows.append({"clustering": "none", "strategy": "no_cluster", "param": "-", **base_metrics})
    print(f"  [Baseline] no_cluster -> NDCG@10={base_metrics['ndcg@10']:.4f} | ILD@10={base_metrics['ild_genre@10']:.4f} | Cov@10={base_metrics['coverage@10']*100:.2f}%")

    saved_lists_for_examples: dict[str, np.ndarray] = {"no_cluster": base_recs}

    for res, _ in clusterings:
        labels = res.labels
        for lam in args.lambdas:
            mmr_recs = run_reranker_over_pool(
                pool,
                lambda it, sc, lbl=labels, lv=lam: rerank_mmr_cluster(it, sc, lbl, top_k=10, lam=lv, penalty_mode="count"),
            )
            m_mmr = evaluate_reranked_lists(mmr_recs, dataset, split=split, cluster_labels=labels, max_k=10)
            rerank_rows.append({"clustering": res.name, "strategy": "mmr_cluster", "param": f"lam={lam}", **m_mmr})
            if res.name == res_svd_km.name and abs(lam - 0.5) < 1e-6:
                saved_lists_for_examples["mmr_cluster_lam0.5"] = mmr_recs

        for lam in [0.70, 0.50, 0.30]:
            rng = np.random.default_rng(args.seed)
            smmr_recs = run_reranker_over_pool(
                pool,
                lambda it, sc, lbl=labels, lv=lam, r=rng: rerank_smmr_cluster(
                    it, sc, lbl, top_k=10, lam=lv, temperature=0.12, penalty_mode="count", rng=r
                ),
            )
            m_smmr = evaluate_reranked_lists(smmr_recs, dataset, split=split, cluster_labels=labels, max_k=10)
            rerank_rows.append({"clustering": res.name, "strategy": "smmr_cluster", "param": f"lam={lam}", **m_smmr})
            if res.name == res_svd_km.name and abs(lam - 0.5) < 1e-6:
                saved_lists_for_examples["smmr_cluster_lam0.5"] = smmr_recs

        for cap in args.quotas:
            quota_recs = run_reranker_over_pool(
                pool,
                lambda it, sc, lbl=labels, c=cap: rerank_cluster_quota(it, sc, lbl, top_k=10, max_per_cluster=c),
            )
            m_quota = evaluate_reranked_lists(quota_recs, dataset, split=split, cluster_labels=labels, max_k=10)
            rerank_rows.append({"clustering": res.name, "strategy": "cluster_quota", "param": f"max={cap}", **m_quota})
            if res.name == res_svd_km.name and cap == 2:
                saved_lists_for_examples["cluster_quota_max2"] = quota_recs

        print(f"  Concluído re-ranking para {res.name}")

    rerank_df = pd.DataFrame(rerank_rows)
    rerank_df.to_csv(args.output_dir / "reranking_comparison.csv", index=False)
    plot_pareto_frontier(rerank_df, args.output_dir / "pareto_ndcg_vs_ild.png")

    examples = build_qualitative_examples(
        dataset, split=split, strategy_lists=saved_lists_for_examples, cluster_labels=res_svd_km.labels, n_examples=3
    )
    (args.output_dir / "qualitative_examples.json").write_text(
        json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "qualitative_examples.md").write_text(
        _format_qualitative_md(examples, res_svd_km.name), encoding="utf-8"
    )

    print(f"\nConcluído! Todos os artefatos salvos em: {args.output_dir}")


if __name__ == "__main__":
    main()
