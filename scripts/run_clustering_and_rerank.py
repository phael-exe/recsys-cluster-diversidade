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
        description="Executa clusterização de filmes (Fase 2) e reordenação com diversidade (Fase 3) em todas as variações."
    )
    parser.add_argument("--zip-path", type=Path, default=Path("data/ml32m_preparado_ee1cff3601a62ff7.zip"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/colab_ml32m_v2/models"))
    parser.add_argument(
        "--base-models",
        nargs="+",
        default=["pure_svd", "bpr_mf", "weighted_mf"],
        help="Modelos recomendadores base para extração de candidatos Top-C.",
    )
    parser.add_argument("--base-model", default=None, help="Atalho legado para rodar um único modelo base.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/fase2_3_completo"))
    parser.add_argument("--k-values", nargs="+", type=int, default=[10, 20, 30], help="Valores de k para K-Means e Spherical.")
    parser.add_argument("--k-clusters", type=int, default=None, help="Atalho legado para um único k.")
    parser.add_argument("--louvain-resolutions", nargs="+", type=float, default=[0.8, 1.0, 1.2])
    parser.add_argument("--pool-size", type=int, default=200, help="Candidatos Top-C extraídos por usuário.")
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.85, 0.70, 0.50, 0.30, 0.15])
    parser.add_argument("--smmr-lambdas", nargs="+", type=float, default=[0.70, 0.50, 0.30])
    parser.add_argument("--quotas", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--pilot-users", type=int, default=None)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _format_qualitative_md(examples: list[dict], title_ctx: str) -> str:
    lines = [f"# Exemplos Qualitativos — Sem Cluster vs. Com Cluster ({title_ctx})\n"]
    for ex in examples:
        lines.append(f"## Usuário `{ex['user_id']}` (positivos na avaliação: {ex['n_val_positives']})\n")
        lines.append("**Amostra de filmes bem avaliados no treino (`rating >= 4.0`):**")
        for item in ex["train_positives_sample"]:
            lines.append(f"- {item}")
        lines.append("")
        for strat_name, recs in ex["lists"].items():
            lines.append(f"### Lista: `{strat_name}`")
            lines.append("| # | Título | Gêneros | Cluster | Hit |")
            lines.append("| :---: | :--- | :--- | :---: | :---: |")
            for r in recs:
                hit = "✓" if r["hit_val"] else ""
                lines.append(f"| {r['rank']} | {r['title']} | {r['genres']} | C{r['cluster']} | {hit} |")
            lines.append("")
    return "\n".join(lines)


def _build_best_summary(rerank_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for base_name, base_grp in rerank_df.groupby("base_model", sort=False):
        base_row = base_grp.loc[base_grp["strategy"] == "no_cluster"].iloc[0]
        base_ndcg = float(base_row["ndcg@10"])
        rows.append({"cenario": "baseline_sem_cluster", **base_row.to_dict()})

        div_pool = base_grp.loc[base_grp["strategy"] != "no_cluster"]
        if len(div_pool) == 0:
            continue

        best_ndcg = div_pool.sort_values("ndcg@10", ascending=False).iloc[0]
        rows.append({"cenario": "melhor_ndcg_com_cluster", **best_ndcg.to_dict()})

        # Melhor diversidade mantendo pelo menos 95% e 90% do NDCG@10 base
        for pct in (0.95, 0.90):
            elig = div_pool.loc[div_pool["ndcg@10"] >= pct * base_ndcg]
            if len(elig) > 0:
                best_ild = elig.sort_values("ild_genre@10", ascending=False).iloc[0]
                rows.append({"cenario": f"melhor_ild_mantendo_{int(pct*100)}pct_ndcg", **best_ild.to_dict()})

        best_cov = div_pool.sort_values("coverage@10", ascending=False).iloc[0]
        rows.append({"cenario": "maior_cobertura", **best_cov.to_dict()})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    base_models = [args.base_model] if args.base_model else args.base_models
    k_values = [args.k_clusters] if args.k_clusters is not None else args.k_values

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

    # Carrega modelos disponíveis
    loaded_models: dict[str, LoadedArtifactModel] = {}
    for m_name in dict.fromkeys([*base_models, "pure_svd", "bpr_mf", "nmf"]):
        m_dir = args.models_dir / m_name
        if m_dir.is_dir():
            m_obj = LoadedArtifactModel(m_dir)
            m_obj.validate_alignment(dataset)
            loaded_models[m_name] = m_obj

    missing_bases = [m for m in base_models if m not in loaded_models]
    if missing_bases:
        raise FileNotFoundError(f"Modelos base não encontrados em {args.models_dir}: {missing_bases}")

    # Referência latente para Spherical/Louvain e métricas
    q_svd = loaded_models["pure_svd"].get_item_embeddings() if "pure_svd" in loaded_models else None
    q_bpr = loaded_models["bpr_mf"].get_item_embeddings() if "bpr_mf" in loaded_models else None
    q_nmf = loaded_models["nmf"].get_item_embeddings() if "nmf" in loaded_models else None
    q_ref = q_svd if q_svd is not None else loaded_models[base_models[0]].get_item_embeddings()

    # --- FASE 2: Clusterização e Inspeção em todas as variações ---
    print(f"\n=== Fase 2: Ajustando variações de clusterização (k={k_values}, louvain={args.louvain_resolutions}) ===")
    clusterings: list[tuple[ClusteringResult, np.ndarray]] = []
    sparse_item_user = build_sparse_item_user_matrix(dataset, positive_only=True, positive_threshold=4.0)

    for k in k_values:
        if q_svd is not None:
            clusterings.append(
                (fit_latent_kmeans(q_svd, n_clusters=k, l2_normalize=True, seed=args.seed, name=f"svd_kmeans_k{k}"), q_svd)
            )
        if q_bpr is not None:
            clusterings.append(
                (fit_latent_kmeans(q_bpr, n_clusters=k, l2_normalize=True, seed=args.seed, name=f"bpr_kmeans_k{k}"), q_bpr)
            )
        clusterings.append(
            (
                fit_sparse_spherical_kmeans(
                    sparse_item_user, n_clusters=k, seed=args.seed, name=f"sparse_spherical_k{k}"
                ),
                q_ref,
            )
        )

    if q_nmf is not None:
        clusterings.append((fit_nmf_dominant(q_nmf, name="nmf_dominant"), q_nmf))

    for res_val in args.louvain_resolutions:
        clusterings.append(
            (
                fit_louvain_graph(
                    q_ref,
                    top_m=20,
                    min_sim=0.25,
                    resolution=res_val,
                    min_community_size=15,
                    seed=args.seed,
                    name=f"louvain_svd_r{res_val:g}",
                ),
                q_ref,
            )
        )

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

    # Clusterização padrão para contar clusters no baseline e exemplos qualitativos
    ref_clustering = clusterings[0][0]

    # --- FASE 3: Reordenação para todos os modelos base × clusterizações × estratégias ---
    all_rerank_rows: list[dict] = []
    for base_name in base_models:
        base_model = loaded_models[base_name]
        print(f"\n=== Fase 3 [{base_name}]: Extraindo Top-{args.pool_size} candidatos ({split.name}) ===")
        pool = extract_candidate_pool(base_model, dataset, split=split, pool_size=args.pool_size, batch_size=256)

        base_recs = run_reranker_over_pool(pool, lambda items, scores: rerank_no_cluster(items, scores, top_k=10))
        base_metrics = evaluate_reranked_lists(base_recs, dataset, split=split, cluster_labels=ref_clustering.labels, max_k=10)
        base_rows: list[dict] = [
            {"base_model": base_name, "clustering": "none", "strategy": "no_cluster", "param": "-", **base_metrics}
        ]
        print(
            f"  [Baseline {base_name}] NDCG@10={base_metrics['ndcg@10']:.4f} | "
            f"ILD@10={base_metrics['ild_genre@10']:.4f} | Cov@10={base_metrics['coverage@10']*100:.2f}%"
        )

        saved_examples: dict[str, np.ndarray] = {"no_cluster": base_recs}
        for res, _ in clusterings:
            labels = res.labels
            for lam in args.lambdas:
                mmr_recs = run_reranker_over_pool(
                    pool,
                    lambda it, sc, lbl=labels, lv=lam: rerank_mmr_cluster(it, sc, lbl, top_k=10, lam=lv, penalty_mode="count"),
                )
                m_mmr = evaluate_reranked_lists(mmr_recs, dataset, split=split, cluster_labels=labels, max_k=10)
                base_rows.append(
                    {"base_model": base_name, "clustering": res.name, "strategy": "mmr_cluster", "param": f"lam={lam}", **m_mmr}
                )
                if res.name == ref_clustering.name and abs(lam - 0.5) < 1e-6:
                    saved_examples["mmr_cluster_lam0.5"] = mmr_recs

            for lam in args.smmr_lambdas:
                rng = np.random.default_rng(args.seed)
                smmr_recs = run_reranker_over_pool(
                    pool,
                    lambda it, sc, lbl=labels, lv=lam, r=rng: rerank_smmr_cluster(
                        it, sc, lbl, top_k=10, lam=lv, temperature=0.12, penalty_mode="count", rng=r
                    ),
                )
                m_smmr = evaluate_reranked_lists(smmr_recs, dataset, split=split, cluster_labels=labels, max_k=10)
                base_rows.append(
                    {"base_model": base_name, "clustering": res.name, "strategy": "smmr_cluster", "param": f"lam={lam}", **m_smmr}
                )
                if res.name == ref_clustering.name and abs(lam - 0.5) < 1e-6:
                    saved_examples["smmr_cluster_lam0.5"] = smmr_recs

            for cap in args.quotas:
                quota_recs = run_reranker_over_pool(
                    pool,
                    lambda it, sc, lbl=labels, c=cap: rerank_cluster_quota(it, sc, lbl, top_k=10, max_per_cluster=c),
                )
                m_quota = evaluate_reranked_lists(quota_recs, dataset, split=split, cluster_labels=labels, max_k=10)
                base_rows.append(
                    {"base_model": base_name, "clustering": res.name, "strategy": "cluster_quota", "param": f"max={cap}", **m_quota}
                )
                if res.name == ref_clustering.name and cap == 2:
                    saved_examples["cluster_quota_max2"] = quota_recs
            print(f"    [{base_name}] {res.name} concluído", flush=True)

        base_df = pd.DataFrame(base_rows)
        plot_pareto_frontier(
            base_df,
            args.output_dir / f"pareto_{base_name}.png",
            title=f"Fronteira Relevância vs. Diversidade — Base: {base_name} ({split.name})",
        )
        examples = build_qualitative_examples(
            dataset, split=split, strategy_lists=saved_examples, cluster_labels=ref_clustering.labels, n_examples=3
        )
        (args.output_dir / f"qualitative_examples_{base_name}.md").write_text(
            _format_qualitative_md(examples, f"{base_name} + {ref_clustering.name}"), encoding="utf-8"
        )
        all_rerank_rows.extend(base_rows)
        print(f"  Finalizado {base_name}: {len(base_rows)} configurações avaliadas.")

    rerank_df = pd.DataFrame(all_rerank_rows)
    rerank_df.to_csv(args.output_dir / "reranking_all_variations.csv", index=False)
    best_df = _build_best_summary(rerank_df)
    best_df.to_csv(args.output_dir / "reranking_best_summary.csv", index=False)

    print(f"\nResumo das melhores configurações:\n{best_df[['cenario', 'base_model', 'clustering', 'strategy', 'param', 'ndcg@10', 'ild_genre@10', 'coverage@10', 'distinct_clusters@10']].to_string(index=False)}")
    print(f"\nConcluído! Total de variações avaliadas: {len(rerank_df)} | Saída: {args.output_dir}")


if __name__ == "__main__":
    main()
