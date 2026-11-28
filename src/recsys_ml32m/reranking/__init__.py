"""Estratégias de reordenação guiadas por clusters e avaliação comparativa (Fase 3)."""

from recsys_ml32m.reranking.pipeline import (
    CandidatePool,
    build_qualitative_examples,
    evaluate_reranked_lists,
    extract_candidate_pool,
    plot_pareto_frontier,
    run_reranker_over_pool,
)
from recsys_ml32m.reranking.strategies import (
    rerank_cluster_quota,
    rerank_mmr_cluster,
    rerank_no_cluster,
    rerank_smmr_cluster,
)

__all__ = [
    "CandidatePool",
    "extract_candidate_pool",
    "run_reranker_over_pool",
    "evaluate_reranked_lists",
    "build_qualitative_examples",
    "plot_pareto_frontier",
    "rerank_no_cluster",
    "rerank_mmr_cluster",
    "rerank_smmr_cluster",
    "rerank_cluster_quota",
]
