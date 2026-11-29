"""Pipeline de extração de candidatos, avaliação sem/com cluster e comparação qualitativa."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recsys_ml32m.data import EvalSplit, PreparedDataset
from recsys_ml32m.evaluation.metrics import compute_aggregate_diversity, compute_ild_batch
from recsys_ml32m.models.base import RecommenderModel


@dataclass
class CandidatePool:
    """Candidatos Top-C pré-computados por usuário para reordenação rápida."""

    eval_users: np.ndarray
    cand_items: np.ndarray
    cand_scores: np.ndarray


def extract_candidate_pool(
    model: RecommenderModel,
    dataset: PreparedDataset,
    split: EvalSplit | None = None,
    pool_size: int = 200,
    batch_size: int = 256,
) -> CandidatePool:
    """Extrai os `pool_size` maiores escores não vistos de todo o catálogo em passagem única."""
    import torch

    target = dataset.validation if split is None else split
    n_eval = len(target.eval_users)
    eff_pool = min(pool_size, dataset.n_items)

    cand_items = np.empty((n_eval, eff_pool), dtype=np.int32)
    cand_scores = np.empty((n_eval, eff_pool), dtype=np.float32)
    seen_csr = target.seen_by_user

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        batch_u = target.eval_users[start:end]
        seen_r, seen_c = seen_csr[start:end].nonzero()

        if hasattr(model, "score_user_batch_torch"):
            scores_t = model.score_user_batch_torch(batch_u).clone()
            if len(seen_r) > 0:
                scores_t[
                    torch.as_tensor(seen_r, dtype=torch.long, device=scores_t.device),
                    torch.as_tensor(seen_c, dtype=torch.long, device=scores_t.device),
                ] = float("-inf")
            vals_t, idx_t = torch.topk(scores_t, k=eff_pool, dim=1, largest=True, sorted=True)
            cand_items[start:end] = idx_t.cpu().numpy().astype(np.int32)
            cand_scores[start:end] = vals_t.cpu().numpy().astype(np.float32)
        else:
            scores = model.score_user_batch(batch_u).copy()
            if len(seen_r) > 0:
                scores[seen_r, seen_c] = -np.inf
            part_idx = np.argpartition(scores, -eff_pool, axis=1)[:, -eff_pool:]
            part_scores = np.take_along_axis(scores, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1)
            cand_items[start:end] = np.take_along_axis(part_idx, order, axis=1).astype(np.int32)
            cand_scores[start:end] = np.take_along_axis(part_scores, order, axis=1).astype(np.float32)

    return CandidatePool(eval_users=target.eval_users, cand_items=cand_items, cand_scores=cand_scores)


def run_reranker_over_pool(
    pool: CandidatePool,
    reranker_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    top_k: int = 10,
) -> np.ndarray:
    """Aplica uma função de reordenação a todos os usuários do pool de candidatos."""
    n_eval = len(pool.eval_users)
    eff_k = min(top_k, pool.cand_items.shape[1])
    out = np.empty((n_eval, eff_k), dtype=np.int32)
    for row in range(n_eval):
        out[row] = reranker_fn(pool.cand_items[row], pool.cand_scores[row])[:eff_k]
    return out


def evaluate_reranked_lists(
    topk_indices: np.ndarray,
    dataset: PreparedDataset,
    split: EvalSplit | None = None,
    cluster_labels: np.ndarray | None = None,
    max_k: int = 10,
) -> dict[str, float]:
    """Calcula métricas de relevância, diversidade individual/agregada e dispersão entre clusters."""
    target = dataset.validation if split is None else split
    n_eval, k_cols = topk_indices.shape
    k = min(max_k, k_cols)
    recs = topk_indices[:, :k]

    discounts = 1.0 / np.log2(np.arange(1, k + 1) + 1.0)
    cum_idcg = np.cumsum(discounts)
    item_probs = np.maximum(dataset.item_counts, 1) / float(max(dataset.total_train_ratings, 1))
    self_info = -np.log2(item_probs)

    pos_csr = target.positives_by_user
    n_pos = np.diff(pos_csr.indptr).astype(np.float64)
    pos_sets = [set(pos_csr.indices[pos_csr.indptr[u] : pos_csr.indptr[u + 1]].tolist()) for u in range(n_eval)]

    hits = np.fromiter(
        (1.0 if int(item) in pos_sets[u] else 0.0 for u in range(n_eval) for item in recs[u]),
        dtype=np.float64,
        count=n_eval * k,
    ).reshape(n_eval, k)

    hit_counts = hits.sum(axis=1)
    prec_mean = float(np.mean(hit_counts / k))
    rec_mean = float(np.mean(hit_counts / np.maximum(n_pos, 1.0)))
    dcg = np.sum(hits * discounts[None, :], axis=1)
    ideal_len = np.minimum(n_pos, k).astype(np.int64)
    idcg = np.where(ideal_len > 0, cum_idcg[np.maximum(ideal_len - 1, 0)], 1.0)
    ndcg_mean = float(np.mean(dcg / idcg))
    nov_mean = float(np.mean(self_info[recs].mean(axis=1)))

    ild_sum = 0.0
    if k >= 2:
        for start in range(0, n_eval, 512):
            end = min(start + 512, n_eval)
            ild_sum += float(np.sum(compute_ild_batch(recs[start:end], dataset.genre_matrix, k=k)))

    metrics: dict[str, float] = {
        f"precision@{k}": prec_mean,
        f"recall@{k}": rec_mean,
        f"ndcg@{k}": ndcg_mean,
        f"ild_genre@{k}": ild_sum / n_eval if k >= 2 else 0.0,
        f"novelty@{k}": nov_mean,
    }
    metrics.update(compute_aggregate_diversity(recs, dataset.n_items, k=k))

    if cluster_labels is not None:
        rec_clusters = cluster_labels[recs]
        distinct_cnt = [len(np.unique(row)) for row in rec_clusters]
        max_share = [int(np.bincount(row).max()) for row in rec_clusters]
        metrics[f"distinct_clusters@{k}"] = float(np.mean(distinct_cnt))
        metrics[f"max_per_cluster@{k}"] = float(np.mean(max_share))

    return metrics


def build_qualitative_examples(
    dataset: PreparedDataset,
    split: EvalSplit,
    strategy_lists: dict[str, np.ndarray],
    cluster_labels: np.ndarray,
    n_examples: int = 3,
    top_k: int = 10,
) -> list[dict]:
    """Monta exemplos qualitativos reais comparando listas sem cluster vs. com cluster."""
    titles = dataset.catalog["title"].fillna("").astype(str).to_numpy()
    genres = dataset.catalog["genres"].fillna("").astype(str).to_numpy()

    # Escolhe usuários onde a lista base tem pelo menos 1 acerto positivo para inspeção rica
    base_name = next(iter(strategy_lists))
    base_lists = strategy_lists[base_name]
    chosen_rows: list[int] = []
    for row in range(len(split.eval_users)):
        pos_items = set(split.positives_by_user[row].nonzero()[1].tolist())
        hits = len(pos_items.intersection(base_lists[row, :top_k].tolist()))
        if hits >= 1 and len(pos_items) >= 3:
            chosen_rows.append(row)
        if len(chosen_rows) >= n_examples:
            break
    if not chosen_rows:
        chosen_rows = list(range(min(n_examples, len(split.eval_users))))

    examples: list[dict] = []
    for row in chosen_rows:
        u_idx = int(split.eval_users[row])
        u_raw_id = int(dataset.user_ids[u_idx])
        train_mask = (dataset.train_user == u_idx) & (dataset.train_rating >= 4.0)
        hist_items = dataset.train_item[train_mask]
        hist_ratings = dataset.train_rating[train_mask]
        hist_order = np.argsort(-hist_ratings)[:6]
        hist_summary = [
            f"{titles[hist_items[idx]]} [{genres[hist_items[idx]] or '-'}] (nota {hist_ratings[idx]:.1f}, C{cluster_labels[hist_items[idx]]})"
            for idx in hist_order
        ]

        pos_items = set(split.positives_by_user[row].nonzero()[1].tolist())
        lists_fmt: dict[str, list[dict]] = {}
        for strat_name, mat in strategy_lists.items():
            recs = mat[row, :top_k]
            lists_fmt[strat_name] = [
                {
                    "rank": r + 1,
                    "title": titles[int(i_idx)],
                    "genres": genres[int(i_idx)] or "-",
                    "cluster": int(cluster_labels[int(i_idx)]),
                    "hit_val": int(i_idx) in pos_items,
                }
                for r, i_idx in enumerate(recs)
            ]

        examples.append(
            {
                "eval_row": row,
                "user_id": u_raw_id,
                "n_val_positives": len(pos_items),
                "train_positives_sample": hist_summary,
                "lists": lists_fmt,
            }
        )
    return examples


def plot_pareto_frontier(
    results_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Fronteira Relevância vs. Diversidade (Sem Cluster vs. Com Cluster)",
) -> Path:
    """Plota o trade-off NDCG@10 vs. ILD_genre@10 e NDCG@10 vs. Coverage@10."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    baseline_rows = results_df.loc[results_df["strategy"] == "no_cluster"]
    base_ndcg = float(baseline_rows["ndcg@10"].iloc[0]) if len(baseline_rows) else None
    base_ild = float(baseline_rows["ild_genre@10"].iloc[0]) if len(baseline_rows) else None
    base_cov = float(baseline_rows["coverage@10"].iloc[0]) if len(baseline_rows) else None

    grouped = results_df.loc[results_df["strategy"] != "no_cluster"].groupby(["clustering", "strategy"], sort=False)
    for (clust, strat), grp in grouped:
        grp_sorted = grp.sort_values("ild_genre@10")
        lbl = f"{clust} | {strat}"
        ax1.plot(grp_sorted["ild_genre@10"], grp_sorted["ndcg@10"], marker="o", linewidth=1.8, markersize=5, label=lbl)
        ax2.plot(grp_sorted["coverage@10"] * 100.0, grp_sorted["ndcg@10"], marker="s", linewidth=1.8, markersize=5, label=lbl)

    if base_ndcg is not None:
        ax1.scatter([base_ild], [base_ndcg], color="black", marker="*", s=180, zorder=10, label="Sem Cluster (Base)")
        ax2.scatter([base_cov * 100.0], [base_ndcg], color="black", marker="*", s=180, zorder=10, label="Sem Cluster (Base)")

    ax1.set_xlabel("Diversidade Intra-Lista — ILD Gêneros@10 (maior = mais diverso)")
    ax1.set_ylabel("Relevância — NDCG@10 (maior = mais relevante)")
    ax1.set_title("Fronteira NDCG@10 vs. ILD@10")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7, loc="best")

    ax2.set_xlabel("Cobertura do Catálogo@10 (%)")
    ax2.set_ylabel("Relevância — NDCG@10")
    ax2.set_title("Fronteira NDCG@10 vs. Cobertura@10")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7, loc="best")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
