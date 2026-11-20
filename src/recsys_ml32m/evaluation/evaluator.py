"""Avaliação em lotes sobre todo o catálogo elegível respeitando o protocolo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from recsys_ml32m.data import EvalSplit, PreparedDataset
from recsys_ml32m.evaluation.metrics import (
    compute_aggregate_diversity,
    compute_ild_batch,
    compute_rating_metrics,
)
from recsys_ml32m.models.base import RecommenderModel


def _extract_topk_indices(
    model: RecommenderModel,
    batch_users: np.ndarray,
    seen_slice,
    max_k: int,
) -> np.ndarray:
    """Retorna índices Top-max_k por usuário mascarando itens já vistos."""
    seen_r, seen_c = seen_slice.nonzero()

    if hasattr(model, "score_user_batch_torch"):
        scores_t = model.score_user_batch_torch(batch_users).clone()
        if len(seen_r) > 0:
            r_t = torch.as_tensor(seen_r, dtype=torch.long, device=scores_t.device)
            c_t = torch.as_tensor(seen_c, dtype=torch.long, device=scores_t.device)
            scores_t[r_t, c_t] = float("-inf")
        _, topk_t = torch.topk(scores_t, k=max_k, dim=1, largest=True, sorted=True)
        return topk_t.cpu().numpy().astype(np.int32)

    scores = model.score_user_batch(batch_users).copy()
    if len(seen_r) > 0:
        scores[seen_r, seen_c] = -np.inf
    part_idx = np.argpartition(scores, -max_k, axis=1)[:, -max_k:]
    part_scores = np.take_along_axis(scores, part_idx, axis=1)
    order = np.argsort(-part_scores, axis=1)
    return np.take_along_axis(part_idx, order, axis=1).astype(np.int32)


def evaluate_model(
    model: RecommenderModel,
    dataset: PreparedDataset,
    split: EvalSplit | None = None,
    max_k: int = 10,
    batch_size: int = 256,
    compute_rating_err: bool = True,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Avalia o modelo em predição (`MAE`/`RMSE`) e ranking + diversidade (`N=1..max_k`)."""
    target = dataset.validation if split is None else split
    summary: dict[str, float] = {"n_eval_users": float(len(target.eval_users))}

    if compute_rating_err:
        preds = model.predict_ratings(target.rating_user, target.rating_item)
        summary.update(compute_rating_metrics(target.rating_value, preds))
    else:
        summary.update({"mae": float("nan"), "rmse": float("nan")})

    n_eval = len(target.eval_users)
    if n_eval == 0:
        return summary, pd.DataFrame()

    ks = np.arange(1, max_k + 1)
    discounts = 1.0 / np.log2(ks + 1.0)
    cum_idcg = np.cumsum(discounts)

    # Self-information por item para Novelty@N (Vargas & Castells, 2011)
    item_probs = np.maximum(dataset.item_counts, 1) / float(max(dataset.total_train_ratings, 1))
    self_info = -np.log2(item_probs)

    prec_sum = np.zeros(max_k, dtype=np.float64)
    rec_sum = np.zeros(max_k, dtype=np.float64)
    ndcg_sum = np.zeros(max_k, dtype=np.float64)
    nov_sum = np.zeros(max_k, dtype=np.float64)
    ild_sum = np.zeros(max_k, dtype=np.float64)

    effective_k = min(max_k, dataset.n_items)
    all_topk = np.empty((n_eval, effective_k), dtype=np.int32)
    pos_csr = target.positives_by_user
    seen_csr = target.seen_by_user

    for start in range(0, n_eval, batch_size):
        end = min(start + batch_size, n_eval)
        batch_users = target.eval_users[start:end]
        topk = _extract_topk_indices(model, batch_users, seen_csr[start:end], max_k=effective_k)
        all_topk[start:end, :effective_k] = topk

        pos_dense = pos_csr[start:end].toarray().astype(bool)
        n_pos = pos_dense.sum(axis=1)
        row_arange = np.arange(end - start)[:, None]
        hits = pos_dense[row_arange, topk].astype(np.float64)

        cum_hits = np.cumsum(hits, axis=1)
        dcg = np.cumsum(hits * discounts[:effective_k][None, :], axis=1)
        nov_cum = np.cumsum(self_info[topk], axis=1)

        for idx_k, k in enumerate(range(1, effective_k + 1)):
            prec_sum[idx_k] += np.sum(cum_hits[:, idx_k] / k)
            rec_sum[idx_k] += np.sum(cum_hits[:, idx_k] / np.maximum(n_pos, 1))
            ideal_len = np.minimum(n_pos, k)
            idcg = np.where(ideal_len > 0, cum_idcg[np.maximum(ideal_len - 1, 0)], 1.0)
            ndcg_sum[idx_k] += np.sum(dcg[:, idx_k] / idcg)
            nov_sum[idx_k] += np.sum(nov_cum[:, idx_k] / k)
            if k >= 2:
                ild_sum[idx_k] += np.sum(compute_ild_batch(topk, dataset.genre_matrix, k=k))

    curves = pd.DataFrame(
        {
            "model": model.name,
            "N": np.arange(1, effective_k + 1),
            "precision": prec_sum[:effective_k] / n_eval,
            "recall": rec_sum[:effective_k] / n_eval,
            "ndcg": ndcg_sum[:effective_k] / n_eval,
            "ild_genre": np.where(np.arange(1, effective_k + 1) >= 2, ild_sum[:effective_k] / n_eval, np.nan),
            "novelty": nov_sum[:effective_k] / n_eval,
        }
    )

    last = curves.iloc[-1]
    summary.update(
        {
            f"precision@{effective_k}": float(last["precision"]),
            f"recall@{effective_k}": float(last["recall"]),
            f"ndcg@{effective_k}": float(last["ndcg"]),
            f"ild_genre@{effective_k}": float(last["ild_genre"]),
            f"novelty@{effective_k}": float(last["novelty"]),
        }
    )
    summary.update(compute_aggregate_diversity(all_topk[:, :effective_k], dataset.n_items, k=effective_k))
    return summary, curves
