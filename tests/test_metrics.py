"""Testes de cálculo exato das métricas de predição, ranking e diversidade."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys_ml32m.data import EvalSplit, PreparedDataset
from recsys_ml32m.evaluation import (
    compute_aggregate_diversity,
    compute_ild_batch,
    compute_rating_metrics,
    evaluate_model,
    gini_index,
)
from recsys_ml32m.models.base import RecommenderModel


class _FixedScoreModel(RecommenderModel):
    def __init__(self, scores: np.ndarray) -> None:
        self.name = "fixed"
        self._scores = scores

    def fit(self, dataset: PreparedDataset, **kwargs):
        return {}

    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        return np.full(len(user_idx), 4.0, dtype=np.float32)

    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        return self._scores[user_idx]


def test_rating_and_ild_and_gini_metrics():
    errs = compute_rating_metrics(np.array([4.0, 2.0]), np.array([3.5, 3.0]))
    assert np.isclose(errs["mae"], 0.75)
    assert np.isclose(errs["rmse"], np.sqrt((0.25 + 1.0) / 2))

    feats = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    topk = np.array([[0, 1, 2], [0, 2, 1]], dtype=np.int32)
    # Para k=2: lista 0 tem (0,1) cos=1 -> dist=0; lista 1 tem (0,2) cos=0 -> dist=1
    ild2 = compute_ild_batch(topk, feats, k=2)
    assert np.allclose(ild2, [0.0, 1.0])

    # Distribuição perfeitamente uniforme => Gini 0; toda em 1 item de 4 => Gini = 0.75
    assert np.isclose(gini_index(np.array([5, 5, 5, 5])), 0.0)
    assert np.isclose(gini_index(np.array([10, 0, 0, 0])), 0.75)

    agg = compute_aggregate_diversity(np.array([[0, 1], [0, 1]]), n_items=4, k=2)
    assert np.isclose(agg["coverage@2"], 0.5)
    assert np.isclose(agg["entropy@2"], 1.0)


def test_evaluate_model_masks_seen_and_computes_exact_ndcg():
    # 1 usuário, 4 itens; item 0 visto no treino, item 1 positivo na validação
    genre_matrix = np.eye(4, dtype=np.float32)
    split = EvalSplit(
        name="validacao",
        rating_user=np.array([0], dtype=np.int32),
        rating_item=np.array([1], dtype=np.int32),
        rating_value=np.array([5.0], dtype=np.float32),
        eval_users=np.array([0], dtype=np.int32),
        positives_by_user=csr_matrix(([1], ([0], [1])), shape=(1, 4), dtype=np.uint8),
        seen_by_user=csr_matrix(([1], ([0], [0])), shape=(1, 4), dtype=np.uint8),
    )
    ds = PreparedDataset(
        user_ids=np.array([10], dtype=np.int32),
        item_ids=np.array([1, 2, 3, 4], dtype=np.int32),
        train_user=np.array([0], dtype=np.int32),
        train_item=np.array([0], dtype=np.int32),
        train_rating=np.array([5.0], dtype=np.float32),
        item_counts=np.array([1, 1, 1, 1], dtype=np.int32),
        total_train_ratings=4,
        catalog=pd.DataFrame({"movieId": [1, 2, 3, 4]}),
        genre_matrix=genre_matrix,
        genre_vocab=["G1", "G2", "G3", "G4"],
        auditoria={},
        validation=split,
    )
    # Item 0 tem maior escore, mas está visto; logo top-2 deve ser [2, 1] -> positivo na pos 2!
    scores = np.array([[9.0, 2.0, 5.0, 1.0]], dtype=np.float32)
    summary, curves = evaluate_model(_FixedScoreModel(scores), ds, max_k=2, batch_size=1)
    assert np.isclose(curves.loc[curves["N"] == 1, "precision"].iloc[0], 0.0)
    assert np.isclose(curves.loc[curves["N"] == 2, "precision"].iloc[0], 0.5)
    assert np.isclose(curves.loc[curves["N"] == 2, "recall"].iloc[0], 1.0)
    assert np.isclose(summary["ndcg@2"], 1.0 / np.log2(3.0))
