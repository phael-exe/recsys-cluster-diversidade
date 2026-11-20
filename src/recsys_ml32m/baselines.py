"""Baselines simples para validação metodológica de predição e ranking."""

from __future__ import annotations

import numpy as np

from recsys_ml32m.data import PreparedDataset
from recsys_ml32m.models.base import RecommenderModel


class UserItemBiasBaseline(RecommenderModel):
    """Preditor de viés regularizado: r_hat(u, i) = mu + b_u + b_i."""

    def __init__(self, reg_user: float = 10.0, reg_item: float = 25.0, n_iters: int = 10) -> None:
        self.name = "bias_baseline"
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iters = n_iters
        self.mu = 0.0
        self.b_u = np.empty(0, dtype=np.float32)
        self.b_i = np.empty(0, dtype=np.float32)

    def fit(self, dataset: PreparedDataset, **kwargs) -> dict[str, list[float]]:
        u = dataset.train_user
        i = dataset.train_item
        r = dataset.train_rating
        self.mu = float(r.mean())
        self.b_u = np.zeros(dataset.n_users, dtype=np.float32)
        self.b_i = np.zeros(dataset.n_items, dtype=np.float32)

        u_counts = np.bincount(u, minlength=dataset.n_users).astype(np.float64)
        i_counts = np.bincount(i, minlength=dataset.n_items).astype(np.float64)
        train_rmse: list[float] = []

        for _ in range(self.n_iters):
            res_i = r - self.mu - self.b_u[u]
            sum_i = np.bincount(i, weights=res_i, minlength=dataset.n_items)
            self.b_i = (sum_i / (i_counts + self.reg_item)).astype(np.float32)

            res_u = r - self.mu - self.b_i[i]
            sum_u = np.bincount(u, weights=res_u, minlength=dataset.n_users)
            self.b_u = (sum_u / (u_counts + self.reg_user)).astype(np.float32)

            pred = self.mu + self.b_u[u] + self.b_i[i]
            train_rmse.append(float(np.sqrt(np.mean((r - pred) ** 2))))

        return {"train_rmse": train_rmse}

    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        preds = self.mu + self.b_u[user_idx] + self.b_i[item_idx]
        return np.clip(preds, 0.5, 5.0).astype(np.float32)

    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        return (self.mu + self.b_u[user_idx, None] + self.b_i[None, :]).astype(np.float32)


class MostPopularBaseline(RecommenderModel):
    """Baseline não-personalizado por popularidade (contagem de positivos no treino)."""

    def __init__(self, positive_threshold: float = 4.0) -> None:
        self.name = "most_popular"
        self.positive_threshold = positive_threshold
        self.item_scores = np.empty(0, dtype=np.float32)
        self.item_means = np.empty(0, dtype=np.float32)
        self.mu = 0.0

    def fit(self, dataset: PreparedDataset, **kwargs) -> dict[str, list[float]]:
        self.mu = dataset.global_mean
        pos_mask = (dataset.train_rating >= self.positive_threshold).astype(np.float32)
        pos_counts = np.bincount(dataset.train_item, weights=pos_mask, minlength=dataset.n_items)
        self.item_scores = np.log1p(pos_counts).astype(np.float32)

        sum_r = np.bincount(dataset.train_item, weights=dataset.train_rating, minlength=dataset.n_items)
        self.item_means = ((sum_r + 10.0 * self.mu) / (dataset.item_counts + 10.0)).astype(np.float32)
        return {}

    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        return np.clip(self.item_means[item_idx], 0.5, 5.0).astype(np.float32)

    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.item_scores[None, :], (len(user_idx), len(self.item_scores))).copy()
