"""Modelo PureSVD (TruncatedSVD esparso) para recomendação Top-N e geração de fatores latentes."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from recsys_ml32m.data import PreparedDataset
from recsys_ml32m.models.base import RecommenderModel


class PureSVD(RecommenderModel):
    """Fatoração espectral via TruncatedSVD sobre interações positivas (Cremonesi et al., 2010).

    Constrói a matriz esparsa usuário × item com pesos positivos (`rating - 3.0` por padrão
    para `rating >= positive_threshold`, diferenciando notas 4.0, 4.5 e 5.0) e extrai os
    `n_factors` componentes principais: `P = U_k Σ_k` e `Q = V_k`.
    """

    def __init__(
        self,
        n_factors: int = 48,
        positive_threshold: float = 4.0,
        weighting: Literal["pos_excess", "binary_pos", "all_ratings"] = "pos_excess",
        n_iter: int = 7,
        seed: int = 42,
    ) -> None:
        self.name = "pure_svd"
        self.n_factors = n_factors
        self.positive_threshold = positive_threshold
        self.weighting = weighting
        self.n_iter = n_iter
        self.seed = seed
        self.P: np.ndarray | None = None
        self.Q: np.ndarray | None = None

    def _build_interaction_matrix(self, dataset: PreparedDataset) -> csr_matrix:
        if self.weighting == "binary_pos":
            mask = dataset.train_rating >= self.positive_threshold
            vals = np.ones(int(mask.sum()), dtype=np.float32)
            u, i = dataset.train_user[mask], dataset.train_item[mask]
        elif self.weighting == "pos_excess":
            mask = dataset.train_rating >= self.positive_threshold
            vals = np.maximum(dataset.train_rating[mask] - (self.positive_threshold - 1.0), 0.5).astype(np.float32)
            u, i = dataset.train_user[mask], dataset.train_item[mask]
        elif self.weighting == "all_ratings":
            vals = dataset.train_rating.astype(np.float32)
            u, i = dataset.train_user, dataset.train_item
        else:
            raise ValueError(f"Modo de ponderação inválido: {self.weighting}")

        if len(vals) == 0:
            raise ValueError("Nenhuma interação selecionada para ajustar PureSVD.")
        return csr_matrix((vals, (u, i)), shape=(dataset.n_users, dataset.n_items), dtype=np.float32)

    def fit(self, dataset: PreparedDataset, verbose: bool = True, **kwargs) -> dict[str, list[float]]:
        t0 = time.perf_counter()
        mat = self._build_interaction_matrix(dataset)
        max_rank = max(1, min(self.n_factors, min(mat.shape) - 1))
        svd = TruncatedSVD(n_components=max_rank, n_iter=self.n_iter, random_state=self.seed)
        self.P = svd.fit_transform(mat).astype(np.float32)
        self.Q = svd.components_.T.astype(np.float32)
        elapsed = round(time.perf_counter() - t0, 3)
        explained = float(svd.explained_variance_ratio_.sum())
        if verbose:
            print(
                f"[{self.name}] rank={max_rank} | weighting={self.weighting} | "
                f"var_explicada={explained:.4f} | {elapsed:.2f}s"
            )
        return {"fit_sec": [elapsed], "explained_variance_ratio_sum": [explained]}

    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """PureSVD gera escores espectrais de afinidade (não notas calibradas em 0.5–5.0)."""
        assert self.P is not None and self.Q is not None
        return np.sum(self.P[user_idx] * self.Q[item_idx], axis=1).astype(np.float32)

    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        assert self.P is not None and self.Q is not None
        return (self.P[user_idx] @ self.Q.T).astype(np.float32)

    def get_user_embeddings(self) -> np.ndarray | None:
        return self.P

    def get_item_embeddings(self) -> np.ndarray | None:
        return self.Q

    def save_artifacts(self, output_dir, dataset: PreparedDataset, extra: dict | None = None):
        payload = {
            "n_factors": self.n_factors,
            "positive_threshold": self.positive_threshold,
            "weighting": self.weighting,
            "n_iter": self.n_iter,
        }
        if extra:
            payload.update(extra)
        return super().save_artifacts(output_dir, dataset, extra=payload)
