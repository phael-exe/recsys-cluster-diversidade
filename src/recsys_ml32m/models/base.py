"""Interface base para modelos de recomendação e fatoração de matrizes."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from recsys_ml32m.data import PreparedDataset


class RecommenderModel(ABC):
    """Contrato comum para predição de notas, ranking Top-N e exportação de embeddings."""

    name: str = "base"

    @abstractmethod
    def fit(self, dataset: PreparedDataset, **kwargs) -> dict[str, list[float]]:
        """Treina o modelo usando apenas os dados de treino do dataset."""

    @abstractmethod
    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Retorna predições de nota para pares `(user_idx, item_idx)`."""

    @abstractmethod
    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        """Retorna matriz `(len(user_idx), n_items)` com escores sobre todo o catálogo elegível."""

    def get_item_embeddings(self) -> np.ndarray | None:
        """Retorna matriz de fatores latentes dos itens `(n_items, k)` quando aplicável."""
        return None

    def get_user_embeddings(self) -> np.ndarray | None:
        """Retorna matriz de fatores latentes dos usuários `(n_users, k)` quando aplicável."""
        return None

    def save_artifacts(self, output_dir: str | Path, dataset: PreparedDataset, extra: dict | None = None) -> Path:
        """Salva embeddings e metadados necessários para avaliação e clusterização (Fase 2)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "user_ids.npy", dataset.user_ids)
        np.save(out / "movie_ids.npy", dataset.item_ids)
        p_mat = self.get_user_embeddings()
        q_mat = self.get_item_embeddings()
        if p_mat is not None:
            np.save(out / "P.npy", p_mat.astype(np.float32))
        if q_mat is not None:
            np.save(out / "Q.npy", q_mat.astype(np.float32))
        meta = {"model": self.name, "n_users": dataset.n_users, "n_items": dataset.n_items}
        if extra:
            meta.update(extra)
        (out / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return out
