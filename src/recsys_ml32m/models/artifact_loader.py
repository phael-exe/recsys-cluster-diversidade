"""Carregamento leve de modelos salvos (`P.npy`, `Q.npy`, `b_u.npy`, `b_i.npy`) para Fase 2 e 3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from recsys_ml32m.data import PreparedDataset
from recsys_ml32m.models.base import RecommenderModel


class LoadedArtifactModel(RecommenderModel):
    """Instancia um recomendador a partir dos embeddings salvos pela Fase 1."""

    def __init__(
        self,
        artifact_dir: str | Path,
        device: str = "auto",
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        meta = json.loads((self.artifact_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.name = str(meta["model"])
        self.meta = meta
        self.mu = float(meta.get("mu", 0.0))

        self.user_ids = np.load(self.artifact_dir / "user_ids.npy")
        self.movie_ids = np.load(self.artifact_dir / "movie_ids.npy")
        self.P_np = np.load(self.artifact_dir / "P.npy").astype(np.float32)
        self.Q_np = np.load(self.artifact_dir / "Q.npy").astype(np.float32)

        bu_path = self.artifact_dir / "b_u.npy"
        bi_path = self.artifact_dir / "b_i.npy"
        self.b_u_np = np.load(bu_path).astype(np.float32) if bu_path.is_file() else None
        self.b_i_np = np.load(bi_path).astype(np.float32) if bi_path.is_file() else None

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.P_t = torch.from_numpy(self.P_np).to(self.device)
        self.Q_t = torch.from_numpy(self.Q_np).to(self.device)
        self.b_u_t = torch.from_numpy(self.b_u_np).to(self.device) if self.b_u_np is not None else None
        self.b_i_t = torch.from_numpy(self.b_i_np).to(self.device) if self.b_i_np is not None else None

    def validate_alignment(self, dataset: PreparedDataset) -> None:
        """Garante que os índices salvos correspondem exatamente ao dataset carregado."""
        if not np.array_equal(self.user_ids, dataset.user_ids) or not np.array_equal(self.movie_ids, dataset.item_ids):
            raise ValueError(
                f"Alinhamento de IDs em {self.artifact_dir} difere do dataset carregado "
                f"({len(self.user_ids)}x{len(self.movie_ids)} vs {dataset.n_users}x{dataset.n_items})."
            )

    def fit(self, dataset: PreparedDataset, **kwargs) -> dict[str, list[float]]:
        self.validate_alignment(dataset)
        return self.meta.get("history", {})

    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        preds = np.sum(self.P_np[user_idx] * self.Q_np[item_idx], axis=1) + self.mu
        if self.b_u_np is not None and self.b_i_np is not None:
            preds = preds + self.b_u_np[user_idx] + self.b_i_np[item_idx]
        return preds.astype(np.float32)

    @torch.no_grad()
    def score_user_batch_torch(self, user_idx: np.ndarray) -> torch.Tensor:
        u_t = torch.as_tensor(user_idx, dtype=torch.long, device=self.device)
        scores = self.P_t[u_t] @ self.Q_t.T
        if self.mu != 0.0:
            scores = scores + self.mu
        if self.b_u_t is not None and self.b_i_t is not None:
            scores = scores + self.b_u_t[u_t].unsqueeze(1) + self.b_i_t.unsqueeze(0)
        return scores

    @torch.no_grad()
    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        return self.score_user_batch_torch(user_idx).cpu().numpy()

    def get_user_embeddings(self) -> np.ndarray:
        return self.P_np

    def get_item_embeddings(self) -> np.ndarray:
        return self.Q_np
