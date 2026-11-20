"""Modelos de Fatoração de Matrizes em PyTorch (CPU/GPU) para escala ML-32M."""

from __future__ import annotations

import copy
import time
from typing import Literal

import numpy as np
import torch
from torch import nn

from recsys_ml32m.data import PreparedDataset
from recsys_ml32m.models.base import RecommenderModel


def resolve_device(device: str = "auto") -> torch.device:
    """Seleciona dispositivo de execução (`cuda`, `cpu` ou automático)."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class _BasePyTorchMF(RecommenderModel):
    """Base compartilhada para treino em mini-lotes na GPU/CPU e inferência vetorial."""

    def __init__(
        self,
        name: str,
        n_factors: int = 64,
        lr: float = 3e-3,
        reg_factors: float = 0.02,
        reg_bias: float = 0.01,
        epochs: int = 15,
        batch_size: int = 65536,
        patience: int = 3,
        seed: int = 42,
        device: str = "auto",
        use_bias: bool = False,
        non_negative: bool = False,
        use_global_mean: bool = False,
    ) -> None:
        self.name = name
        self.n_factors = n_factors
        self.lr = lr
        self.reg_factors = reg_factors
        self.reg_bias = reg_bias
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.device = resolve_device(device)
        self.use_bias = use_bias
        self.non_negative = non_negative
        self.use_global_mean = use_global_mean

        self.mu: float = 0.0
        self.P: nn.Parameter | None = None
        self.Q: nn.Parameter | None = None
        self.b_u: nn.Parameter | None = None
        self.b_i: nn.Parameter | None = None

    def _init_parameters(self, n_users: int, n_items: int, global_mean: float) -> None:
        torch.manual_seed(self.seed)
        self.mu = global_mean if (self.use_bias or self.use_global_mean) else 0.0

        if self.non_negative:
            scale = float(np.sqrt(max(global_mean, 0.5) / self.n_factors))
            p_init = torch.empty((n_users, self.n_factors), dtype=torch.float32).uniform_(0.01, scale)
            q_init = torch.empty((n_items, self.n_factors), dtype=torch.float32).uniform_(0.01, scale)
        else:
            p_init = torch.normal(0.0, 0.05, size=(n_users, self.n_factors), dtype=torch.float32)
            q_init = torch.normal(0.0, 0.05, size=(n_items, self.n_factors), dtype=torch.float32)

        self.P = nn.Parameter(p_init.to(self.device))
        self.Q = nn.Parameter(q_init.to(self.device))
        if self.use_bias:
            self.b_u = nn.Parameter(torch.zeros(n_users, dtype=torch.float32, device=self.device))
            self.b_i = nn.Parameter(torch.zeros(n_items, dtype=torch.float32, device=self.device))
        else:
            self.b_u = None
            self.b_i = None

    def _parameters_list(self) -> list[nn.Parameter]:
        params = [self.P, self.Q]
        if self.b_u is not None and self.b_i is not None:
            params.extend([self.b_u, self.b_i])
        return [p for p in params if p is not None]

    def _forward_pairs(self, u: torch.Tensor, i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.P is not None and self.Q is not None
        pu = self.P[u]
        qi = self.Q[i]
        pred = (pu * qi).sum(dim=1)
        if self.mu != 0.0:
            pred = pred + self.mu
        if self.b_u is not None and self.b_i is not None:
            pred = pred + self.b_u[u] + self.b_i[i]
        return pred, pu, qi

    def _clamp_non_negative(self) -> None:
        if self.non_negative:
            with torch.no_grad():
                assert self.P is not None and self.Q is not None
                self.P.clamp_(min=0.0)
                self.Q.clamp_(min=0.0)

    def _eval_validation_mae(self, dataset: PreparedDataset) -> tuple[float, float]:
        val = dataset.validation
        if len(val.rating_value) == 0:
            return float("nan"), float("nan")
        preds = self.predict_ratings(val.rating_user, val.rating_item)
        err = val.rating_value - preds
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        return mae, rmse

    def fit(self, dataset: PreparedDataset, verbose: bool = True, **kwargs) -> dict[str, list[float]]:
        self._init_parameters(dataset.n_users, dataset.n_items, dataset.global_mean)
        optimizer = torch.optim.Adam(self._parameters_list(), lr=self.lr)

        u_all = torch.from_numpy(np.array(dataset.train_user, copy=True)).to(device=self.device, dtype=torch.long)
        i_all = torch.from_numpy(np.array(dataset.train_item, copy=True)).to(device=self.device, dtype=torch.long)
        r_all = torch.from_numpy(np.array(dataset.train_rating, copy=True)).to(device=self.device, dtype=torch.float32)

        n_train = len(r_all)
        history: dict[str, list[float]] = {"train_rmse": [], "val_mae": [], "val_rmse": [], "epoch_sec": []}
        best_val_mae = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = torch.randperm(n_train, device=self.device)
            sq_err_sum = 0.0

            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub = u_all[idx]
                ib = i_all[idx]
                rb = r_all[idx]

                optimizer.zero_grad(set_to_none=True)
                pred, pu, qi = self._forward_pairs(ub, ib)
                diff = pred - rb
                mse = (diff * diff).mean()
                reg_loss = self.reg_factors * (pu.pow(2).sum(dim=1).mean() + qi.pow(2).sum(dim=1).mean())
                if self.b_u is not None and self.b_i is not None:
                    reg_loss = reg_loss + self.reg_bias * (
                        self.b_u[ub].pow(2).mean() + self.b_i[ib].pow(2).mean()
                    )
                loss = mse + reg_loss
                loss.backward()
                optimizer.step()
                self._clamp_non_negative()
                sq_err_sum += float(diff.detach().pow(2).sum().item())

            train_rmse = float(np.sqrt(sq_err_sum / n_train))
            val_mae, val_rmse = self._eval_validation_mae(dataset)
            elapsed = time.perf_counter() - t0
            history["train_rmse"].append(train_rmse)
            history["val_mae"].append(val_mae)
            history["val_rmse"].append(val_rmse)
            history["epoch_sec"].append(round(elapsed, 3))

            if verbose:
                print(
                    f"[{self.name}] Epoch {epoch:02d}/{self.epochs} | "
                    f"train_rmse={train_rmse:.4f} | val_mae={val_mae:.4f} | "
                    f"val_rmse={val_rmse:.4f} | {elapsed:.2f}s"
                )

            if not np.isnan(val_mae):
                if val_mae + 1e-4 < best_val_mae:
                    best_val_mae = val_mae
                    best_state = {
                        k: v.detach().clone()
                        for k, v in {
                            "P": self.P,
                            "Q": self.Q,
                            "b_u": self.b_u,
                            "b_i": self.b_i,
                        }.items()
                        if v is not None
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        if verbose:
                            print(f"[{self.name}] Early stopping na época {epoch} (melhor val_mae={best_val_mae:.4f}).")
                        break

        if best_state is not None:
            with torch.no_grad():
                assert self.P is not None and self.Q is not None
                self.P.copy_(best_state["P"])
                self.Q.copy_(best_state["Q"])
                if self.b_u is not None and "b_u" in best_state:
                    self.b_u.copy_(best_state["b_u"])
                if self.b_i is not None and "b_i" in best_state:
                    self.b_i.copy_(best_state["b_i"])

        return history

    @torch.no_grad()
    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        assert self.P is not None and self.Q is not None
        out = np.empty(len(user_idx), dtype=np.float32)
        chunk = 524_288
        for start in range(0, len(user_idx), chunk):
            u_t = torch.as_tensor(user_idx[start : start + chunk], dtype=torch.long, device=self.device)
            i_t = torch.as_tensor(item_idx[start : start + chunk], dtype=torch.long, device=self.device)
            pred, _, _ = self._forward_pairs(u_t, i_t)
            out[start : start + chunk] = pred.clamp(0.5, 5.0).cpu().numpy()
        return out

    @torch.no_grad()
    def score_user_batch(self, user_idx: np.ndarray) -> np.ndarray:
        return self.score_user_batch_torch(user_idx).cpu().numpy()

    @torch.no_grad()
    def score_user_batch_torch(self, user_idx: np.ndarray) -> torch.Tensor:
        """Retorna tensor `(B, n_items)` diretamente no dispositivo do modelo."""
        assert self.P is not None and self.Q is not None
        u_t = torch.as_tensor(user_idx, dtype=torch.long, device=self.device)
        scores = self.P[u_t] @ self.Q.T
        if self.mu != 0.0:
            scores = scores + self.mu
        if self.b_u is not None and self.b_i is not None:
            scores = scores + self.b_u[u_t].unsqueeze(1) + self.b_i.unsqueeze(0)
        return scores

    def get_user_embeddings(self) -> np.ndarray | None:
        return None if self.P is None else self.P.detach().cpu().numpy().astype(np.float32)

    def get_item_embeddings(self) -> np.ndarray | None:
        return None if self.Q is None else self.Q.detach().cpu().numpy().astype(np.float32)

    def save_artifacts(self, output_dir, dataset: PreparedDataset, extra: dict | None = None):
        payload = {
            "n_factors": self.n_factors,
            "lr": self.lr,
            "reg_factors": self.reg_factors,
            "reg_bias": self.reg_bias,
            "mu": self.mu,
            "non_negative": self.non_negative,
        }
        if extra:
            payload.update(extra)
        out = super().save_artifacts(output_dir, dataset, extra=payload)
        if self.b_u is not None:
            np.save(out / "b_u.npy", self.b_u.detach().cpu().numpy().astype(np.float32))
        if self.b_i is not None:
            np.save(out / "b_i.npy", self.b_i.detach().cpu().numpy().astype(np.float32))
        return out


class PMF(_BasePyTorchMF):
    """Probabilistic Matrix Factorization (r_hat = mu + p_u · q_i, centrado na média)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("use_bias", False)
        kwargs.setdefault("non_negative", False)
        kwargs.setdefault("use_global_mean", True)
        super().__init__(name="pmf", **kwargs)


class BiasedMF(_BasePyTorchMF):
    """Biased Matrix Factorization (r_hat = mu + b_u + b_i + p_u · q_i)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("use_bias", True)
        kwargs.setdefault("non_negative", False)
        kwargs.setdefault("use_global_mean", True)
        super().__init__(name="biased_mf", **kwargs)


class NMF(_BasePyTorchMF):
    """Non-Negative Matrix Factorization (P >= 0, Q >= 0 via gradiente projetado)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("use_bias", False)
        kwargs.setdefault("non_negative", True)
        kwargs.setdefault("use_global_mean", False)
        kwargs.setdefault("reg_factors", 0.01)
        super().__init__(name="nmf", **kwargs)


class BPRMF(_BasePyTorchMF):
    """Bayesian Personalized Ranking MF treinado em pares positivos (rating >= threshold)."""

    def __init__(self, positive_threshold: float = 4.0, **kwargs) -> None:
        kwargs.setdefault("use_bias", True)
        kwargs.setdefault("non_negative", False)
        kwargs.setdefault("use_global_mean", False)
        kwargs.setdefault("reg_factors", 1e-4)
        kwargs.setdefault("reg_bias", 1e-4)
        super().__init__(name="bpr_mf", **kwargs)
        self.positive_threshold = positive_threshold

    def fit(self, dataset: PreparedDataset, verbose: bool = True, **kwargs) -> dict[str, list[float]]:
        self._init_parameters(dataset.n_users, dataset.n_items, global_mean=0.0)
        optimizer = torch.optim.Adam(self._parameters_list(), lr=self.lr)

        pos_mask = dataset.train_rating >= self.positive_threshold
        u_pos = torch.from_numpy(np.array(dataset.train_user[pos_mask], copy=True)).to(device=self.device, dtype=torch.long)
        i_pos = torch.from_numpy(np.array(dataset.train_item[pos_mask], copy=True)).to(device=self.device, dtype=torch.long)
        n_pos = len(u_pos)
        if n_pos == 0:
            raise ValueError("Nenhuma interação positiva no treino para treinar BPRMF.")

        history: dict[str, list[float]] = {"bpr_loss": [], "epoch_sec": []}
        assert self.P is not None and self.Q is not None

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = torch.randperm(n_pos, device=self.device)
            loss_sum = 0.0
            n_batches = 0

            for start in range(0, n_pos, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub = u_pos[idx]
                ib = i_pos[idx]
                jb = torch.randint(0, dataset.n_items, size=(len(ub),), device=self.device)

                optimizer.zero_grad(set_to_none=True)
                pu = self.P[ub]
                qi = self.Q[ib]
                qj = self.Q[jb]

                x_uij = (pu * (qi - qj)).sum(dim=1)
                if self.b_i is not None:
                    x_uij = x_uij + self.b_i[ib] - self.b_i[jb]

                bpr = -torch.nn.functional.logsigmoid(x_uij).mean()
                reg = self.reg_factors * (
                    pu.pow(2).sum(dim=1).mean() + qi.pow(2).sum(dim=1).mean() + qj.pow(2).sum(dim=1).mean()
                )
                if self.b_i is not None:
                    reg = reg + self.reg_bias * (self.b_i[ib].pow(2).mean() + self.b_i[jb].pow(2).mean())

                loss = bpr + reg
                loss.backward()
                optimizer.step()
                loss_sum += float(bpr.detach().item())
                n_batches += 1

            avg_loss = loss_sum / max(1, n_batches)
            elapsed = time.perf_counter() - t0
            history["bpr_loss"].append(avg_loss)
            history["epoch_sec"].append(round(elapsed, 3))
            if verbose:
                print(f"[{self.name}] Epoch {epoch:02d}/{self.epochs} | bpr_loss={avg_loss:.4f} | {elapsed:.2f}s")

        return history

    @torch.no_grad()
    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """BPR produz escores de ordenação latentes (não notas calibradas em 0.5–5.0)."""
        assert self.P is not None and self.Q is not None
        out = np.empty(len(user_idx), dtype=np.float32)
        chunk = 524_288
        for start in range(0, len(user_idx), chunk):
            u_t = torch.as_tensor(user_idx[start : start + chunk], dtype=torch.long, device=self.device)
            i_t = torch.as_tensor(item_idx[start : start + chunk], dtype=torch.long, device=self.device)
            pred, _, _ = self._forward_pairs(u_t, i_t)
            out[start : start + chunk] = pred.cpu().numpy()
        return out


class WeightedMF(_BasePyTorchMF):
    """Weighted Matrix Factorization (MSE implícito com amostragem negativa em GPU)."""

    def __init__(
        self,
        positive_threshold: float = 4.0,
        neg_samples: int = 4,
        neg_weight: float = 0.2,
        **kwargs,
    ) -> None:
        kwargs.setdefault("use_bias", True)
        kwargs.setdefault("non_negative", False)
        kwargs.setdefault("use_global_mean", False)
        kwargs.setdefault("reg_factors", 1e-4)
        kwargs.setdefault("reg_bias", 1e-4)
        super().__init__(name="weighted_mf", **kwargs)
        self.positive_threshold = positive_threshold
        self.neg_samples = neg_samples
        self.neg_weight = neg_weight

    def fit(self, dataset: PreparedDataset, verbose: bool = True, **kwargs) -> dict[str, list[float]]:
        self._init_parameters(dataset.n_users, dataset.n_items, global_mean=0.0)
        optimizer = torch.optim.Adam(self._parameters_list(), lr=self.lr)

        pos_mask = dataset.train_rating >= self.positive_threshold
        u_pos = torch.from_numpy(np.array(dataset.train_user[pos_mask], copy=True)).to(device=self.device, dtype=torch.long)
        i_pos = torch.from_numpy(np.array(dataset.train_item[pos_mask], copy=True)).to(device=self.device, dtype=torch.long)
        n_pos = len(u_pos)
        if n_pos == 0:
            raise ValueError("Nenhuma interação positiva no treino para treinar WeightedMF.")

        history: dict[str, list[float]] = {"wmf_loss": [], "epoch_sec": []}
        assert self.P is not None and self.Q is not None

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = torch.randperm(n_pos, device=self.device)
            loss_sum = 0.0
            n_batches = 0

            for start in range(0, n_pos, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub = u_pos[idx]
                ib = i_pos[idx]
                bsz = len(ub)

                u_neg = ub.repeat_interleave(self.neg_samples)
                j_neg = torch.randint(0, dataset.n_items, size=(bsz * self.neg_samples,), device=self.device)

                optimizer.zero_grad(set_to_none=True)
                pred_pos, pu_pos, qi_pos = self._forward_pairs(ub, ib)
                pred_neg, _, qj_neg = self._forward_pairs(u_neg, j_neg)

                pos_loss = ((pred_pos - 1.0) ** 2).mean()
                neg_loss = self.neg_weight * (pred_neg ** 2).mean()
                reg = self.reg_factors * (
                    pu_pos.pow(2).sum(dim=1).mean()
                    + qi_pos.pow(2).sum(dim=1).mean()
                    + qj_neg.pow(2).sum(dim=1).mean()
                )
                if self.b_u is not None and self.b_i is not None:
                    reg = reg + self.reg_bias * (
                        self.b_u[ub].pow(2).mean() + self.b_i[ib].pow(2).mean() + self.b_i[j_neg].pow(2).mean()
                    )

                loss = pos_loss + neg_loss + reg
                loss.backward()
                optimizer.step()
                loss_sum += float((pos_loss + neg_loss).detach().item())
                n_batches += 1

            avg_loss = loss_sum / max(1, n_batches)
            elapsed = time.perf_counter() - t0
            history["wmf_loss"].append(avg_loss)
            history["epoch_sec"].append(round(elapsed, 3))
            if verbose:
                print(f"[{self.name}] Epoch {epoch:02d}/{self.epochs} | wmf_loss={avg_loss:.4f} | {elapsed:.2f}s")

        return history

    @torch.no_grad()
    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """WeightedMF produz escores implícitos de afinidade (não notas calibradas em 0.5–5.0)."""
        assert self.P is not None and self.Q is not None
        out = np.empty(len(user_idx), dtype=np.float32)
        chunk = 524_288
        for start in range(0, len(user_idx), chunk):
            u_t = torch.as_tensor(user_idx[start : start + chunk], dtype=torch.long, device=self.device)
            i_t = torch.as_tensor(item_idx[start : start + chunk], dtype=torch.long, device=self.device)
            pred, _, _ = self._forward_pairs(u_t, i_t)
            out[start : start + chunk] = pred.cpu().numpy()
        return out


MODEL_REGISTRY: dict[Literal["pmf", "biased_mf", "nmf", "bpr_mf", "weighted_mf"], type[_BasePyTorchMF]] = {
    "pmf": PMF,
    "biased_mf": BiasedMF,
    "nmf": NMF,
    "bpr_mf": BPRMF,
    "weighted_mf": WeightedMF,
}
