"""Modelos de Fatoração de Matrizes em PyTorch (CPU/GPU) para escala ML-32M."""

from __future__ import annotations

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
    """Base compartilhada para treino em mini-lotes na GPU/CPU com scheduler e early stopping."""

    def __init__(
        self,
        name: str,
        n_factors: int = 64,
        lr: float = 3e-3,
        lr_factor: float = 0.5,
        lr_patience: int = 2,
        min_lr: float = 1e-4,
        reg_factors: float = 0.08,
        reg_bias: float = 0.02,
        epochs: int = 35,
        batch_size: int = 65536,
        patience: int = 5,
        seed: int = 42,
        device: str = "auto",
        use_bias: bool = False,
        non_negative: bool = False,
        use_global_mean: bool = False,
    ) -> None:
        self.name = name
        self.n_factors = n_factors
        self.lr = lr
        self.lr_factor = lr_factor
        self.lr_patience = lr_patience
        self.min_lr = min_lr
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

    def _make_optimizer_and_scheduler(
        self, mode: Literal["min", "max"]
    ) -> tuple[torch.optim.Adam, torch.optim.lr_scheduler.ReduceLROnPlateau]:
        optimizer = torch.optim.Adam(self._parameters_list(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=self.lr_factor,
            patience=self.lr_patience,
            min_lr=self.min_lr,
        )
        return optimizer, scheduler

    def _snapshot_state(self) -> dict[str, torch.Tensor]:
        return {
            k: v.detach().clone()
            for k, v in {"P": self.P, "Q": self.Q, "b_u": self.b_u, "b_i": self.b_i}.items()
            if v is not None
        }

    def _restore_state(self, state: dict[str, torch.Tensor] | None) -> None:
        if state is None:
            return
        with torch.no_grad():
            assert self.P is not None and self.Q is not None
            self.P.copy_(state["P"])
            self.Q.copy_(state["Q"])
            if self.b_u is not None and "b_u" in state:
                self.b_u.copy_(state["b_u"])
            if self.b_i is not None and "b_i" in state:
                self.b_i.copy_(state["b_i"])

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
        return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))

    @torch.no_grad()
    def _eval_validation_ndcg10(self, dataset: PreparedDataset, max_users: int = 1000) -> float:
        """Avalia NDCG@10 rápido em amostra fixa da validação para early stopping e scheduler."""
        val = dataset.validation
        n_total = len(val.eval_users)
        if n_total == 0:
            return float("nan")

        n_eval = min(n_total, max_users)
        k = min(10, dataset.n_items)
        discounts = 1.0 / np.log2(np.arange(1, k + 1) + 1.0)
        cum_idcg = np.cumsum(discounts)
        ndcg_sum = 0.0

        for start in range(0, n_eval, 256):
            end = min(start + 256, n_eval)
            batch_u = val.eval_users[start:end]
            scores_t = self.score_user_batch_torch(batch_u).clone()
            seen_r, seen_c = val.seen_by_user[start:end].nonzero()
            if len(seen_r) > 0:
                scores_t[
                    torch.as_tensor(seen_r, dtype=torch.long, device=self.device),
                    torch.as_tensor(seen_c, dtype=torch.long, device=self.device),
                ] = float("-inf")
            _, topk_t = torch.topk(scores_t, k=k, dim=1, largest=True, sorted=True)
            topk = topk_t.cpu().numpy()

            pos_dense = val.positives_by_user[start:end].toarray().astype(bool)
            n_pos = pos_dense.sum(axis=1)
            hits = pos_dense[np.arange(end - start)[:, None], topk].astype(np.float64)
            dcg = np.sum(hits * discounts[None, :], axis=1)
            ideal_len = np.minimum(n_pos, k)
            idcg = np.where(ideal_len > 0, cum_idcg[np.maximum(ideal_len - 1, 0)], 1.0)
            ndcg_sum += float(np.sum(dcg / idcg))

        return ndcg_sum / n_eval

    def fit(self, dataset: PreparedDataset, verbose: bool = True, **kwargs) -> dict[str, list[float]]:
        self._init_parameters(dataset.n_users, dataset.n_items, dataset.global_mean)
        optimizer, scheduler = self._make_optimizer_and_scheduler(mode="min")

        u_all = torch.from_numpy(np.array(dataset.train_user, copy=True)).to(device=self.device, dtype=torch.long)
        i_all = torch.from_numpy(np.array(dataset.train_item, copy=True)).to(device=self.device, dtype=torch.long)
        r_all = torch.from_numpy(np.array(dataset.train_rating, copy=True)).to(device=self.device, dtype=torch.float32)

        n_train = len(r_all)
        history: dict[str, list[float]] = {
            "train_rmse": [],
            "val_mae": [],
            "val_rmse": [],
            "lr": [],
            "epoch_sec": [],
        }
        best_val_mae = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = torch.randperm(n_train, device=self.device)
            sq_err_sum = 0.0

            for start in range(0, n_train, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub, ib, rb = u_all[idx], i_all[idx], r_all[idx]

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
            cur_lr = float(optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - t0
            history["train_rmse"].append(train_rmse)
            history["val_mae"].append(val_mae)
            history["val_rmse"].append(val_rmse)
            history["lr"].append(cur_lr)
            history["epoch_sec"].append(round(elapsed, 3))

            if verbose:
                print(
                    f"[{self.name}] Epoch {epoch:02d}/{self.epochs} | lr={cur_lr:.2e} | "
                    f"train_rmse={train_rmse:.4f} | val_mae={val_mae:.4f} | "
                    f"val_rmse={val_rmse:.4f} | {elapsed:.2f}s"
                )

            if not np.isnan(val_mae):
                scheduler.step(val_mae)
                if val_mae + 1e-4 < best_val_mae:
                    best_val_mae = val_mae
                    best_state = self._snapshot_state()
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        if verbose:
                            print(f"[{self.name}] Early stopping na época {epoch} (melhor val_mae={best_val_mae:.4f}).")
                        break

        self._restore_state(best_state)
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

    def hyperparams_dict(self) -> dict:
        return {
            "n_factors": self.n_factors,
            "lr": self.lr,
            "lr_factor": self.lr_factor,
            "lr_patience": self.lr_patience,
            "min_lr": self.min_lr,
            "reg_factors": self.reg_factors,
            "reg_bias": self.reg_bias,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "mu": self.mu,
            "use_bias": self.use_bias,
            "non_negative": self.non_negative,
        }

    def save_artifacts(self, output_dir, dataset: PreparedDataset, extra: dict | None = None):
        payload = self.hyperparams_dict()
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
        kwargs.setdefault("reg_factors", 0.05)
        kwargs.setdefault("reg_bias", 0.0)
        super().__init__(name="pmf", **kwargs)


class BiasedMF(_BasePyTorchMF):
    """Biased Matrix Factorization (r_hat = mu + b_u + b_i + p_u · q_i)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("use_bias", True)
        kwargs.setdefault("non_negative", False)
        kwargs.setdefault("use_global_mean", True)
        kwargs.setdefault("reg_factors", 0.08)
        kwargs.setdefault("reg_bias", 0.02)
        super().__init__(name="biased_mf", **kwargs)


class NMF(_BasePyTorchMF):
    """Non-Negative Matrix Factorization (P >= 0, Q >= 0 via gradiente projetado)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("use_bias", False)
        kwargs.setdefault("non_negative", True)
        kwargs.setdefault("use_global_mean", False)
        kwargs.setdefault("reg_factors", 0.05)
        kwargs.setdefault("reg_bias", 0.0)
        super().__init__(name="nmf", **kwargs)


class _BaseImplicitMF(_BasePyTorchMF):
    """Base para modelos implícitos com amostragem negativa, LR scheduler e early stopping em NDCG@10."""

    def __init__(self, name: str, positive_threshold: float = 4.0, **kwargs) -> None:
        kwargs.setdefault("use_bias", True)
        kwargs.setdefault("non_negative", False)
        kwargs.setdefault("use_global_mean", False)
        super().__init__(name=name, **kwargs)
        self.positive_threshold = positive_threshold

    def _batch_loss(self, ub: torch.Tensor, ib: torch.Tensor, n_items: int) -> tuple[torch.Tensor, float]:
        raise NotImplementedError

    def fit(self, dataset: PreparedDataset, verbose: bool = True, **kwargs) -> dict[str, list[float]]:
        self._init_parameters(dataset.n_users, dataset.n_items, global_mean=0.0)
        optimizer, scheduler = self._make_optimizer_and_scheduler(mode="max")

        pos_mask = dataset.train_rating >= self.positive_threshold
        u_pos = torch.from_numpy(np.array(dataset.train_user[pos_mask], copy=True)).to(device=self.device, dtype=torch.long)
        i_pos = torch.from_numpy(np.array(dataset.train_item[pos_mask], copy=True)).to(device=self.device, dtype=torch.long)
        n_pos = len(u_pos)
        if n_pos == 0:
            raise ValueError(f"Nenhuma interação positiva no treino para treinar {self.name}.")

        history: dict[str, list[float]] = {"train_loss": [], "val_ndcg10": [], "lr": [], "epoch_sec": []}
        best_ndcg = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            perm = torch.randperm(n_pos, device=self.device)
            loss_sum = 0.0
            n_batches = 0

            for start in range(0, n_pos, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss, raw_loss = self._batch_loss(u_pos[idx], i_pos[idx], dataset.n_items)
                loss.backward()
                optimizer.step()
                loss_sum += raw_loss
                n_batches += 1

            avg_loss = loss_sum / max(1, n_batches)
            val_ndcg = self._eval_validation_ndcg10(dataset)
            cur_lr = float(optimizer.param_groups[0]["lr"])
            elapsed = time.perf_counter() - t0
            history["train_loss"].append(avg_loss)
            history["val_ndcg10"].append(val_ndcg)
            history["lr"].append(cur_lr)
            history["epoch_sec"].append(round(elapsed, 3))

            if verbose:
                print(
                    f"[{self.name}] Epoch {epoch:02d}/{self.epochs} | lr={cur_lr:.2e} | "
                    f"train_loss={avg_loss:.4f} | val_ndcg@10={val_ndcg:.4f} | {elapsed:.2f}s"
                )

            if not np.isnan(val_ndcg):
                scheduler.step(val_ndcg)
                if val_ndcg > best_ndcg + 1e-4:
                    best_ndcg = val_ndcg
                    best_state = self._snapshot_state()
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        if verbose:
                            print(f"[{self.name}] Early stopping na época {epoch} (melhor val_ndcg@10={best_ndcg:.4f}).")
                        break

        self._restore_state(best_state)
        return history

    @torch.no_grad()
    def predict_ratings(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Retorna escores latentes de ordenação (não calibrados na escala 0.5–5.0)."""
        assert self.P is not None and self.Q is not None
        out = np.empty(len(user_idx), dtype=np.float32)
        chunk = 524_288
        for start in range(0, len(user_idx), chunk):
            u_t = torch.as_tensor(user_idx[start : start + chunk], dtype=torch.long, device=self.device)
            i_t = torch.as_tensor(item_idx[start : start + chunk], dtype=torch.long, device=self.device)
            pred, _, _ = self._forward_pairs(u_t, i_t)
            out[start : start + chunk] = pred.cpu().numpy()
        return out


class BPRMF(_BaseImplicitMF):
    """Bayesian Personalized Ranking MF com múltiplos negativos por interação positiva."""

    def __init__(self, neg_samples: int = 4, **kwargs) -> None:
        kwargs.setdefault("n_factors", 96)
        kwargs.setdefault("reg_factors", 2e-3)
        kwargs.setdefault("reg_bias", 2e-3)
        kwargs.setdefault("epochs", 40)
        kwargs.setdefault("patience", 6)
        super().__init__(name="bpr_mf", **kwargs)
        self.neg_samples = neg_samples

    def hyperparams_dict(self) -> dict:
        d = super().hyperparams_dict()
        d["neg_samples"] = self.neg_samples
        d["positive_threshold"] = self.positive_threshold
        return d

    def _batch_loss(self, ub: torch.Tensor, ib: torch.Tensor, n_items: int) -> tuple[torch.Tensor, float]:
        assert self.P is not None and self.Q is not None
        jb = torch.randint(0, n_items, size=(len(ub), self.neg_samples), device=self.device)
        pu = self.P[ub].unsqueeze(1)
        qi = self.Q[ib].unsqueeze(1)
        qj = self.Q[jb]

        x_uij = (pu * (qi - qj)).sum(dim=-1)
        if self.b_i is not None:
            x_uij = x_uij + self.b_i[ib].unsqueeze(1) - self.b_i[jb]

        bpr = -torch.nn.functional.logsigmoid(x_uij).mean()
        reg = self.reg_factors * (
            pu.squeeze(1).pow(2).sum(dim=1).mean()
            + qi.squeeze(1).pow(2).sum(dim=1).mean()
            + qj.pow(2).sum(dim=-1).mean()
        )
        if self.b_i is not None:
            reg = reg + self.reg_bias * (self.b_i[ib].pow(2).mean() + self.b_i[jb].pow(2).mean())
        return bpr + reg, float(bpr.detach().item())


class WeightedMF(_BaseImplicitMF):
    """Weighted Matrix Factorization (MSE implícito com amostragem negativa calibrada em GPU)."""

    def __init__(self, neg_samples: int = 8, neg_weight: float = 0.8, **kwargs) -> None:
        kwargs.setdefault("n_factors", 64)
        kwargs.setdefault("lr", 1e-3)
        kwargs.setdefault("reg_factors", 0.1)
        kwargs.setdefault("reg_bias", 0.1)
        kwargs.setdefault("epochs", 30)
        kwargs.setdefault("patience", 5)
        super().__init__(name="weighted_mf", **kwargs)
        self.neg_samples = neg_samples
        self.neg_weight = neg_weight

    def hyperparams_dict(self) -> dict:
        d = super().hyperparams_dict()
        d["neg_samples"] = self.neg_samples
        d["neg_weight"] = self.neg_weight
        d["positive_threshold"] = self.positive_threshold
        return d

    def _batch_loss(self, ub: torch.Tensor, ib: torch.Tensor, n_items: int) -> tuple[torch.Tensor, float]:
        u_neg = ub.repeat_interleave(self.neg_samples)
        j_neg = torch.randint(0, n_items, size=(len(ub) * self.neg_samples,), device=self.device)

        pred_pos, pu_pos, qi_pos = self._forward_pairs(ub, ib)
        pred_neg, _, qj_neg = self._forward_pairs(u_neg, j_neg)

        pos_loss = ((pred_pos - 1.0) ** 2).mean()
        neg_loss = self.neg_weight * (pred_neg ** 2).mean()
        reg = self.reg_factors * (
            pu_pos.pow(2).sum(dim=1).mean() + qi_pos.pow(2).sum(dim=1).mean() + qj_neg.pow(2).sum(dim=1).mean()
        )
        if self.b_u is not None and self.b_i is not None:
            reg = reg + self.reg_bias * (
                self.b_u[ub].pow(2).mean() + self.b_i[ib].pow(2).mean() + self.b_i[j_neg].pow(2).mean()
            )
        return pos_loss + neg_loss + reg, float((pos_loss + neg_loss).detach().item())


MODEL_REGISTRY: dict[Literal["pmf", "biased_mf", "nmf", "bpr_mf", "weighted_mf"], type[_BasePyTorchMF]] = {
    "pmf": PMF,
    "biased_mf": BiasedMF,
    "nmf": NMF,
    "bpr_mf": BPRMF,
    "weighted_mf": WeightedMF,
}
