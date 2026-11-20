"""Carga e preparação do pacote temporal do MovieLens 32M."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def map_known_ids(vocab: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mapeia IDs arbitrários para índices contíguos de um vocabulário ordenado.

    Retorna `(indices_validos, mascara_validos)`.
    """
    if len(vocab) == 0 or len(values) == 0:
        empty_idx = np.empty(0, dtype=np.int32)
        empty_mask = np.zeros(len(values), dtype=bool)
        return empty_idx, empty_mask
    pos = np.searchsorted(vocab, values)
    clipped = np.minimum(pos, len(vocab) - 1)
    mask = (pos < len(vocab)) & (vocab[clipped] == values)
    return pos[mask].astype(np.int32), mask


def build_csr_from_pairs(
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    shape: tuple[int, int],
) -> csr_matrix:
    """Constrói matriz esparsa binária CSR deduplicada para pares `(linha, coluna)`."""
    if len(row_idx) == 0:
        return csr_matrix(shape, dtype=np.uint8)
    ones = np.ones(len(row_idx), dtype=np.uint8)
    mat = csr_matrix((ones, (row_idx, col_idx)), shape=shape, dtype=np.uint8)
    mat.sum_duplicates()
    mat.data[:] = 1
    return mat


def build_genre_matrix(genres_series: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Constrói matriz normalizada L2 `(n_itens, n_generos)` a partir de `genres`."""
    split_genres = genres_series.fillna("").astype(str).apply(
        lambda g: [tok for tok in g.split("|") if tok] if g else ["_SEM_GENERO_"]
    )
    vocab = sorted({tok for tokens in split_genres for tok in tokens})
    tok_to_col = {tok: idx for idx, tok in enumerate(vocab)}
    mat = np.zeros((len(split_genres), len(vocab)), dtype=np.float32)
    for row_idx, tokens in enumerate(split_genres):
        for tok in tokens:
            mat[row_idx, tok_to_col[tok]] = 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat /= norms
    return mat, vocab


@dataclass
class EvalSplit:
    """Conjunto de avaliação (validação ou teste) alinhado aos índices do treino."""

    name: str
    rating_user: np.ndarray
    rating_item: np.ndarray
    rating_value: np.ndarray
    eval_users: np.ndarray
    positives_by_user: csr_matrix
    seen_by_user: csr_matrix


@dataclass
class PreparedDataset:
    """Estrutura consolidada de treino, catálogo e avaliação do ML-32M."""

    user_ids: np.ndarray
    item_ids: np.ndarray
    train_user: np.ndarray
    train_item: np.ndarray
    train_rating: np.ndarray
    item_counts: np.ndarray
    total_train_ratings: int
    catalog: pd.DataFrame
    genre_matrix: np.ndarray
    genre_vocab: list[str]
    auditoria: dict
    validation: EvalSplit
    test: EvalSplit | None = None

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def global_mean(self) -> float:
        return float(self.train_rating.mean())


def _read_parquet_member(source: Path, member: str, columns: list[str] | None = None) -> pd.DataFrame:
    if source.is_dir():
        return pd.read_parquet(source / member, columns=columns)
    with ZipFile(source) as zf:
        with zf.open(member) as handle:
            return pd.read_parquet(handle, columns=columns)


def _read_auditoria(source: Path) -> dict:
    if source.is_dir():
        return json.loads((source / "auditoria.json").read_text(encoding="utf-8"))
    with ZipFile(source) as zf:
        return json.loads(zf.read("auditoria.json").decode("utf-8"))


def _build_eval_split(
    name: str,
    df: pd.DataFrame,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    history_frames: Iterable[tuple[np.ndarray, np.ndarray]],
) -> EvalSplit:
    elig = df.loc[df["elegivel"]]
    u_idx, u_mask = map_known_ids(user_ids, elig["userId"].to_numpy(dtype=np.int32))
    elig_sub = elig.iloc[u_mask] if not u_mask.all() else elig
    i_idx, i_mask = map_known_ids(item_ids, elig_sub["movieId"].to_numpy(dtype=np.int32))
    u_idx = u_idx[i_mask]
    elig_sub = elig_sub.iloc[i_mask] if not i_mask.all() else elig_sub
    r_val = elig_sub["rating"].to_numpy(dtype=np.float32)

    rel_mask = elig_sub["relevante"].to_numpy(dtype=bool)
    pos_u_all = u_idx[rel_mask]
    pos_i_all = i_idx[rel_mask]

    eval_users = np.unique(pos_u_all).astype(np.int32)
    pos_row, _ = map_known_ids(eval_users, pos_u_all)
    positives_by_user = build_csr_from_pairs(pos_row, pos_i_all, (len(eval_users), len(item_ids)))

    seen_rows: list[np.ndarray] = []
    seen_cols: list[np.ndarray] = []
    for hist_u, hist_i in history_frames:
        row_pos, mask_u = map_known_ids(eval_users, hist_u)
        if len(row_pos) == 0:
            continue
        seen_rows.append(row_pos)
        seen_cols.append(hist_i[mask_u])

    if seen_rows:
        all_rows = np.concatenate(seen_rows)
        all_cols = np.concatenate(seen_cols)
    else:
        all_rows = np.empty(0, dtype=np.int32)
        all_cols = np.empty(0, dtype=np.int32)
    seen_by_user = build_csr_from_pairs(all_rows, all_cols, (len(eval_users), len(item_ids)))

    return EvalSplit(
        name=name,
        rating_user=u_idx,
        rating_item=i_idx,
        rating_value=r_val,
        eval_users=eval_users,
        positives_by_user=positives_by_user,
        seen_by_user=seen_by_user,
    )


def _select_pilot_users(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    pilot_users: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    train_users = np.unique(train_df["userId"].to_numpy(dtype=np.int32))
    val_pos_users = np.unique(
        val_df.loc[val_df["elegivel"] & val_df["relevante"], "userId"].to_numpy(dtype=np.int32)
    )
    val_pos_users = np.intersect1d(train_users, val_pos_users, assume_unique=True)

    n_val_pick = min(len(val_pos_users), max(1, pilot_users // 2))
    picked_val = rng.choice(val_pos_users, size=n_val_pick, replace=False) if n_val_pick > 0 else np.empty(0, dtype=np.int32)

    remaining = np.setdiff1d(train_users, picked_val, assume_unique=True)
    n_rest = max(0, min(len(remaining), pilot_users - len(picked_val)))
    picked_rest = rng.choice(remaining, size=n_rest, replace=False) if n_rest > 0 else np.empty(0, dtype=np.int32)
    return np.sort(np.concatenate([picked_val, picked_rest])).astype(np.int32)


def load_prepared_dataset(
    source: str | Path,
    pilot_users: int | None = None,
    include_test: bool = False,
    seed: int = 42,
) -> PreparedDataset:
    """Carrega `ml32m_preparado_*.zip` (ou pasta extraída) respeitando o protocolo."""
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"Fonte de dados não encontrada: {source_path}")

    auditoria = _read_auditoria(source_path)
    catalogo = _read_parquet_member(source_path, "catalogo.parquet")
    train_df = _read_parquet_member(
        source_path, "treino.parquet", columns=["userId", "movieId", "rating"]
    )
    val_cols = ["userId", "movieId", "rating", "elegivel", "relevante"]
    val_df = _read_parquet_member(source_path, "validacao.parquet", columns=val_cols)
    test_df = (
        _read_parquet_member(source_path, "teste.parquet", columns=val_cols)
        if include_test
        else None
    )

    if pilot_users is not None:
        sampled_users = _select_pilot_users(train_df, val_df, pilot_users=pilot_users, seed=seed)
        train_df = train_df.loc[train_df["userId"].isin(sampled_users)].reset_index(drop=True)
        val_df = val_df.loc[val_df["userId"].isin(sampled_users)].reset_index(drop=True)
        if test_df is not None:
            test_df = test_df.loc[test_df["userId"].isin(sampled_users)].reset_index(drop=True)

    user_ids = np.unique(train_df["userId"].to_numpy(dtype=np.int32))
    item_ids = np.unique(train_df["movieId"].to_numpy(dtype=np.int32))

    train_u, _ = map_known_ids(user_ids, train_df["userId"].to_numpy(dtype=np.int32))
    train_i, _ = map_known_ids(item_ids, train_df["movieId"].to_numpy(dtype=np.int32))
    train_r = train_df["rating"].to_numpy(dtype=np.float32)
    del train_df

    item_counts = np.bincount(train_i, minlength=len(item_ids)).astype(np.int32)

    cat_sub = catalogo.loc[catalogo["movieId"].isin(item_ids)].copy()
    cat_sub = cat_sub.set_index("movieId").loc[item_ids].reset_index()
    genre_matrix, genre_vocab = build_genre_matrix(cat_sub["genres"])

    validation = _build_eval_split(
        name="validacao",
        df=val_df,
        user_ids=user_ids,
        item_ids=item_ids,
        history_frames=[(train_u, train_i)],
    )

    test_split = None
    if test_df is not None:
        val_u_known, val_u_mask = map_known_ids(user_ids, val_df["userId"].to_numpy(dtype=np.int32))
        val_sub = val_df.iloc[val_u_mask]
        val_i_known, val_i_mask = map_known_ids(item_ids, val_sub["movieId"].to_numpy(dtype=np.int32))
        val_u_known = val_u_known[val_i_mask]
        test_split = _build_eval_split(
            name="teste",
            df=test_df,
            user_ids=user_ids,
            item_ids=item_ids,
            history_frames=[(train_u, train_i), (val_u_known, val_i_known)],
        )

    return PreparedDataset(
        user_ids=user_ids,
        item_ids=item_ids,
        train_user=train_u,
        train_item=train_i,
        train_rating=train_r,
        item_counts=item_counts,
        total_train_ratings=len(train_r),
        catalog=cat_sub,
        genre_matrix=genre_matrix,
        genre_vocab=genre_vocab,
        auditoria=auditoria,
        validation=validation,
        test=test_split,
    )
