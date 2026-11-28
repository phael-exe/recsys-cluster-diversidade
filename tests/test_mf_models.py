"""Testes de treinamento, restrições e serialização dos modelos de MF, PureSVD e presets."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys_ml32m.baselines import MostPopularBaseline, UserItemBiasBaseline
from recsys_ml32m.data import EvalSplit, PreparedDataset
from recsys_ml32m.models import BPRMF, BiasedMF, NMF, PMF, PureSVD, WeightedMF
from recsys_ml32m.presets import build_tuned_models, parameter_table_df


def _make_synthetic_dataset() -> PreparedDataset:
    rng = np.random.default_rng(7)
    n_u, n_i = 20, 15
    u_true = rng.normal(size=(n_u, 4))
    v_true = rng.normal(size=(n_i, 4))
    pairs = [(u, i) for u in range(n_u) for i in range(n_i) if (u + i) % 2 == 0]
    train_u = np.array([p[0] for p in pairs], dtype=np.int32)
    train_i = np.array([p[1] for p in pairs], dtype=np.int32)
    raw = 3.5 + 0.5 * np.sum(u_true[train_u] * v_true[train_i], axis=1)
    train_r = np.clip(np.round(raw * 2) / 2, 0.5, 5.0).astype(np.float32)

    val_u = np.array([0, 1, 2], dtype=np.int32)
    val_i = np.array([1, 2, 3], dtype=np.int32)
    val_r = np.array([4.5, 4.0, 2.0], dtype=np.float32)
    eval_users = np.array([0, 1], dtype=np.int32)
    pos = csr_matrix(([1, 1], ([0, 1], [1, 2])), shape=(2, n_i), dtype=np.uint8)
    seen = csr_matrix((len(train_u), n_i), dtype=np.uint8)[:2]

    split = EvalSplit(
        name="validacao",
        rating_user=val_u,
        rating_item=val_i,
        rating_value=val_r,
        eval_users=eval_users,
        positives_by_user=pos,
        seen_by_user=seen,
    )
    return PreparedDataset(
        user_ids=np.arange(1, n_u + 1, dtype=np.int32),
        item_ids=np.arange(101, 101 + n_i, dtype=np.int32),
        train_user=train_u,
        train_item=train_i,
        train_rating=train_r,
        item_counts=np.bincount(train_i, minlength=n_i).astype(np.int32),
        total_train_ratings=len(train_r),
        catalog=pd.DataFrame({"movieId": np.arange(101, 101 + n_i, dtype=np.int32)}),
        genre_matrix=np.eye(n_i, dtype=np.float32),
        genre_vocab=[f"G{j}" for j in range(n_i)],
        auditoria={},
        validation=split,
    )


def test_mf_models_fit_non_negativity_and_artifacts(tmp_path: Path):
    ds = _make_synthetic_dataset()
    for model in (
        MostPopularBaseline(),
        UserItemBiasBaseline(),
        PMF(n_factors=4, epochs=3, batch_size=64, device="cpu"),
        BiasedMF(n_factors=4, epochs=3, batch_size=64, device="cpu"),
        NMF(n_factors=4, epochs=3, batch_size=64, device="cpu"),
        PureSVD(n_factors=4),
        BPRMF(n_factors=4, epochs=3, neg_samples=2, batch_size=64, device="cpu"),
        WeightedMF(n_factors=4, epochs=3, neg_samples=2, batch_size=64, device="cpu"),
    ):
        hist = model.fit(ds, verbose=False)
        if isinstance(model, (BPRMF, WeightedMF)):
            assert len(hist["val_ndcg10"]) >= 1
            assert len(hist["lr"]) >= 1
        elif isinstance(model, (PMF, BiasedMF, NMF)):
            assert len(hist["lr"]) >= 1

        preds = model.predict_ratings(ds.validation.rating_user, ds.validation.rating_item)
        assert preds.shape == (len(ds.validation.rating_value),)
        scores = model.score_user_batch(ds.validation.eval_users)
        assert scores.shape == (len(ds.validation.eval_users), ds.n_items)

        if isinstance(model, NMF):
            p_mat = model.get_user_embeddings()
            q_mat = model.get_item_embeddings()
            assert p_mat is not None and q_mat is not None
            assert (p_mat >= 0.0).all()
            assert (q_mat >= 0.0).all()

        out = model.save_artifacts(tmp_path / model.name, ds)
        assert (out / "model_meta.json").is_file()


def test_presets_and_parameter_table():
    models = build_tuned_models(batch_size=64, device="cpu")
    assert len(models) == 8
    df = parameter_table_df()
    assert {"parametro", "valor_padrao", "o_que_faz", "justificativa"}.issubset(df.columns)
