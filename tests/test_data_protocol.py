"""Testes do carregamento e das regras do protocolo temporal."""

from pathlib import Path

import numpy as np
import pandas as pd

from recsys_ml32m.data import build_genre_matrix, load_prepared_dataset, map_known_ids


def test_map_known_ids_handles_unknown_and_order():
    vocab = np.array([10, 20, 50], dtype=np.int32)
    vals = np.array([5, 50, 15, 10, 99], dtype=np.int32)
    idx, mask = map_known_ids(vocab, vals)
    assert mask.tolist() == [False, True, False, True, False]
    assert idx.tolist() == [2, 0]


def test_build_genre_matrix_unit_norm_and_empty_token():
    genres = pd.Series(["Action|Comedy", "", "Action"])
    mat, vocab = build_genre_matrix(genres)
    assert "_SEM_GENERO_" in vocab
    norms = np.linalg.norm(mat, axis=1)
    assert np.allclose(norms, 1.0)
    # Filme sem gênero tem similaridade 0 com filmes com gênero e 1 consigo mesmo
    assert np.isclose(mat[1] @ mat[0], 0.0)


def test_load_prepared_dataset_masks_train_for_val_and_train_plus_val_for_test(tmp_path: Path):
    catalogo = pd.DataFrame(
        {
            "movieId": np.array([1, 2, 3, 4], dtype=np.int32),
            "title": ["M1", "M2", "M3", "M4"],
            "genres": ["Action", "Comedy", "Drama", ""],
            "sem_genero": [False, False, False, True],
            "n_notas_treino": np.array([2, 2, 1, 1], dtype=np.int32),
            "elegivel": [True, True, True, True],
        }
    )
    treino = pd.DataFrame(
        {
            "userId": np.array([10, 10, 20, 20, 30], dtype=np.int32),
            "movieId": np.array([1, 2, 1, 4, 3], dtype=np.int32),
            "rating": np.array([5.0, 3.0, 4.0, 2.0, 3.5], dtype=np.float32),
            "timestamp": np.array([1, 2, 3, 4, 4], dtype=np.int64),
        }
    )
    validacao = pd.DataFrame(
        {
            "userId": np.array([10, 20], dtype=np.int32),
            "movieId": np.array([3, 2], dtype=np.int32),
            "rating": np.array([4.5, 4.0], dtype=np.float32),
            "timestamp": np.array([5, 6], dtype=np.int64),
            "usuario_elegivel": [True, True],
            "filme_elegivel": [True, True],
            "elegivel": [True, True],
            "relevante": [True, True],
        }
    )
    teste = pd.DataFrame(
        {
            "userId": np.array([10], dtype=np.int32),
            "movieId": np.array([4], dtype=np.int32),
            "rating": np.array([5.0], dtype=np.float32),
            "timestamp": np.array([7], dtype=np.int64),
            "usuario_elegivel": [True],
            "filme_elegivel": [True],
            "elegivel": [True],
            "relevante": [True],
        }
    )
    catalogo.to_parquet(tmp_path / "catalogo.parquet", index=False)
    treino.to_parquet(tmp_path / "treino.parquet", index=False)
    validacao.to_parquet(tmp_path / "validacao.parquet", index=False)
    teste.to_parquet(tmp_path / "teste.parquet", index=False)
    (tmp_path / "auditoria.json").write_text('{"protocolo": {}}', encoding="utf-8")

    ds = load_prepared_dataset(tmp_path, include_test=True)
    # Usuário 10 na validação só viu {1, 2} (índices 0, 1)
    u10_val_seen = set(ds.validation.seen_by_user[0].nonzero()[1].tolist())
    assert u10_val_seen == {0, 1}
    # Usuário 10 no teste viu treino {1, 2} + validação {3} => índices {0, 1, 2}
    assert ds.test is not None
    u10_test_seen = set(ds.test.seen_by_user[0].nonzero()[1].tolist())
    assert u10_test_seen == {0, 1, 2}
