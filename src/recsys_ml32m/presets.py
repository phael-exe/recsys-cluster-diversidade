"""Configurações calibradas e documentação estruturada dos hiperparâmetros da Fase 1."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from recsys_ml32m.baselines import MostPopularBaseline, UserItemBiasBaseline
from recsys_ml32m.models import BPRMF, BiasedMF, NMF, PMF, PureSVD, RecommenderModel, WeightedMF

PARAMETER_CATALOG: list[dict[str, str]] = [
    {
        "parametro": "n_factors (k)",
        "valor_padrao": "64 (PMF/BiasedMF/NMF/WMF) | 48 (PureSVD) | 96 (BPRMF)",
        "o_que_faz": "Dimensão do espaço latente (colunas de P e Q).",
        "justificativa": (
            "k=64 equilibra capacidade semântica e custo para clusterização em 50.977 filmes; "
            "no piloto, BPRMF subiu de NDCG@10 0,1168 (k=64) para 0,1231 (k=96), enquanto "
            "PureSVD atingiu pico de 0,1662 em k=48 antes de começar a incorporar ruído."
        ),
    },
    {
        "parametro": "lr + ReduceLROnPlateau",
        "valor_padrao": "3e-3 (1e-3 no WeightedMF), factor=0.5, lr_patience=2, min_lr=1e-4",
        "o_que_faz": "Passo inicial do Adam com redução automática pela metade ao estagnar.",
        "justificativa": (
            "Evita oscilação tardia nos mínimos de val_mae e val_ndcg@10. WeightedMF exige lr=1e-3 "
            "para não divergir/overfittar nas primeiras épocas sobre negativos amostrados."
        ),
    },
    {
        "parametro": "reg_factors / reg_bias",
        "valor_padrao": "BiasedMF (0.08/0.02) | PMF/NMF (0.05/0) | BPRMF (2e-3) | WMF (0.10)",
        "o_que_faz": "Penalização L2 sobre embeddings P/Q e vieses b_u/b_i.",
        "justificativa": (
            "No piloto, elevar reg_factors de 0.02→0.08 no BiasedMF reduziu MAE de 0,6786→0,6670; "
            "no WMF, elevar de 1e-4→0.10 eliminou o colapso pós-época 7 e elevou NDCG@10 de 0,0825→0,1132."
        ),
    },
    {
        "parametro": "epochs / patience",
        "valor_padrao": "30–40 épocas máx., patience=5–6 na validação",
        "o_que_faz": "Orçamento de épocas com parada antecipada e restauração do melhor checkpoint.",
        "justificativa": (
            "Modelos explícitos convergem em ~8–25 épocas por val_mae; BPRMF continua melhorando até "
            "~30–35 épocas por val_ndcg@10. Early stopping garante nunca parar cedo nem overfittar."
        ),
    },
    {
        "parametro": "batch_size",
        "valor_padrao": "131072 (Colab L4) | 32768–65536 (local)",
        "o_que_faz": "Tamanho do mini-lote de interações por passo na GPU.",
        "justificativa": (
            "Na base de 25,6M notas, 131.072 resulta em ~196 passos/época (~1–2s/época na L4) "
            "com gradientes estáveis e excelente ocupação de GPU."
        ),
    },
    {
        "parametro": "neg_samples / neg_weight",
        "valor_padrao": "BPRMF (neg_samples=4) | WeightedMF (neg_samples=8, neg_weight=0.8)",
        "o_que_faz": "Número de itens não vistos amostrados por positivo e peso dos negativos no WMF.",
        "justificativa": (
            "Aumentar negativos por positivo reduz variância em 50.977 itens: no piloto, BPRMF (4 neg.) "
            "alcançou NDCG@10=0,1231 e WMF (8 neg., peso 0.8) saltou para NDCG@10=0,1132."
        ),
    },
    {
        "parametro": "weighting / positive_threshold (PureSVD)",
        "valor_padrao": "weighting='pos_excess', threshold=4.0, n_iter=7",
        "o_que_faz": "Pondera interações positivas por (nota - 3.0) antes do TruncatedSVD.",
        "justificativa": (
            "Alinhado ao protocolo (relevante >= 4.0) e ao planejamento (Truncated SVD), diferencia notas "
            "4.0, 4.5 e 5.0 e obteve NDCG@10=0,1662 no piloto em <1s."
        ),
    },
]

RATING_MODELS = {"bias_baseline", "pmf", "biased_mf", "nmf"}
ALL_MODEL_NAMES = (
    "most_popular",
    "bias_baseline",
    "pmf",
    "biased_mf",
    "nmf",
    "pure_svd",
    "bpr_mf",
    "weighted_mf",
)


def parameter_table_df() -> pd.DataFrame:
    """Retorna tabela legível com todos os parâmetros e suas justificativas."""
    return pd.DataFrame(PARAMETER_CATALOG)


def build_tuned_models(
    names: Sequence[str] = ALL_MODEL_NAMES,
    batch_size: int = 65536,
    device: str = "auto",
    seed: int = 42,
    n_factors_override: int | None = None,
    epochs_override: int | None = None,
    patience_override: int | None = None,
    lr_override: float | None = None,
) -> list[RecommenderModel]:
    """Instancia os modelos da Fase 1 com os hiperparâmetros calibrados no piloto."""
    built: list[RecommenderModel] = []
    for name in names:
        common_gpu = {
            "batch_size": batch_size,
            "device": device,
            "seed": seed,
        }
        if n_factors_override is not None:
            common_gpu["n_factors"] = n_factors_override
        if epochs_override is not None:
            common_gpu["epochs"] = epochs_override
        if patience_override is not None:
            common_gpu["patience"] = patience_override
        if lr_override is not None:
            common_gpu["lr"] = lr_override

        if name == "most_popular":
            built.append(MostPopularBaseline())
        elif name == "bias_baseline":
            built.append(UserItemBiasBaseline())
        elif name == "pmf":
            built.append(PMF(**common_gpu))
        elif name == "biased_mf":
            built.append(BiasedMF(**common_gpu))
        elif name == "nmf":
            built.append(NMF(**common_gpu))
        elif name == "pure_svd":
            svd_k = n_factors_override if n_factors_override is not None else 48
            built.append(PureSVD(n_factors=svd_k, seed=seed))
        elif name == "bpr_mf":
            built.append(BPRMF(**common_gpu))
        elif name == "weighted_mf":
            built.append(WeightedMF(**common_gpu))
        else:
            raise ValueError(f"Modelo desconhecido: {name}. Opções: {ALL_MODEL_NAMES}")
    return built
