"""Visualizações comparativas inspiradas em Bobadilla et al. (2024, arXiv:2410.17644)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_curves(
    curves_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Comparação dos Modelos de Fatoração de Matrizes (N = 1..10)",
) -> Path:
    """Gera painel 2x3 com Precision@N, Recall@N, NDCG@N, ILD_genre@N e Novelty@N."""
    metrics = [
        ("precision", "Precision@N", 1),
        ("recall", "Recall@N", 1),
        ("ndcg", "NDCG@N", 1),
        ("ild_genre", "Diversity (ILD Gêneros@N)", 2),
        ("novelty", "Novelty (bits@N)", 1),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes_flat = axes.ravel()

    for ax, (col, ylabel, min_n) in zip(axes_flat, metrics):
        sub = curves_df.loc[curves_df["N"] >= min_n]
        for model_name, grp in sub.groupby("model", sort=False):
            ax.plot(grp["N"], grp[col], marker="o", linewidth=2, markersize=4, label=model_name)
        ax.set_xlabel("Número de recomendações (N)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes_flat[-1].axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
