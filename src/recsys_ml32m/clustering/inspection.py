"""Validação quantitativa (Silhouette, distribuição de tamanhos) e inspeção qualitativa dos clusters."""

from __future__ import annotations

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from recsys_ml32m.clustering.algorithms import ClusteringResult, _l2_normalize_dense


def _stratified_sample_indices(labels: np.ndarray, sample_size: int, seed: int) -> np.ndarray:
    """Amostra estratificada preservando clusters com >= 2 itens para cálculo seguro de Silhouette."""
    rng = np.random.default_rng(seed)
    n_total = len(labels)
    if n_total <= sample_size:
        return np.arange(n_total, dtype=np.int32)

    counts = np.bincount(labels)
    chosen: list[np.ndarray] = []
    for cid, cnt in enumerate(counts):
        if cnt < 2:
            continue
        members = np.flatnonzero(labels == cid)
        take = max(2, int(round(sample_size * (cnt / n_total))))
        take = min(take, len(members))
        chosen.append(rng.choice(members, size=take, replace=False))
    if not chosen:
        return np.arange(min(sample_size, n_total), dtype=np.int32)
    idx = np.concatenate(chosen)
    if len(idx) > sample_size:
        idx = rng.choice(idx, size=sample_size, replace=False)
    return np.sort(idx).astype(np.int32)


def summarize_clustering(
    result: ClusteringResult,
    features: np.ndarray | None = None,
    sample_size: int = 5000,
    seed: int = 42,
) -> dict:
    """Calcula distribuição de tamanhos dos clusters e Silhouette em amostra estratificada."""
    counts = np.bincount(result.labels, minlength=result.n_clusters)
    nonzero = counts[counts > 0]
    probs = nonzero / nonzero.sum()
    entropy = float(-np.sum(probs * np.log2(probs)))

    summary = {
        "clustering": result.name,
        "algorithm": result.metadata.get("algorithm", result.name),
        "n_clusters": int(result.n_clusters),
        "fit_sec": result.fit_sec,
        "min_size": int(nonzero.min()),
        "p25_size": float(np.percentile(nonzero, 25)),
        "median_size": float(np.median(nonzero)),
        "mean_size": float(np.mean(nonzero)),
        "p75_size": float(np.percentile(nonzero, 75)),
        "max_size": int(nonzero.max()),
        "pct_largest_cluster": float(nonzero.max() / len(result.labels)),
        "size_entropy_bits": entropy,
        "n_clusters_ge_10": int((nonzero >= 10).sum()),
        "silhouette_cosine": float("nan"),
        "silhouette_euclidean": float("nan"),
    }

    if features is not None and result.n_clusters >= 2:
        idx = _stratified_sample_indices(result.labels, sample_size=sample_size, seed=seed)
        sub_labels = result.labels[idx]
        if len(np.unique(sub_labels)) >= 2:
            sub_feats = features[idx].astype(np.float32)
            # Evita erro de cosseno em vetores nulos
            norms = np.linalg.norm(sub_feats, axis=1)
            non_zero_mask = norms > 0
            if non_zero_mask.sum() > len(np.unique(sub_labels)) and len(np.unique(sub_labels[non_zero_mask])) >= 2:
                summary["silhouette_cosine"] = float(
                    silhouette_score(sub_feats[non_zero_mask], sub_labels[non_zero_mask], metric="cosine")
                )
            summary["silhouette_euclidean"] = float(silhouette_score(sub_feats, sub_labels, metric="euclidean"))

    return summary


def build_cluster_profiles(
    result: ClusteringResult,
    catalog_df: pd.DataFrame,
    features: np.ndarray | None = None,
    top_n_clusters: int = 15,
    top_n_movies: int = 5,
    min_ratings_for_example: int = 20,
) -> pd.DataFrame:
    """Gera tabela interpretável com gêneros predominantes e exemplos de filmes por cluster."""
    labels = result.labels
    n_items = len(labels)
    titles = catalog_df["title"].fillna("").astype(str).to_numpy()
    genres_arr = catalog_df["genres"].fillna("").astype(str).to_numpy()
    n_ratings = catalog_df["n_notas_treino"].to_numpy() if "n_notas_treino" in catalog_df.columns else np.ones(n_items)

    feats_norm = _l2_normalize_dense(features) if features is not None else None
    counts = np.bincount(labels, minlength=result.n_clusters)
    cluster_ids = np.arange(result.n_clusters)[:top_n_clusters]

    rows: list[dict] = []
    for cid in cluster_ids:
        members = np.flatnonzero(labels == cid)
        if len(members) == 0:
            continue

        genre_counter: Counter[str] = Counter()
        for g_str in genres_arr[members]:
            if g_str:
                for tok in g_str.split("|"):
                    genre_counter[tok] += 1
            else:
                genre_counter["(sem gênero)"] += 1
        top_genres = ", ".join(
            f"{g} ({100.0 * cnt / len(members):.0f}%)" for g, cnt in genre_counter.most_common(3)
        )

        # Filmes mais populares do cluster
        pop_order = members[np.argsort(-n_ratings[members])]
        pop_examples = " | ".join(
            f"{titles[idx]} [{genres_arr[idx] or '-'}]" for idx in pop_order[:top_n_movies]
        )

        # Filmes representativos próximos do centroide (entre títulos minimamente conhecidos)
        rep_examples = ""
        if feats_norm is not None:
            centroid = feats_norm[members].mean(axis=0)
            c_norm = np.linalg.norm(centroid)
            if c_norm > 0:
                centroid /= c_norm
            pool = members[n_ratings[members] >= min_ratings_for_example]
            if len(pool) < top_n_movies:
                pool = members
            sims = feats_norm[pool] @ centroid
            rep_order = pool[np.argsort(-sims)]
            rep_examples = " | ".join(
                f"{titles[idx]} [{genres_arr[idx] or '-'}]" for idx in rep_order[:top_n_movies]
            )

        rows.append(
            {
                "cluster_id": int(cid),
                "size": int(len(members)),
                "pct_catalog": round(100.0 * len(members) / n_items, 2),
                "mean_ratings": round(float(n_ratings[members].mean()), 1),
                "median_ratings": round(float(np.median(n_ratings[members])), 1),
                "top_genres": top_genres,
                "top_popular_movies": pop_examples,
                "centroid_examples": rep_examples,
            }
        )

    return pd.DataFrame(rows)


def plot_clusters_2d(
    features: np.ndarray,
    result: ClusteringResult,
    catalog_df: pd.DataFrame,
    output_path,
    sample_size: int = 4000,
    seed: int = 42,
):
    """Projeção PCA 2D lado a lado: clusters descobertos vs. gênero principal editorial."""
    from pathlib import Path

    idx = _stratified_sample_indices(result.labels, sample_size=sample_size, seed=seed)
    sub_feats = _l2_normalize_dense(features[idx])
    coords = PCA(n_components=2, random_state=seed).fit_transform(sub_feats)
    sub_labels = result.labels[idx]

    # Gênero principal (primeiro listado em movies.csv) para contraste visual
    raw_genres = catalog_df["genres"].iloc[idx].fillna("").astype(str).tolist()
    primary_genres = [g.split("|")[0] if g else "Sem gênero" for g in raw_genres]
    top_genres = [g for g, _ in Counter(primary_genres).most_common(8)]
    genre_cat = [g if g in top_genres else "Outros" for g in primary_genres]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    top_c = min(10, result.n_clusters)
    for cid in range(top_c):
        mask = sub_labels == cid
        ax1.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.55, label=f"C{cid}")
    other_mask = sub_labels >= top_c
    if other_mask.any():
        ax1.scatter(coords[other_mask, 0], coords[other_mask, 1], s=8, alpha=0.25, color="lightgray", label="Outros")
    ax1.set_title(f"Clusters Descobertos ({result.name})")
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.legend(fontsize=7, ncol=2, markerscale=1.8)
    ax1.grid(True, alpha=0.2)

    for g_name in [*top_genres, "Outros"]:
        mask = np.array([g == g_name for g in genre_cat])
        if mask.any():
            ax2.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.55, label=g_name)
    ax2.set_title("Gênero Principal (movies.csv)")
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.legend(fontsize=7, ncol=2, markerscale=1.8)
    ax2.grid(True, alpha=0.2)

    fig.suptitle(f"Projeção PCA 2D dos Filmes — {result.name}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_cluster_comparison(
    summaries_df: pd.DataFrame,
    output_path,
    title: str = "Comparação dos Métodos de Clusterização no Catálogo ML-32M",
):
    """Plota Silhouette (cosseno), número de clusters ativos e equilíbrio de tamanho."""
    from pathlib import Path

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    names = summaries_df["clustering"].tolist()
    x = np.arange(len(names))

    axes[0].bar(x, summaries_df["silhouette_cosine"].fillna(0.0), color="#2b6cb0")
    axes[0].set_title("Silhouette (Cosseno, amostra estratificada)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, summaries_df["pct_largest_cluster"] * 100.0, color="#c05621")
    axes[1].set_title("% do Catálogo no Maior Cluster (menor = mais equilibrado)")
    axes[1].set_ylabel("% dos filmes")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(x, summaries_df["size_entropy_bits"], color="#2f855a")
    axes[2].set_title("Entropia da Distribuição de Tamanhos (bits)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
