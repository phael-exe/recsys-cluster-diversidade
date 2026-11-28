"""Módulo de clusterização e inspeção qualitativa/quantitativa de filmes (Fase 2)."""

from recsys_ml32m.clustering.algorithms import (
    ClusteringResult,
    fit_latent_kmeans,
    fit_louvain_graph,
    fit_nmf_dominant,
    fit_sparse_spherical_kmeans,
)
from recsys_ml32m.clustering.inspection import (
    build_cluster_profiles,
    plot_cluster_comparison,
    plot_clusters_2d,
    summarize_clustering,
)

__all__ = [
    "ClusteringResult",
    "fit_latent_kmeans",
    "fit_nmf_dominant",
    "fit_sparse_spherical_kmeans",
    "fit_louvain_graph",
    "summarize_clustering",
    "build_cluster_profiles",
    "plot_clusters_2d",
    "plot_cluster_comparison",
]
