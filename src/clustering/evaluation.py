# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Cluster quality metrics: silhouette score, Davies-Bouldin index, elbow selection."""

import logging

import numpy as np
import pandas as pd
import scipy.sparse
from sklearn.metrics import davies_bouldin_score, silhouette_score

logger = logging.getLogger(__name__)


def evaluate_clustering(
    embeddings: np.ndarray,
    labels: np.ndarray,
    prefix: str = "hdbscan",
) -> dict:
    """Silhouette and Davies-Bouldin on non-noise (label >= 0) points."""
    mask = labels >= 0
    n_valid = int(mask.sum())
    unique_labels = np.unique(labels[mask])

    if n_valid < 2 or len(unique_labels) < 2:
        logger.warning(
            "Too few non-noise points (%d) or clusters (%d) to evaluate",
            n_valid,
            len(unique_labels),
        )
        return {}

    sil = float(silhouette_score(embeddings[mask], labels[mask]))
    dbi = float(davies_bouldin_score(embeddings[mask], labels[mask]))
    noise_frac = float((~mask).sum()) / len(labels)

    metrics = {
        f"{prefix}_n_clusters": int(len(unique_labels)),
        f"{prefix}_n_noise": int((~mask).sum()),
        f"{prefix}_noise_fraction": round(noise_frac, 4),
        f"{prefix}_silhouette": round(sil, 4),
        f"{prefix}_davies_bouldin": round(dbi, 4),
    }
    logger.info(
        "%s — clusters=%d  noise=%.1f%%  silhouette=%.3f  DB=%.3f",
        prefix,
        metrics[f"{prefix}_n_clusters"],
        noise_frac * 100,
        sil,
        dbi,
    )
    return metrics


def evaluate_kmeans_sweep(
    tfidf_matrix: scipy.sparse.csr_matrix,
    kmeans_results: dict[int, dict],
) -> pd.DataFrame:
    """Compute silhouette and Davies-Bouldin for every k in the sweep."""
    dense = tfidf_matrix.toarray()
    rows = []
    for k, res in kmeans_results.items():
        labels = res["labels"]
        sil = float(silhouette_score(tfidf_matrix, labels, metric="cosine"))
        dbi = float(davies_bouldin_score(dense, labels))
        inertia = float(res["model"].inertia_)
        rows.append(
            {"k": k, "silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4), "inertia": round(inertia, 1)}
        )
        logger.debug("k=%d: sil=%.3f  DB=%.3f  inertia=%.1f", k, sil, dbi, inertia)

    df = pd.DataFrame(rows).set_index("k")
    logger.info("K-Means evaluation: k=%d to k=%d", df.index.min(), df.index.max())
    return df


def select_optimal_k(eval_df: pd.DataFrame) -> int:
    """Return k with the highest silhouette score."""
    return int(eval_df["silhouette"].idxmax())
