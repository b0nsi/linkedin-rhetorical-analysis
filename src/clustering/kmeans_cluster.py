# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""K-Means lexical clustering on TF-IDF features, used for contrast with HDBSCAN."""

import logging

import numpy as np
import scipy.sparse
from sklearn.cluster import KMeans

from src.utils.config import settings

logger = logging.getLogger(__name__)


def run_kmeans_sweep(
    tfidf_matrix: scipy.sparse.csr_matrix,
    k_range: range | None = None,
) -> dict[int, dict]:
    """Sweep k values and return fitted models + labels keyed by k."""
    cfg = settings.kmeans
    if k_range is None:
        k_range = range(cfg.k_range[0], cfg.k_range[1] + 1)

    results: dict[int, dict] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=cfg.random_state, n_init=cfg.n_init)
        labels = km.fit_predict(tfidf_matrix)
        results[k] = {"model": km, "labels": labels}
        logger.debug("k=%d: inertia=%.1f", k, km.inertia_)

    logger.info("K-Means sweep: k=%d → k=%d", min(results), max(results))
    return results


def run_kmeans(
    tfidf_matrix: scipy.sparse.csr_matrix,
    k: int,
) -> tuple[np.ndarray, KMeans]:
    """Fit K-Means for a specific k. Returns (labels, model)."""
    cfg = settings.kmeans
    km = KMeans(n_clusters=k, random_state=cfg.random_state, n_init=cfg.n_init)
    labels = km.fit_predict(tfidf_matrix)
    logger.info("K-Means k=%d: inertia=%.1f", k, km.inertia_)
    return labels, km
