# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""HDBSCAN density-based clustering on UMAP-reduced embeddings."""

import logging

import hdbscan
import numpy as np
import pandas as pd

from src.utils.config import settings

logger = logging.getLogger(__name__)


def run_hdbscan(
    df: pd.DataFrame,
    umap_embeddings: np.ndarray,
) -> tuple[pd.DataFrame, hdbscan.HDBSCAN]:
    """Fit HDBSCAN on the 5D UMAP projection. Adds cluster_hdbscan and hdbscan_probability columns."""
    cfg = settings.hdbscan
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=cfg.min_cluster_size,
        min_samples=cfg.min_samples,
        cluster_selection_epsilon=cfg.cluster_selection_epsilon,
        cluster_selection_method=cfg.cluster_selection_method,
        metric=cfg.metric,
        prediction_data=True,
    )
    labels = clusterer.fit_predict(umap_embeddings)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    logger.info(
        "HDBSCAN: %d clusters, %d noise points (%.1f%%)",
        n_clusters,
        n_noise,
        n_noise / len(labels) * 100,
    )

    df = df.copy()
    df["cluster_hdbscan"] = labels
    df["hdbscan_probability"] = clusterer.probabilities_
    return df, clusterer
