# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""UMAP dimensionality reduction — separate runs for clustering and visualization."""

import logging
from pathlib import Path

import numpy as np
import umap

from src.utils.config import settings

logger = logging.getLogger(__name__)


def reduce(
    embeddings: np.ndarray,
    n_components: int,
    min_dist: float | None = None,
    tag: str = "",
    output_path: str | Path | None = None,
) -> np.ndarray:
    cfg = settings.umap
    _min_dist = min_dist if min_dist is not None else cfg.min_dist
    logger.info(
        "UMAP reduction: %d dims → %d dims (min_dist=%.2f)",
        embeddings.shape[1], n_components, _min_dist,
    )

    reducer = umap.UMAP(
        n_neighbors=cfg.n_neighbors,
        min_dist=_min_dist,
        n_components=n_components,
        metric=cfg.metric,
        random_state=cfg.random_state,
    )
    reduced = reducer.fit_transform(embeddings)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, reduced)
        logger.info("Saved %s UMAP to %s", tag, path)

    return reduced


def reduce_for_clustering(embeddings: np.ndarray) -> np.ndarray:
    """5D reduction for HDBSCAN: min_dist=0.0 preserves local density."""
    return reduce(
        embeddings,
        n_components=settings.umap.n_components_cluster,
        min_dist=settings.umap.min_dist_cluster,
        tag="5D",
        output_path="data/features/umap_5d.npy",
    )


def reduce_for_visualization(embeddings: np.ndarray) -> np.ndarray:
    """2D reduction for scatter plot: min_dist=0.1 gives a readable layout."""
    return reduce(
        embeddings,
        n_components=settings.umap.n_components_viz,
        min_dist=settings.umap.min_dist,
        tag="2D",
        output_path="data/features/umap_2d.npy",
    )
