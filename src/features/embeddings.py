# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Generate sentence embeddings using sentence-transformers."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.utils.config import settings

logger = logging.getLogger(__name__)


def generate_embeddings(
    df: pd.DataFrame,
    text_column: str = "text_clean",
    output_path: str | Path | None = "data/features/embeddings.npy",
) -> np.ndarray:
    """Compute sentence embeddings for all posts. Returns (n_posts, dim) array."""
    # Suppress the model load-report table and HF token notice at the source.
    try:
        import transformers
        transformers.logging.set_verbosity_error()
        import huggingface_hub.utils._logging as _hf_log
        _hf_log.set_verbosity_error()
    except Exception:
        pass

    model_name = settings.embeddings.model
    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)

    texts = df[text_column].tolist()
    logger.info("Encoding %d posts...", len(texts))

    embeddings = model.encode(
        texts,
        batch_size=settings.embeddings.batch_size,
        normalize_embeddings=settings.embeddings.normalize_embeddings,
        show_progress_bar=True,
    )

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        logger.info("Saved embeddings to %s — shape: %s", path, embeddings.shape)

    return embeddings


def load_embeddings(path: str | Path = "data/features/embeddings.npy") -> np.ndarray:
    return np.load(path)
