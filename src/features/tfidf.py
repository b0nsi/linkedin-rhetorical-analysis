# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""TF-IDF vectorization for lexical (K-Means) clustering."""

import logging
from pathlib import Path

import joblib
import pandas as pd
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.config import settings

logger = logging.getLogger(__name__)

_MATRIX_PATH = Path("data/features/tfidf_matrix.npz")
_VECTORIZER_PATH = Path("data/features/tfidf_vectorizer.joblib")


def build_tfidf(
    df: pd.DataFrame,
    text_column: str = "text_clean",
) -> tuple[scipy.sparse.csr_matrix, TfidfVectorizer]:
    """Fit TF-IDF on the corpus. Saves matrix and vectorizer to disk."""
    cfg = settings.tfidf
    vectorizer = TfidfVectorizer(
        max_features=cfg.max_features,
        min_df=cfg.min_df,
        max_df=cfg.max_df,
        ngram_range=tuple(cfg.ngram_range),
        stop_words="english",
        sublinear_tf=cfg.sublinear_tf,
    )
    texts = df[text_column].tolist()
    matrix = vectorizer.fit_transform(texts)
    logger.info(
        "TF-IDF: %s matrix, vocab=%d", matrix.shape, len(vectorizer.vocabulary_)
    )

    out = Path("data/features")
    out.mkdir(parents=True, exist_ok=True)
    scipy.sparse.save_npz(str(_MATRIX_PATH), matrix)
    joblib.dump(vectorizer, _VECTORIZER_PATH)
    logger.info("Saved TF-IDF matrix and vectorizer → %s", out)

    return matrix, vectorizer


def load_tfidf() -> tuple[scipy.sparse.csr_matrix, TfidfVectorizer]:
    """Load a previously saved TF-IDF matrix and vectorizer from disk."""
    matrix = scipy.sparse.load_npz(str(_MATRIX_PATH))
    vectorizer = joblib.load(_VECTORIZER_PATH)
    logger.info("Loaded TF-IDF matrix %s ← disk", matrix.shape)
    return matrix, vectorizer
