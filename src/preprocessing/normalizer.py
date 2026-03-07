# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""NLTK-based tokenization, lemmatization, and stop-word removal."""

import logging

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def normalize_text(text: str) -> str:
    """Tokenize, lemmatize, remove stop-words. Returns space-joined alphabetic tokens."""
    tokens = word_tokenize(text.lower())
    tokens = [
        _lemmatizer.lemmatize(tok)
        for tok in tokens
        if tok.isalpha() and tok not in _stop_words
    ]
    return " ".join(tokens)


def normalize_corpus(df: pd.DataFrame, text_column: str = "text_clean") -> pd.DataFrame:
    """Add a 'text_normalized' column with lemmatized, stop-word-free tokens."""
    df = df.copy()
    df["text_normalized"] = df[text_column].map(normalize_text)
    logger.info("Normalized %d posts", len(df))
    return df
