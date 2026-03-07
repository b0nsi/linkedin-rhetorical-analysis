# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""BERTopic topic modeling on the full corpus, informed by pre-computed embeddings."""

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from src.utils.config import settings

logger = logging.getLogger(__name__)

# Words that slip through sklearn's default English stop list but carry no
# topic-specific signal in LinkedIn post language.
_EXTRA_STOPS: frozenset[str] = frozenset({
    # Contractions (apostrophe stripped by tokenizer)
    "dont", "doesnt", "didnt", "cant", "wont", "wouldnt", "shouldnt",
    "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt",
    "ive", "im", "ive", "id", "weve", "theyve", "youve",
    "youre", "theyre", "were", "hes", "shes", "its", "thats", "whats",
    # High-frequency filler words not in sklearn's list
    "just", "like", "really", "actually", "also", "even", "still",
    "lot", "bit", "way", "thing", "things", "kind", "know", "think",
    "make", "need", "want", "say", "said", "tell", "told", "use", "used",
    "get", "got", "go", "going", "come", "take", "see", "look", "feel",
    "real", "different", "good", "great", "right", "true", "sure",
    "time", "times", "year", "years", "day", "days",
    # LinkedIn-export hashtag artifact
    "hashtag",
})

_STOP_WORDS: frozenset[str] = ENGLISH_STOP_WORDS | _EXTRA_STOPS
_TOKEN_RE = re.compile(r"(?u)\b[a-zA-Z][a-zA-Z]+\b")

# Module-level lemmatizer (lightweight, safe to share across calls)
try:
    from nltk.stem import WordNetLemmatizer as _WNL
    _lemmatizer = _WNL()
except Exception:
    _lemmatizer = None


def _lemmatizing_analyzer(text: str) -> list[str]:
    """Tokenize, lemmatize (NLTK WordNet, noun-mode), strip stop words.

    Returns unigrams + meaningful bigrams. When `analyzer` is a callable,
    sklearn ignores `ngram_range`, so bigrams are generated here.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    lemmas = [
        (_lemmatizer.lemmatize(t) if _lemmatizer else t)
        for t in tokens
        if t not in _STOP_WORDS and len(t) > 2
    ]
    terms: list[str] = list(lemmas)
    # Bigrams from consecutive meaningful tokens
    terms.extend(f"{a} {b}" for a, b in zip(lemmas, lemmas[1:]))
    return terms


def fit_topic_model(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    text_column: str = "text_clean",
) -> tuple[BERTopic, list[int], list[float]]:
    """Fit BERTopic using pre-computed sentence embeddings. Returns (model, topics, probs)."""
    cfg = settings.bertopic
    vectorizer = CountVectorizer(
        analyzer=_lemmatizing_analyzer,
        min_df=cfg.min_df,
    )
    topic_model = BERTopic(
        nr_topics=cfg.nr_topics,
        min_topic_size=cfg.min_topic_size,
        top_n_words=cfg.top_n_words,
        vectorizer_model=vectorizer,
        calculate_probabilities=True,
        verbose=False,
    )
    texts = df[text_column].tolist()
    topics, probs = topic_model.fit_transform(texts, embeddings)

    n_topics = len(set(topics)) - (1 if -1 in topics else 0)
    logger.info("BERTopic: %d topics found (%d outlier posts)", n_topics, sum(t == -1 for t in topics))
    return topic_model, topics, list(probs)


def topic_info_per_cluster(
    topic_model: BERTopic,
    df: pd.DataFrame,
    topics: list[int],
    cluster_col: str = "cluster_hdbscan",
) -> dict:
    """Return the top-3 BERTopic topics per HDBSCAN cluster as {cluster_id: {topic: count}}."""
    df = df.copy()
    df["_btopic"] = topics
    result = {}
    for cid in sorted(df[df[cluster_col] >= 0][cluster_col].unique()):
        counts = df[df[cluster_col] == cid]["_btopic"].value_counts()
        result[int(cid)] = {int(k): int(v) for k, v in counts.head(3).items()}
    return result


def save_topic_summary(
    topic_model: BERTopic,
    output_path: str = "data/exports/topic_summary.json",
) -> None:
    """Persist topic info (top words, size) to JSON."""
    info = topic_model.get_topic_info().to_dict(orient="records")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved topic summary → %s", out)
