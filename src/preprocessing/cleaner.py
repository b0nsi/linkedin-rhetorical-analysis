# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Text cleaning: remove/extract hashtags, emojis, normalize whitespace."""

import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

from src.utils.config import settings

_HASHTAG_RE = re.compile(r"#(\w+)")
# LinkedIn sometimes exports hashtags as "hashtag#word" (literal word + hash).
# Strip the whole token so neither fragment pollutes the text.
_LI_HASHTAG_PREFIX_RE = re.compile(r"\bhashtag#\w*", re.IGNORECASE)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002700-\U000027BF"  # dingbats
    "\U0001F900-\U0001F9FF"  # supplemental
    "]+",
    flags=re.UNICODE,
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class CleanedPost:
    post_id: int
    text_clean: str                  # Text ready for NLP
    hashtags: list[str] = field(default_factory=list)
    emojis: list[str] = field(default_factory=list)
    urls_found: bool = False
    mentions_found: bool = False


def clean_post(post_id: int, raw_text: str) -> CleanedPost:
    text = raw_text

    # Extract hashtags before removal
    hashtags = _HASHTAG_RE.findall(text)

    # Extract emojis before removal
    emojis = _EMOJI_RE.findall(text)

    # Remove URLs
    urls_found = bool(_URL_RE.search(text))
    text = _URL_RE.sub(" ", text)

    # Remove mentions
    mentions_found = bool(_MENTION_RE.search(text))
    text = _MENTION_RE.sub(" ", text)

    # Handle hashtags: strip LinkedIn-specific "hashtag#word" prefix first,
    # then any remaining bare "#word" tokens.
    text = _LI_HASHTAG_PREFIX_RE.sub(" ", text)
    if settings.preprocessing.remove_hashtags_from_text:
        text = _HASHTAG_RE.sub(" ", text)

    # Always strip emojis from text_clean — they are already captured in the
    # emojis metadata field and carry no lexical signal for NLP models.
    text = _EMOJI_RE.sub(" ", text)

    # Unicode normalization
    if settings.preprocessing.normalize_unicode:
        text = unicodedata.normalize("NFKC", text)

    # Collapse whitespace
    text = _WHITESPACE_RE.sub(" ", text).strip()

    return CleanedPost(
        post_id=post_id,
        text_clean=text,
        hashtags=hashtags,
        emojis=emojis,
        urls_found=urls_found,
        mentions_found=mentions_found,
    )


def clean_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning to entire corpus, return enriched DataFrame."""
    results = [clean_post(row.post_id, row.text) for row in df.itertuples()]

    clean_df = df.copy()
    clean_df["text_clean"] = [r.text_clean for r in results]
    clean_df["hashtags"] = [r.hashtags for r in results]
    clean_df["emojis"] = [r.emojis for r in results]
    clean_df["has_url"] = [r.urls_found for r in results]
    clean_df["has_mention"] = [r.mentions_found for r in results]

    # Drop posts that are too short after cleaning
    word_counts = clean_df["text_clean"].str.split().str.len()
    n_before = len(clean_df)
    clean_df = clean_df[word_counts >= settings.data.min_word_count].reset_index(drop=True)
    print(f"Dropped {n_before - len(clean_df)} posts below min_word_count={settings.data.min_word_count}")

    return clean_df
