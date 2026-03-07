# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Extract structural and rhetorical surface features from cleaned post text."""

import re

import pandas as pd

from src.utils.config import settings

# --- Pattern libraries ---

_QUESTION_RE = re.compile(r"\?")
_EXCLAMATION_RE = re.compile(r"!")
_BULLET_RE = re.compile(r"^[\s]*[•\-\*]\s", re.MULTILINE)
_NUMBERED_LIST_RE = re.compile(r"^[\s]*\d+[\.\)]\s", re.MULTILINE)
_PARAGRAPH_RE = re.compile(r"\n\s*\n")

_CTA_PATTERNS = re.compile(
    r"\b(comment below|drop a comment|share (this|if)|follow me|follow (my|our)|"
    r"what do you think|let me know|tag someone|save this|repost|like if|"
    r"agree\?|thoughts\?|your turn)\b",
    re.IGNORECASE,
)

_OPENING_HOOK_PATTERNS = {
    "question": re.compile(r"^\s*[A-Z][^.!?]*\?"),
    "bold_claim": re.compile(r"^\s*(Stop|Never|Always|Most people|The truth|Hot take|Unpopular opinion)", re.IGNORECASE),
    "personal_story": re.compile(r"^\s*(I (was|am|used to|just|recently|remember|spent)|Last (year|week|month|time))", re.IGNORECASE),
    "statistic": re.compile(r"^\s*(\d[\d,\.%]+|\w+ (in|out of) \d)", re.IGNORECASE),
    "quote": re.compile(r'^\s*["\u201c\u2018]'),
}

_AI_TELL_PHRASES = re.compile(
    r"\b(game[ -]changer|paradigm shift|in today'?s (fast-paced|digital|ever-changing)|"
    r"leverage|synergy|disrupt(ion|ive)?|hustle|grind|journey|growth mindset|"
    r"actionable (insights?|tips?|steps?)|here'?s? (the thing|what I learned)|"
    r"at the end of the day|the bottom line|it'?s not about .{1,30} it'?s about|"
    r"excited to (announce|share)|thrilled to|proud to|honored to|"
    r"\d+ (things?|lessons?|mistakes?|tips?|ways?) (I|to|that|you))\b",
    re.IGNORECASE,
)

_FIRST_PERSON_RE = re.compile(r"\b(I|me|my|myself|mine|I'm|I've|I'll|I'd)\b", re.IGNORECASE)


def extract_structural_features(post_id: int, raw_text: str, clean_text: str) -> dict:
    words = clean_text.split()
    sentences = re.split(r"[.!?]+", clean_text)
    sentences = [s.strip() for s in sentences if s.strip()]

    char_count = len(raw_text)
    word_count = len(words)
    sentence_count = max(len(sentences), 1)
    avg_sentence_length = word_count / sentence_count
    paragraph_count = len(_PARAGRAPH_RE.split(raw_text)) if raw_text else 1
    question_count = len(_QUESTION_RE.findall(raw_text))
    exclamation_count = len(_EXCLAMATION_RE.findall(raw_text))
    has_bullet_list = bool(_BULLET_RE.search(raw_text))
    has_numbered_list = bool(_NUMBERED_LIST_RE.search(raw_text))
    has_cta = bool(_CTA_PATTERNS.search(raw_text))

    # Lexical diversity: type-token ratio (on clean text)
    unique_words = set(w.lower() for w in words)
    lexical_diversity = len(unique_words) / word_count if word_count > 0 else 0

    # First-person density
    first_person_hits = len(_FIRST_PERSON_RE.findall(clean_text))
    first_person_ratio = first_person_hits / word_count if word_count > 0 else 0

    # Opening hook type (match against first N chars, configured via preprocessing.opening_hook_chars)
    opening = raw_text[:settings.preprocessing.opening_hook_chars]
    hook_type = "none"
    for hook_name, pattern in _OPENING_HOOK_PATTERNS.items():
        if pattern.search(opening):
            hook_type = hook_name
            break

    # AI tell phrase count
    ai_tell_count = len(_AI_TELL_PHRASES.findall(raw_text))

    return {
        "post_id": post_id,
        "char_count": char_count,
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": round(avg_sentence_length, 2),
        "paragraph_count": paragraph_count,
        "question_count": question_count,
        "exclamation_count": exclamation_count,
        "has_bullet_list": has_bullet_list,
        "has_numbered_list": has_numbered_list,
        "has_cta": has_cta,
        "lexical_diversity": round(lexical_diversity, 4),
        "first_person_ratio": round(first_person_ratio, 4),
        "opening_hook_type": hook_type,
        "ai_tell_count": ai_tell_count,
    }


def extract_all_structural_features(df: pd.DataFrame) -> pd.DataFrame:
    records = [
        extract_structural_features(row.post_id, row.text, row.text_clean)
        for row in df.itertuples()
    ]
    return pd.DataFrame(records)
