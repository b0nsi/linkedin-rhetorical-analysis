# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Classify each post's rhetorical schema via Claude API.

Incremental execution
---------------------
On each run, the function computes a SHA-256 content hash for every post.
Posts already present in the output parquet with a matching hash are skipped
entirely — no LLM disk-cache reads, no API calls.  Only new posts and posts
whose ``text_clean`` changed since the last run are sent through the LLM.
The ``_text_hash`` column in the parquet is the change-detection key.
"""

import hashlib
import logging
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from src.llm.client import client
from src.utils.config import settings

logger = logging.getLogger(__name__)

_prompts = yaml.safe_load(Path("config/prompts.yaml").read_text(encoding="utf-8"))
_OUTPUT = Path("data/exports/llm_rhetorical_annotations.parquet")


def _text_hash(text: str) -> str:
    """Stable 16-char content fingerprint for a post's cleaned text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def classify_post(post_id: int, text: str) -> dict:
    cfg = _prompts["rhetorical_schema"]
    result = client.complete(
        system=cfg["system"],
        user=cfg["user"].format(post_text=text),
        max_tokens=settings.llm.max_tokens,
    )
    result["post_id"] = post_id
    return result


def classify_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Classify all posts and return annotation DataFrame.

    Incremental: loads existing parquet (if any), skips posts whose
    ``_text_hash`` matches the stored hash, processes only the delta,
    and writes the merged result back to disk.
    """
    # ── Load existing annotations ─────────────────────────────────────────
    existing: pd.DataFrame | None = None
    existing_hashes: dict[int, str] = {}

    if _OUTPUT.exists():
        try:
            existing = pd.read_parquet(_OUTPUT)
            if "_text_hash" in existing.columns:
                existing_hashes = dict(
                    zip(existing["post_id"].tolist(), existing["_text_hash"].tolist())
                )
        except Exception as exc:
            logger.warning("Could not load existing annotations (%s) — reprocessing all", exc)
            existing = None

    # ── Determine delta: posts missing or changed ─────────────────────────
    to_process: list[tuple[int, str, str]] = []  # (post_id, text, hash)
    for row in df.itertuples():
        h = _text_hash(row.text_clean)
        if existing_hashes.get(row.post_id) == h:
            continue  # already annotated, content unchanged
        to_process.append((row.post_id, row.text_clean, h))

    if not to_process:
        logger.info(
            "Rhetorical classifier: all %d posts already annotated — skipping LLM calls",
            len(df),
        )
        return existing  # type: ignore[return-value]

    logger.info(
        "Rhetorical classifier: %d/%d posts to process (new or changed)",
        len(to_process),
        len(df),
    )

    # ── Call LLM for delta posts ──────────────────────────────────────────
    new_records: list[dict] = []
    for post_id, text, h in tqdm(to_process, desc="Classifying rhetorical schemas"):
        try:
            result = classify_post(post_id, text)
            result["_text_hash"] = h
            new_records.append(result)
        except Exception as exc:
            logger.warning("Failed post_id=%d: %s", post_id, exc)
            new_records.append({"post_id": post_id, "_text_hash": h, "error": str(exc)})

    new_df = pd.DataFrame(new_records)

    # ── Merge: drop stale rows, append new results ────────────────────────
    if existing is not None and not existing.empty:
        updated_ids = {r[0] for r in to_process}
        retained = existing[~existing["post_id"].isin(updated_ids)]
        annotations = pd.concat([retained, new_df], ignore_index=True)
    else:
        annotations = new_df

    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    annotations.to_parquet(_OUTPUT, index=False)
    logger.info(
        "Saved rhetorical annotations (%d posts total, %d updated) → %s",
        len(annotations),
        len(new_records),
        _OUTPUT,
    )
    return annotations
