# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Extract conceptual frames per post via Claude API (Lakoff/Johnson tradition).

Incremental execution
---------------------
Same change-detection strategy as classifier.py: a SHA-256 content hash
(``_text_hash``) is stored alongside each annotation.  Posts with a matching
hash in the existing parquet are skipped; only new or changed posts are sent
through the LLM.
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
_OUTPUT = Path("data/exports/llm_framing_annotations.parquet")


def _text_hash(text: str) -> str:
    """Stable 16-char content fingerprint for a post's cleaned text."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def extract_frame(post_id: int, text: str) -> dict:
    cfg = _prompts["conceptual_frame"]
    result = client.complete(
        system=cfg["system"],
        user=cfg["user"].format(post_text=text),
        max_tokens=settings.llm.max_tokens,
    )
    result["post_id"] = post_id
    return result


def extract_all_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Extract conceptual frames for all posts. Returns annotation DataFrame.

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
            logger.warning("Could not load existing frames (%s) — reprocessing all", exc)
            existing = None

    # ── Determine delta ───────────────────────────────────────────────────
    to_process: list[tuple[int, str, str]] = []
    for row in df.itertuples():
        h = _text_hash(row.text_clean)
        if existing_hashes.get(row.post_id) == h:
            continue
        to_process.append((row.post_id, row.text_clean, h))

    if not to_process:
        logger.info(
            "Conceptual framing: all %d posts already annotated — skipping LLM calls",
            len(df),
        )
        return existing  # type: ignore[return-value]

    logger.info(
        "Conceptual framing: %d/%d posts to process (new or changed)",
        len(to_process),
        len(df),
    )

    # ── Call LLM for delta posts ──────────────────────────────────────────
    new_records: list[dict] = []
    for post_id, text, h in tqdm(to_process, desc="Extracting conceptual frames"):
        try:
            result = extract_frame(post_id, text)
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
        frames = pd.concat([retained, new_df], ignore_index=True)
    else:
        frames = new_df

    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frames.to_parquet(_OUTPUT, index=False)
    logger.info(
        "Saved framing annotations (%d posts total, %d updated) → %s",
        len(frames),
        len(new_records),
        _OUTPUT,
    )
    return frames
