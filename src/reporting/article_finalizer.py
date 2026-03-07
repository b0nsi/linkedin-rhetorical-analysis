# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""LinkedIn article generation and finalisation.

Two-step workflow
-----------------
1. ``generate_article()``
   Calls the LLM with the full analysis report. The LLM writes all prose freely and
   uses placeholder tokens ([TOP SCHEMA], [SCHEMA PERCENT], [MEAN SCORE], [MEDIAN SCORE],
   [AI PERCENT]) for the five key statistics — guaranteeing the prose is coherent without
   requiring the LLM to do arithmetic.

2. ``finalize_article(annotations_path, article_path)``
   Reads the LLM-generated draft, computes the five statistics from the rhetorical
   annotations parquet, replaces placeholder tokens with exact values, and saves.
   Returns True if replacements were made, False if the parquet is missing or the
   article contains no placeholders (already finalised).
"""

import logging
from pathlib import Path

import yaml

from src.utils.config import settings

logger = logging.getLogger(__name__)

_REPORT_PATH = Path("reports/summaries/analysis_report.md")
_ARTICLE_OUTPUT = Path("reports/summaries/linkedin_article_final.md")
_ARTICLE_PROMPT_PATH = Path("config/article_prompt.yaml")
_ANNOTATIONS_PATH = Path("data/exports/llm_rhetorical_annotations.parquet")

# Tokens the LLM embeds; replaced programmatically by finalize_article().
_TOKENS = frozenset({
    "[TOP SCHEMA]",
    "[SCHEMA PERCENT]",
    "[MEAN SCORE]",
    "[MEDIAN SCORE]",
    "[AI PERCENT]",
})


def generate_article(
    report_path: str | Path = _REPORT_PATH,
    output_path: str | Path = _ARTICLE_OUTPUT,
) -> Path | None:
    """Call the LLM to generate the article draft with placeholder tokens.

    Returns the output path on success, None if prerequisites are missing.
    Uses the disk cache — repeated calls are free when inputs are unchanged.
    """
    from src.llm.client import client

    report_path = Path(report_path)
    output_path = Path(output_path)

    if not report_path.exists():
        logger.info(
            "Analysis report not found at %s — run `python main.py --generate-report` first.",
            report_path,
        )
        return None

    if not Path("data/exports/cluster_profiles.json").exists():
        logger.info(
            "Cluster profiles not yet available — run `python main.py` (without --skip-llm) first."
        )
        return None

    prompts = yaml.safe_load(_ARTICLE_PROMPT_PATH.read_text(encoding="utf-8"))
    cfg = prompts["article_generation"]

    analysis_report = report_path.read_text(encoding="utf-8")

    user_prompt = cfg["user"].format(analysis_report=analysis_report)

    logger.info("Generating article draft (LLM — cached)...")
    article_text = client.complete_text(
        system=cfg["system"],
        user=user_prompt,
        # No max_tokens — article generation uses the model's full output capacity.
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(article_text, encoding="utf-8")
    logger.info("Article draft written → %s", output_path)
    return output_path


def finalize_article(
    annotations_path: str | Path = _ANNOTATIONS_PATH,
    article_path: str | Path = _ARTICLE_OUTPUT,
) -> bool:
    """Replace placeholder tokens in the article draft with computed statistics.

    Reads ``annotations_path`` (llm_rhetorical_annotations.parquet) to compute:
      - dominant schema name and its share of the corpus
      - mean and median AI-tell score
      - percentage of posts scoring above 0.7 on AI-tell

    Returns True if at least one token was replaced and the file was updated.
    Returns False if the parquet is missing or the article has no placeholders.
    AI-tell threshold read from settings.llm.ai_tell_threshold (default 0.7).
    """
    import pandas as pd

    annotations_path = Path(annotations_path)
    article_path = Path(article_path)

    if not annotations_path.exists():
        logger.info("Annotations not found at %s — skipping placeholder replacement.", annotations_path)
        return False

    text = article_path.read_text(encoding="utf-8")
    if not any(tok in text for tok in _TOKENS):
        logger.info("No placeholder tokens found in %s — already finalised.", article_path)
        return False

    df = pd.read_parquet(annotations_path)

    top_schema = df["schema"].value_counts().index[0]
    top_schema_display = top_schema.replace("_", "-")
    schema_pct = int(round(100 * (df["schema"] == top_schema).mean()))

    scores = pd.to_numeric(df["ai_tell_score"], errors="coerce").dropna()
    mean_score = round(float(scores.mean()), 2)
    median_score = round(float(scores.median()), 2)
    ai_pct = int(round(100 * (scores > settings.llm.ai_tell_threshold).mean()))

    text = text.replace("[TOP SCHEMA]", top_schema_display)
    text = text.replace("[SCHEMA PERCENT]", str(schema_pct))
    text = text.replace("[MEAN SCORE]", str(mean_score))
    text = text.replace("[MEDIAN SCORE]", str(median_score))
    text = text.replace("[AI PERCENT]", str(ai_pct))

    article_path.write_text(text, encoding="utf-8")
    logger.info(
        "Replaced placeholder tokens → %s  (schema=%s %d%%, mean=%.2f, median=%.2f, AI%%=%d)",
        article_path, top_schema_display, schema_pct, mean_score, median_score, ai_pct,
    )
    return True
