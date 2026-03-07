# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Tests for src/reporting/article_finalizer.py — placeholder replacement logic."""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.reporting.article_finalizer import finalize_article


_TEMPLATE = """\
# Test Article

Clusters: seven semantic clusters emerged.
Top schema: [TOP SCHEMA] dominates at [SCHEMA PERCENT]%.
AI score: mean [MEAN SCORE] (median [MEDIAN SCORE]). [AI PERCENT]% scored high.
"""


@pytest.fixture()
def tmp_article(tmp_path: Path) -> Path:
    p = tmp_path / "article.md"
    p.write_text(_TEMPLATE, encoding="utf-8")
    return p


@pytest.fixture()
def annotations_parquet(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "post_id": list(range(10)),
        "schema": (
            ["hook_story_lesson"] * 6
            + ["problem_solution"] * 2
            + ["contrarian_take"] * 2
        ),
        "ai_tell_score": [0.8, 0.9, 0.3, 0.75, 0.6, 0.85, 0.2, 0.95, 0.4, 0.7],
    })
    p = tmp_path / "llm_rhetorical_annotations.parquet"
    df.to_parquet(p, index=False)
    return p


class TestFinalize:
    def test_replaces_schema_tokens(self, tmp_article, annotations_parquet):
        finalize_article(annotations_parquet, tmp_article)
        text = tmp_article.read_text(encoding="utf-8")
        assert "[TOP SCHEMA]" not in text
        assert "[SCHEMA PERCENT]" not in text
        assert "hook-story-lesson" in text

    def test_schema_percent_correct(self, tmp_article, annotations_parquet):
        finalize_article(annotations_parquet, tmp_article)
        text = tmp_article.read_text(encoding="utf-8")
        # 6/10 = 60%
        assert "60%" in text

    def test_replaces_ai_score_tokens(self, tmp_article, annotations_parquet):
        finalize_article(annotations_parquet, tmp_article)
        text = tmp_article.read_text(encoding="utf-8")
        assert "[MEAN SCORE]" not in text
        assert "[MEDIAN SCORE]" not in text
        assert "[AI PERCENT]" not in text

    def test_returns_true_when_changes_made(self, tmp_article, annotations_parquet):
        result = finalize_article(annotations_parquet, tmp_article)
        assert result is True

    def test_returns_false_when_no_annotations(self, tmp_article, tmp_path):
        missing = tmp_path / "nonexistent.parquet"
        result = finalize_article(missing, tmp_article)
        assert result is False
        # Article should be unchanged
        assert tmp_article.read_text(encoding="utf-8") == _TEMPLATE

    def test_returns_false_when_already_populated(self, tmp_article, annotations_parquet):
        # Run twice; second call should find no placeholders
        finalize_article(annotations_parquet, tmp_article)
        result = finalize_article(annotations_parquet, tmp_article)
        assert result is False

    def test_ai_percent_threshold(self, tmp_article, tmp_path):
        # scores above 0.7: 0.8, 0.9, 0.85, 0.95 → 4/10 = 40%
        # scores not above 0.7: 0.3, 0.7, 0.6, 0.2, 0.4, 0.5
        df = pd.DataFrame({
            "post_id": list(range(10)),
            "schema": ["hook_story_lesson"] * 10,
            "ai_tell_score": [0.8, 0.9, 0.3, 0.7, 0.6, 0.85, 0.2, 0.95, 0.4, 0.5],
        })
        p = tmp_path / "ann2.parquet"
        df.to_parquet(p, index=False)
        finalize_article(p, tmp_article)
        text = tmp_article.read_text(encoding="utf-8")
        assert "40%" in text
