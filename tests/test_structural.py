# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Tests for src/preprocessing/structural.py — pure structural feature extraction."""

import pytest
from src.preprocessing.structural import extract_structural_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _feat(raw: str, clean: str | None = None) -> dict:
    return extract_structural_features(1, raw, clean if clean is not None else raw)


# ---------------------------------------------------------------------------
# Word count & length
# ---------------------------------------------------------------------------

class TestWordCount:
    def test_basic(self):
        f = _feat("Hello world this is a test")
        assert f["word_count"] == 6

    def test_empty_string(self):
        f = _feat("")
        assert f["word_count"] == 0

    def test_multiline(self):
        f = _feat("Line one\nLine two\nLine three")
        assert f["word_count"] == 6


class TestLexicalDiversity:
    def test_all_unique(self):
        f = _feat("alpha beta gamma delta", "alpha beta gamma delta")
        # 4 unique / 4 total = 1.0
        assert f["lexical_diversity"] == pytest.approx(1.0)

    def test_repetition_reduces_diversity(self):
        f = _feat("the the the cat", "the the the cat")
        # 2 unique / 4 total = 0.5
        assert f["lexical_diversity"] == pytest.approx(0.5)

    def test_empty_returns_zero(self):
        f = _feat("", "")
        assert f["lexical_diversity"] == 0.0


# ---------------------------------------------------------------------------
# Structural markers
# ---------------------------------------------------------------------------

class TestBulletList:
    def test_detects_bullet(self):
        f = _feat("Intro\n• First point\n• Second point")
        assert f["has_bullet_list"] is True

    def test_detects_hyphen_bullet(self):
        f = _feat("Intro\n- First\n- Second")
        assert f["has_bullet_list"] is True

    def test_no_bullet(self):
        f = _feat("Just a plain paragraph with no list.")
        assert f["has_bullet_list"] is False


class TestNumberedList:
    def test_detects_numbered(self):
        f = _feat("Steps:\n1. Step one\n2. Step two")
        assert f["has_numbered_list"] is True

    def test_detects_parenthesis_style(self):
        f = _feat("1) First\n2) Second")
        assert f["has_numbered_list"] is True

    def test_no_numbered_list(self):
        f = _feat("Just text without numbering.")
        assert f["has_numbered_list"] is False


class TestCallToAction:
    def test_detects_comment_below(self):
        f = _feat("Great post. Comment below if you agree!")
        assert f["has_cta"] is True

    def test_detects_let_me_know(self):
        f = _feat("What do you think? Let me know.")
        assert f["has_cta"] is True

    def test_no_cta(self):
        f = _feat("A reflective post about the nature of work.")
        assert f["has_cta"] is False


# ---------------------------------------------------------------------------
# Opening hook classification
# ---------------------------------------------------------------------------

class TestOpeningHookType:
    def test_question_hook(self):
        f = _feat("What does it take to succeed in a startup environment?")
        assert f["opening_hook_type"] == "question"

    def test_bold_claim_hook(self):
        f = _feat("Stop optimising for the wrong metric.")
        assert f["opening_hook_type"] == "bold_claim"

    def test_personal_story_hook(self):
        f = _feat("I was sitting in a meeting when I realised something.")
        assert f["opening_hook_type"] == "personal_story"

    def test_statistic_hook(self):
        f = _feat("72% of developers skip code review. Here's why that matters.")
        assert f["opening_hook_type"] == "statistic"

    def test_quote_hook(self):
        f = _feat('"The best time to plant a tree was 20 years ago." — proverb')
        assert f["opening_hook_type"] == "quote"

    def test_no_hook(self):
        f = _feat("There are many ways to approach this problem.")
        assert f["opening_hook_type"] == "none"


# ---------------------------------------------------------------------------
# AI-tell phrase detection
# ---------------------------------------------------------------------------

class TestAITellCount:
    def test_detects_actionable_insights(self):
        f = _feat("Here are 5 actionable insights for your team.")
        assert f["ai_tell_count"] >= 1

    def test_detects_game_changer(self):
        f = _feat("This tool is a game-changer for remote teams.")
        assert f["ai_tell_count"] >= 1

    def test_detects_excited_to_announce(self):
        f = _feat("Excited to announce that we just closed our Series A!")
        assert f["ai_tell_count"] >= 1

    def test_clean_text_has_zero(self):
        f = _feat("Yesterday I read a book about medieval history.")
        assert f["ai_tell_count"] == 0


# ---------------------------------------------------------------------------
# First-person ratio
# ---------------------------------------------------------------------------

class TestFirstPersonRatio:
    def test_high_first_person(self):
        f = _feat("I think I know what I am doing and I am proud of it.", "I think I know what I am doing and I am proud of it.")
        assert f["first_person_ratio"] > 0.2

    def test_no_first_person(self):
        f = _feat("The team shipped the feature yesterday.", "The team shipped the feature yesterday.")
        assert f["first_person_ratio"] == 0.0


# ---------------------------------------------------------------------------
# Questions & exclamations
# ---------------------------------------------------------------------------

class TestCounts:
    def test_question_count(self):
        f = _feat("Why? How? When?")
        assert f["question_count"] == 3

    def test_exclamation_count(self):
        f = _feat("Great! Wonderful! Amazing!")
        assert f["exclamation_count"] == 3

    def test_post_id_preserved(self):
        result = extract_structural_features(42, "Hello world", "Hello world")
        assert result["post_id"] == 42
