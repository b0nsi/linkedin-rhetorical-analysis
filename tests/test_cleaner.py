# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Tests for src/preprocessing/cleaner.py — clean_post text normalisation."""

from src.preprocessing.cleaner import clean_post


class TestURLRemoval:
    def test_https_removed(self):
        r = clean_post(1, "Check out https://example.com for more.")
        assert "https" not in r.text_clean
        assert r.urls_found is True

    def test_www_removed(self):
        r = clean_post(1, "See www.example.com today.")
        assert "www" not in r.text_clean
        assert r.urls_found is True

    def test_no_url(self):
        r = clean_post(1, "Plain text with no links.")
        assert r.urls_found is False


class TestHashtagExtraction:
    def test_hashtags_extracted(self):
        r = clean_post(1, "Love this #AI post about #machinelearning!")
        assert "AI" in r.hashtags
        assert "machinelearning" in r.hashtags

    def test_hashtag_removed_from_text(self):
        # settings.preprocessing.remove_hashtags_from_text is True by default
        r = clean_post(1, "Great #innovation story.")
        assert "#innovation" not in r.text_clean

    def test_no_hashtags(self):
        r = clean_post(1, "No tags here.")
        assert r.hashtags == []


class TestMentionRemoval:
    def test_mention_removed(self):
        r = clean_post(1, "Thanks @johndoe for the tip!")
        assert "@johndoe" not in r.text_clean
        assert r.mentions_found is True

    def test_no_mention(self):
        r = clean_post(1, "Nobody mentioned here.")
        assert r.mentions_found is False


class TestEmojiHandling:
    def test_emoji_replaced_with_placeholder(self):
        # settings.preprocessing.remove_emojis is False → converted to [EMOJI]
        r = clean_post(1, "Great post! 🚀")
        assert "[EMOJI]" in r.text_clean
        assert "🚀" in r.emojis

    def test_no_emoji(self):
        r = clean_post(1, "Plain text.")
        assert r.emojis == []


class TestWhitespace:
    def test_multiple_spaces_collapsed(self):
        r = clean_post(1, "Too   many    spaces here.")
        assert "  " not in r.text_clean

    def test_leading_trailing_stripped(self):
        r = clean_post(1, "   hello world   ")
        assert r.text_clean == r.text_clean.strip()


class TestPostId:
    def test_post_id_preserved(self):
        r = clean_post(99, "Hello world")
        assert r.post_id == 99
