# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Abstract base class for LLM clients with shared disk-based caching."""

import abc
import hashlib
import json
import logging
import re
from pathlib import Path

from src.utils.config import settings

logger = logging.getLogger(__name__)


class BaseLLMClient(abc.ABC):
    """Interface for LLM backends. Subclasses implement ``_call_api``; caching is shared."""

    #: Override in each subclass — used to namespace cache keys across backends.
    backend: str

    def __init__(self) -> None:
        self.cache_dir = Path(settings.llm.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Cache helpers ─────────────────────────────────────────────────────────

    def _cache_key(self, system: str, user: str) -> str:
        """SHA-256 of (backend, model, system, user) — unique per prompt × backend × model."""
        payload = json.dumps({
            "backend": self.backend,
            "model": settings.llm.model,
            "system": system,
            "user": user,
        })
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    # ── Abstract ──────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def _call_api(self, system: str, user: str, max_tokens: int | None = None) -> str:
        """Make a raw API call. Return the model's text response."""

    # ── Public interface ──────────────────────────────────────────────────────

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> dict:
        """Call the LLM and return a parsed JSON response. Uses disk cache."""
        key = self._cache_key(system, user)
        cache_path = self._cache_path(key)

        if settings.llm.use_cache and cache_path.exists():
            logger.debug("Cache hit: %s", key)
            return json.loads(cache_path.read_text(encoding="utf-8"))

        logger.debug("Cache miss: %s — calling %s API", key, self.backend)
        raw = self._call_api(system, user, max_tokens)
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{[\s\S]+\}", raw)
            if match:
                result = json.loads(match.group())
            else:
                logger.warning("Could not parse JSON from response: %s", raw[:200])
                result = {"raw_response": raw}

        if settings.llm.use_cache:
            cache_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return result

    def complete_text(self, system: str, user: str, max_tokens: int | None = None) -> str:
        """Call the LLM and return a raw text response (non-JSON). Uses disk cache.

        The cache stores text in a JSON envelope so the same cache directory can
        hold both JSON and text responses without filename collisions.
        """
        key = self._cache_key(system, user)
        cache_path = self._cache_path(key)

        if settings.llm.use_cache and cache_path.exists():
            logger.debug("Cache hit (text): %s", key)
            return json.loads(cache_path.read_text(encoding="utf-8"))["text"]

        logger.debug("Cache miss (text): %s — calling %s API", key, self.backend)
        text = self._call_api(system, user, max_tokens)

        if settings.llm.use_cache:
            cache_path.write_text(
                json.dumps({"text": text}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return text
