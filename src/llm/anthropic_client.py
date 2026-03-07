# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Anthropic (Claude) backend for the LLM client."""

import os

import anthropic

from src.llm.base_client import BaseLLMClient
from src.utils.config import settings


class AnthropicClient(BaseLLMClient):
    """Claude via the Anthropic API."""

    backend = "anthropic"

    def __init__(self) -> None:
        super().__init__()
        self._anthropic = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def _call_api(self, system: str, user: str, max_tokens: int | None = None) -> str:
        message = self._anthropic.messages.create(
            model=settings.llm.model,
            max_tokens=max_tokens if max_tokens is not None else settings.llm.model_max_tokens,
            temperature=settings.llm.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return message.content[0].text
