# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""LLM client factory.

Usage
-----
Import the module-level ``client`` singleton for normal pipeline use::

    from src.llm.client import client
    result = client.complete(system=..., user=...)

To select a backend explicitly at runtime::

    from src.llm.client import get_client
    ollama = get_client("ollama")

The active backend and model are configured in config/settings.yaml::

    llm:
      backend: anthropic          # "anthropic" | "ollama"
      model: claude-opus-4-6
      # For Ollama:
      # backend: ollama
      # model: llama3.2
      # ollama_base_url: http://localhost:11434
"""

from typing import Literal

from dotenv import load_dotenv

load_dotenv()  # populate ANTHROPIC_API_KEY from .env before any client is created

from src.llm.base_client import BaseLLMClient
from src.utils.config import settings


def get_client(backend: Literal["anthropic", "ollama"] | None = None) -> BaseLLMClient:
    """Return a cached LLM client for the requested backend.

    Args:
        backend: ``"anthropic"`` or ``"ollama"``.
                 Defaults to ``settings.llm.backend`` (set in config/settings.yaml).
    """
    resolved = backend or settings.llm.backend
    if resolved == "anthropic":
        from src.llm.anthropic_client import AnthropicClient
        return AnthropicClient()
    if resolved == "ollama":
        from src.llm.ollama_client import OllamaClient
        return OllamaClient()
    raise ValueError(
        f"Unknown LLM backend: {resolved!r}. Supported backends: 'anthropic', 'ollama'."
    )


# Module-level singleton — backwards-compatible with all existing callers.
client = get_client()
