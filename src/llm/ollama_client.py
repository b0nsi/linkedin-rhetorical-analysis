# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Ollama (local) backend for the LLM client.

Requires the ``ollama`` package:
    pip install ollama
or add the ``ollama`` optional dependency group:
    pip install "postanalysis[ollama]"

Ollama must be running locally (default: http://localhost:11434).
Configure model and base URL via config/settings.yaml:
    llm:
      backend: ollama
      model: llama3.2          # any model pulled via `ollama pull <model>`
      ollama_base_url: http://localhost:11434
"""

from src.llm.base_client import BaseLLMClient
from src.utils.config import settings


class OllamaClient(BaseLLMClient):
    """Local LLM via Ollama."""

    backend = "ollama"

    def __init__(self) -> None:
        super().__init__()
        try:
            from ollama import Client as _OllamaClient
        except ImportError as exc:
            raise ImportError(
                "The 'ollama' package is required for the Ollama backend. "
                "Install it with: pip install ollama"
            ) from exc
        self._ollama = _OllamaClient(host=settings.llm.ollama_base_url)

    def _call_api(self, system: str, user: str, max_tokens: int | None = None) -> str:
        options: dict = {"temperature": settings.llm.temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        # max_tokens=None → no num_predict set; Ollama uses the model's own limit.

        response = self._ollama.chat(
            model=settings.llm.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options=options,
        )
        return response.message.content
