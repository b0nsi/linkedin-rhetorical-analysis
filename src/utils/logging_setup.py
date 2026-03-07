# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Structured logging setup using Rich. Call configure_logging() once at program start."""

import logging

from rich.logging import RichHandler


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a Rich handler."""
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, markup=True)],
        force=True,
    )
    # Silence noisy third-party loggers.
    # transformers/huggingface_hub are set to ERROR (not WARNING) because their
    # WARNING-level messages include the model load report table and the
    # unauthenticated-request notice, which are harmless but visually noisy.
    for name in [
        "transformers",
        "sentence_transformers",
        "huggingface_hub",
        "urllib3",
        "httpx",
        "filelock",
        "numba",
    ]:
        logging.getLogger(name).setLevel(logging.ERROR)

    # transformers has its own parallel verbosity system independent of stdlib
    # logging — set it to error so the model load-report table is suppressed.
    try:
        import transformers
        transformers.logging.set_verbosity_error()
    except Exception:
        pass

    # huggingface_hub also has its own verbosity control.
    try:
        import huggingface_hub.utils._logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass
