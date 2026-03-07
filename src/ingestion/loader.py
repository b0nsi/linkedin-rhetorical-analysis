# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Load and validate the raw LinkedIn posts Excel file."""

import logging
from pathlib import Path

import pandas as pd

from src.utils.config import settings

logger = logging.getLogger(__name__)


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load the Excel file and return a validated DataFrame."""
    path = Path(path or settings.data.raw_file)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")

    df = pd.read_excel(path, engine="openpyxl")
    logger.info("Loaded %d rows from %s", len(df), path)

    # Validate required columns
    for col in [settings.data.text_column, settings.data.date_column]:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found. Got: {list(df.columns)}")

    df = df.rename(columns={
        settings.data.text_column: "text",
        settings.data.date_column: "date",
    })

    # Coerce types
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["text"] = df["text"].astype(str).str.strip()

    # Drop empty rows
    n_before = len(df)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    logger.info("Dropped %d empty rows", n_before - len(df))

    # Deduplicate
    n_before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info("Dropped %d duplicate posts", n_before - len(df))

    # Assign stable post IDs
    df.insert(0, "post_id", range(len(df)))

    logger.info("Final corpus: %d posts", len(df))
    return df
