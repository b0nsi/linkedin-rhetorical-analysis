# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Per-cluster word cloud generation."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from wordcloud import WordCloud, STOPWORDS

from src.utils.config import settings

logger = logging.getLogger(__name__)
_OUT = Path(settings.visualization.output_dir)

# Extend the default stopwords with pipeline artefacts and low-signal words.
# "EMOJI" / "emoj" come from the [EMOJI] placeholder in text_clean.
# "hashtag" appears when posts mention the word literally.
_STOPWORDS = set(STOPWORDS) | {
    "EMOJI", "emoji", "emoj",
    "hashtag", "Hashtag",
    "amp",          # HTML entity remnant
    "https", "http", "www",
    "one", "also", "would", "get", "make", "use", "even",
    "many", "every", "know", "think", "way", "much", "well",
    "still", "just", "like", "really", "need", "want",
}


def cluster_wordclouds(
    df: pd.DataFrame,
    cluster_col: str = "cluster_hdbscan",
    text_col: str = "text_clean",
    cluster_names: dict[int, str] | None = None,
) -> dict[int, plt.Figure]:
    """Generate one word cloud PNG per HDBSCAN cluster.

    Parameters
    ----------
    cluster_names:
        Optional mapping of {cluster_id: display_name} from LLM synthesis.
        When provided, names appear in the figure title instead of raw IDs.
    """
    _OUT.mkdir(parents=True, exist_ok=True)
    names = cluster_names or {}
    figs: dict[int, plt.Figure] = {}

    for cid in sorted(df[df[cluster_col] >= 0][cluster_col].unique()):
        label = names.get(int(cid), f"Cluster {cid}")
        text = " ".join(df[df[cluster_col] == cid][text_col].tolist())

        wc = WordCloud(
            width=900,
            height=450,
            background_color="white",
            max_words=settings.visualization.wordcloud_max_words,
            colormap=settings.visualization.color_palette,
            collocations=False,
            stopwords=_STOPWORDS,
        ).generate(text)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(f"{label} — Dominant Vocabulary", fontsize=14)
        fig.tight_layout()

        path = _OUT / f"wordcloud_cluster_{cid}.png"
        fig.savefig(path, dpi=settings.visualization.png_dpi, bbox_inches="tight")
        plt.close(fig)
        figs[cid] = fig
        logger.debug("Saved word cloud for cluster %d (%s) → %s", cid, label, path)

    logger.info("Saved %d word clouds → %s", len(figs), _OUT)
    return figs
