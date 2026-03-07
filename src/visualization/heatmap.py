# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Cluster × structural feature heatmap and rhetorical schema bar chart."""

import logging
from pathlib import Path

import pandas as pd
import plotly.express as px

from src.utils.config import settings

logger = logging.getLogger(__name__)
_OUT_HTML = Path(settings.visualization.output_dir_html)

# Emoji count and hashtag count are formatting artefacts, not rhetorical signal.
_HEATMAP_FEATURES = [
    "word_count",
    "sentence_count",
    "avg_sentence_length",
    "paragraph_count",
    "question_count",
    "exclamation_count",
    "lexical_diversity",
    "first_person_ratio",
    "has_bullet_list",
    "has_numbered_list",
    "has_cta",
    "ai_tell_count",
]

_FEATURE_LABELS = {
    "word_count": "Word count",
    "sentence_count": "Sentences",
    "avg_sentence_length": "Avg sentence length",
    "paragraph_count": "Paragraphs",
    "question_count": "Questions (?)",
    "exclamation_count": "Exclamations (!)",
    "lexical_diversity": "Lexical diversity (TTR)",
    "first_person_ratio": "First-person ratio",
    "has_bullet_list": "Bullet list",
    "has_numbered_list": "Numbered list",
    "has_cta": "Call-to-action",
    "ai_tell_count": "AI-tell phrases",
}


def cluster_feature_heatmap(
    df: pd.DataFrame,
    cluster_col: str = "cluster_hdbscan",
    cluster_names: dict[int, str] | None = None,
) -> px.imshow:
    """Normalized cluster × structural feature heatmap. Saves interactive HTML.

    Parameters
    ----------
    cluster_names:
        Optional mapping of {cluster_id: display_name}.
        When provided, x-axis labels show names instead of numeric IDs.
    """
    df_valid = df[df[cluster_col] >= 0].copy()
    available = [f for f in _HEATMAP_FEATURES if f in df_valid.columns]
    names = cluster_names or {}

    for col in ("has_bullet_list", "has_numbered_list", "has_cta"):
        if col in df_valid.columns:
            df_valid[col] = df_valid[col].astype(float)

    agg = df_valid.groupby(cluster_col)[available].mean()
    normalized = (agg - agg.min()) / (agg.max() - agg.min() + 1e-9)

    # Rename index to display names and columns to readable labels
    normalized.index = [names.get(int(i), f"Cluster {i}") for i in normalized.index]
    normalized.columns = [_FEATURE_LABELS.get(c, c) for c in normalized.columns]

    fig = px.imshow(
        normalized.T,
        title="Cluster Structural Profiles — Heatmap (min-max normalised)",
        labels={"x": "Cluster", "y": "Feature", "color": "Relative value"},
        color_continuous_scale="RdBu_r",
        aspect="auto",
        text_auto=".2f",
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML /"cluster_heatmap.html"))
    logger.info("Saved cluster feature heatmap")
    return fig


def schema_bar_chart(
    annotations_df: pd.DataFrame,
    df: pd.DataFrame,
    cluster_col: str = "cluster_hdbscan",
    cluster_names: dict[int, str] | None = None,
) -> px.bar | None:
    """Stacked bar chart of rhetorical schema distribution per cluster."""
    if "schema" not in annotations_df.columns:
        logger.warning("No 'schema' column in annotations — skipping schema bar chart")
        return None

    names = cluster_names or {}
    # Merge with optional confidence / other_label columns when present
    extra_cols = [c for c in ("other_label", "other_label_confidence") if c in annotations_df.columns]
    merge_cols = ["post_id", "schema"] + extra_cols
    merged = df[[cluster_col, "post_id"]].merge(
        annotations_df[merge_cols], on="post_id", how="left"
    )
    merged = merged[merged[cluster_col] >= 0].copy()
    merged["cluster_label"] = merged[cluster_col].apply(
        lambda i: names.get(int(i), f"Cluster {i}")
    )

    # For "other" entries with a high-confidence sub-label, show "other: <label>"
    # so the chart decomposes the vague "other" bucket visually.
    _conf_threshold = settings.llm.classification_confidence_threshold
    if "other_label" in merged.columns:
        is_other = merged["schema"] == "other"
        if "other_label_confidence" in merged.columns:
            conf = pd.to_numeric(merged["other_label_confidence"], errors="coerce")
            high_conf_other = is_other & (conf >= _conf_threshold)
        else:
            high_conf_other = is_other
        valid_label = (
            merged["other_label"].notna()
            & merged["other_label"].astype(str).str.strip().str.lower().isin(
                {"none", "nan", ""}
            ).eq(False)
        )
        merged["effective_schema"] = merged["schema"].copy()
        merged.loc[high_conf_other & valid_label, "effective_schema"] = (
            "other: " + merged.loc[high_conf_other & valid_label, "other_label"].astype(str)
        )
    else:
        merged["effective_schema"] = merged["schema"]

    counts = merged.groupby(["cluster_label", "effective_schema"]).size().reset_index(name="count")

    fig = px.bar(
        counts,
        x="cluster_label",
        y="count",
        color="effective_schema",
        title="Rhetorical Schema Distribution per Cluster",
        labels={"cluster_label": "Cluster", "count": "Posts"},
        template="plotly_white",
        barmode="stack",
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML /"schema_distribution.html"))
    logger.info("Saved schema distribution chart")
    return fig
