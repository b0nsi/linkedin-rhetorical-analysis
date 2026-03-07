# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Radar (spider) chart comparing cluster profiles across structural dimensions."""

import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from src.utils.config import settings

logger = logging.getLogger(__name__)
_OUT_HTML = Path(settings.visualization.output_dir_html)

_RADAR_FEATURES = [
    "word_count",
    "question_count",
    "exclamation_count",
    "lexical_diversity",
    "first_person_ratio",
    "ai_tell_count",
    "has_cta",
]

_RADAR_LABELS = {
    "word_count": "Length",
    "question_count": "Questions",
    "exclamation_count": "Exclamations",
    "lexical_diversity": "Lexical diversity",
    "first_person_ratio": "First-person",
    "ai_tell_count": "AI-tell phrases",
    "has_cta": "Call-to-action",
}


def cluster_radar(
    df: pd.DataFrame,
    cluster_col: str = "cluster_hdbscan",
    cluster_names: dict[int, str] | None = None,
) -> go.Figure:
    """Radar chart of normalised structural profiles per cluster. Saves HTML.

    Parameters
    ----------
    cluster_names:
        Optional mapping of {cluster_id: display_name}.
        When provided, legend traces show names instead of numeric IDs.
    """
    df_valid = df[df[cluster_col] >= 0].copy()
    available = [f for f in _RADAR_FEATURES if f in df_valid.columns]
    names = cluster_names or {}

    for col in ("has_cta", "has_bullet_list", "has_numbered_list"):
        if col in df_valid.columns:
            df_valid[col] = df_valid[col].astype(float)

    agg = df_valid.groupby(cluster_col)[available].mean()
    normalized = (agg - agg.min()) / (agg.max() - agg.min() + 1e-9)

    theta = [_RADAR_LABELS.get(c, c) for c in available]

    fig = go.Figure()
    for cid in normalized.index:
        label = names.get(int(cid), f"Cluster {cid}")
        vals = normalized.loc[cid].tolist()
        fig.add_trace(
            go.Scatterpolar(
                r=vals + [vals[0]],
                theta=theta + [theta[0]],
                fill="toself",
                name=label,
            )
        )

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Cluster Structural Profiles — Radar Chart",
        template="plotly_white",
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML / "cluster_radar.html"))
    logger.info("Saved cluster radar chart")
    return fig
