# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""UMAP scatter plots (interactive + static), cosine similarity CDF, lexical diversity histogram."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils.config import settings

logger = logging.getLogger(__name__)
_OUT = Path(settings.visualization.output_dir)          # PNG outputs → reports/figures/
_OUT_HTML = Path(settings.visualization.output_dir_html) # HTML outputs → reports/html/


def umap_scatter_interactive(
    df: pd.DataFrame,
    umap_2d: np.ndarray,
    color_col: str = "cluster_hdbscan",
    title: str = "UMAP Semantic Space",
    cluster_names: dict[int, str] | None = None,
) -> go.Figure:
    """Interactive Plotly scatter coloured by cluster. Saves HTML.

    Parameters
    ----------
    cluster_names:
        Optional mapping of {cluster_id: display_name}. When provided,
        the legend entries and hover labels use names instead of raw IDs.
    """
    names = cluster_names or {}
    viz = df.copy()
    viz["umap_x"] = umap_2d[:, 0]
    viz["umap_y"] = umap_2d[:, 1]
    # Map to display label (name if available, else "Cluster N")
    viz["cluster_label"] = viz[color_col].apply(
        lambda i: names.get(int(i), f"Cluster {i}") if i >= 0 else "Noise"
    )
    hover_cols = ["post_id"]
    if "text_clean" in viz.columns:
        viz["excerpt"] = viz["text_clean"].str[:120] + "…"
        hover_cols.append("excerpt")

    fig = px.scatter(
        viz,
        x="umap_x",
        y="umap_y",
        color="cluster_label",
        hover_data=hover_cols,
        title=title,
        template="plotly_white",
        color_discrete_sequence=px.colors.qualitative.T10,
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML / "umap_scatter.html"))
    logger.info("Saved interactive UMAP scatter → %s", _OUT_HTML / "umap_scatter.html")
    return fig


def umap_scatter_static(
    df: pd.DataFrame,
    umap_2d: np.ndarray,
    color_col: str = "cluster_hdbscan",
    cluster_names: dict[int, str] | None = None,
) -> plt.Figure:
    """Static matplotlib scatter. Saves PNG at 150 dpi."""
    names = cluster_names or {}
    labels = df[color_col].values
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(
        umap_2d[:, 0],
        umap_2d[:, 1],
        c=labels,
        cmap=settings.visualization.color_palette,
        alpha=0.75,
        s=60,
        edgecolors="white",
        linewidths=0.3,
    )
    cbar = plt.colorbar(sc, ax=ax)
    # Replace numeric tick labels with cluster names if available
    if names:
        unique_ids = sorted(set(labels))
        cbar.set_ticks(unique_ids)
        cbar.set_ticklabels([names.get(int(i), f"Cluster {i}") for i in unique_ids])
    else:
        cbar.set_label("Cluster")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("UMAP Semantic Space — HDBSCAN Clusters")
    fig.tight_layout()
    _OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(_OUT / "umap_scatter.png", dpi=settings.visualization.png_dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved static UMAP scatter → %s", _OUT / "umap_scatter.png")
    return fig


def similarity_cdf(embeddings: np.ndarray, sample_n: int | None = None) -> go.Figure:
    """Cumulative distribution of pairwise cosine similarities (sampled for speed)."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.clip(norms, 1e-9, None)
    n = min(len(normed), sample_n if sample_n is not None else settings.visualization.cdf_sample_n)
    idx = np.random.default_rng(42).choice(len(normed), n, replace=False)
    sim = normed[idx] @ normed[idx].T
    upper = sim[np.triu_indices(n, k=1)]
    sorted_sims = np.sort(upper)
    cdf = np.arange(1, len(sorted_sims) + 1) / len(sorted_sims)
    median_sim = float(np.median(upper))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sorted_sims.tolist(), y=cdf.tolist(), mode="lines", name="CDF"))
    fig.add_vline(
        x=median_sim,
        line_dash="dash",
        annotation_text=f"Median={median_sim:.2f}",
    )
    fig.update_layout(
        title="Pairwise Cosine Similarity CDF",
        xaxis_title="Cosine Similarity",
        yaxis_title="Cumulative Fraction",
        template="plotly_white",
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML / "similarity_cdf.html"))
    _OUT.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(_OUT / "similarity_cdf.png"), scale=2, width=900, height=500)
    logger.info("Saved similarity CDF → %s + .png", _OUT_HTML / "similarity_cdf.html")
    return fig


def lexical_diversity_histogram(df: pd.DataFrame) -> go.Figure:
    """Histogram of type-token ratio (lexical diversity) across posts."""
    fig = px.histogram(
        df,
        x="lexical_diversity",
        nbins=settings.visualization.histogram_bins,
        title="Lexical Diversity Distribution (Type-Token Ratio)",
        template="plotly_white",
        color_discrete_sequence=["steelblue"],
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML / "lexical_diversity_hist.html"))
    logger.info("Saved lexical diversity histogram")
    return fig


def ai_tell_score_histogram(
    annotations_df: pd.DataFrame,
    df: pd.DataFrame | None = None,
    cluster_col: str = "cluster_hdbscan",
) -> go.Figure:
    """Histogram of LLM-assigned AI-tell scores with threshold line.

    Optionally overlays separate traces for clustered vs noise posts when
    ``df`` is provided (requires ``cluster_hdbscan`` column).
    """
    threshold = settings.llm.ai_tell_threshold
    scores_all = annotations_df["ai_tell_score"].dropna().astype(float)

    fig = go.Figure()

    if df is not None and cluster_col in df.columns:
        merged = annotations_df[["post_id", "ai_tell_score"]].merge(
            df[["post_id", cluster_col]], on="post_id", how="left"
        )
        clustered = merged[merged[cluster_col] >= 0]["ai_tell_score"].dropna().astype(float)
        noise = merged[merged[cluster_col] < 0]["ai_tell_score"].dropna().astype(float)

        fig.add_trace(go.Histogram(
            x=clustered.tolist(),
            name="Clustered posts",
            nbinsx=settings.visualization.histogram_bins,
            opacity=0.75,
            marker_color="steelblue",
        ))
        fig.add_trace(go.Histogram(
            x=noise.tolist(),
            name="Noise posts",
            nbinsx=settings.visualization.histogram_bins,
            opacity=0.75,
            marker_color="coral",
        ))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=scores_all.tolist(),
            name="All posts",
            nbinsx=settings.visualization.histogram_bins,
            marker_color="steelblue",
        ))

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="crimson",
        annotation_text=f"Threshold = {threshold}",
        annotation_position="top right",
    )
    fig.update_layout(
        title="AI-Tell Score Distribution",
        xaxis_title="AI-Tell Score (0 = human-like, 1 = AI-like)",
        yaxis_title="Posts",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML / "ai_tell_score_hist.html"))
    logger.info("Saved AI-tell score histogram → %s", _OUT_HTML / "ai_tell_score_hist.html")
    return fig
