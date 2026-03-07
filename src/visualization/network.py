# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Semantic similarity network graph: posts as nodes, cosine similarity edges."""

import logging
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.utils.config import settings

logger = logging.getLogger(__name__)
_OUT_HTML = Path(settings.visualization.output_dir_html)


def semantic_similarity_network(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    threshold: float | None = None,
    cluster_col: str = "cluster_hdbscan",
) -> tuple[go.Figure, nx.Graph]:
    """Build a post similarity graph and render it interactively. Saves HTML.

    Nodes = posts, edges = cosine similarity ≥ threshold (capped at max_network_edges).
    """
    if threshold is None:
        threshold = settings.visualization.similarity_threshold

    # Cosine similarity (embeddings assumed L2-normalised)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.clip(norms, 1e-9, None)
    sim = normed @ normed.T

    G: nx.Graph = nx.Graph()
    for i in range(len(df)):
        row = df.iloc[i]
        G.add_node(i, post_id=int(row["post_id"]), cluster=int(row.get(cluster_col, -1)))

    candidates = [
        (i, j, float(sim[i, j]))
        for i in range(len(df))
        for j in range(i + 1, len(df))
        if sim[i, j] >= threshold
    ]
    candidates.sort(key=lambda x: -x[2])
    for i, j, w in candidates[: settings.visualization.max_network_edges]:
        G.add_edge(i, j, weight=w)

    logger.info(
        "Network: %d nodes, %d edges (threshold=%.2f)",
        G.number_of_nodes(),
        G.number_of_edges(),
        threshold,
    )

    pos = nx.spring_layout(G, seed=42, k=0.4)

    edge_x: list[float] = []
    edge_y: list[float] = []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    node_colors = [G.nodes[n]["cluster"] for n in G.nodes()]
    node_labels = [str(G.nodes[n]["post_id"]) for n in G.nodes()]
    node_hover = [
        f"Post {G.nodes[n]['post_id']} | Cluster {G.nodes[n]['cluster']}"
        for n in G.nodes()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=0.5, color="#ccc"),
            hoverinfo="none",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker=dict(
                size=8,
                color=node_colors,
                colorscale="Turbo",
                showscale=True,
                colorbar=dict(title="Cluster"),
            ),
            text=node_labels,
            hovertext=node_hover,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=f"Semantic Similarity Network (cosine ≥ {threshold})",
        showlegend=False,
        template="plotly_white",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    _OUT_HTML.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(_OUT_HTML / "similarity_network.html"))
    logger.info("Saved similarity network → %s", _OUT_HTML / "similarity_network.html")
    return fig, G
