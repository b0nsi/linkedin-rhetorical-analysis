# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Parquet / NumPy / JSON / sparse-matrix read-write helpers."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse

logger = logging.getLogger(__name__)


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info("Saved %d rows → %s", len(df), path)


def load_parquet(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path)
    logger.info("Loaded %d rows ← %s", len(df), path)
    return df


def save_npy(arr: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    logger.info("Saved array %s → %s", arr.shape, path)


def load_npy(path: str | Path) -> np.ndarray:
    arr = np.load(path)
    logger.info("Loaded array %s ← %s", arr.shape, path)
    return arr


def save_npz(matrix: scipy.sparse.csr_matrix, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy.sparse.save_npz(str(path), matrix)
    logger.info("Saved sparse matrix %s → %s", matrix.shape, path)


def load_npz(path: str | Path) -> scipy.sparse.csr_matrix:
    return scipy.sparse.load_npz(str(path))


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved JSON → %s", path)


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_cluster_names(
    path: str | Path = "data/exports/cluster_profiles.json",
) -> dict[int, str]:
    """Load LLM-generated cluster names from cluster_profiles.json.

    Returns a dict mapping {cluster_id: cluster_name}.
    Falls back to BERTopic-derived names (top 3 keywords per cluster) when
    the LLM profiles file does not exist or LLM was not run.
    """
    path = Path(path)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            summaries = data.get("cluster_summaries", [])
            return {
                int(s["cluster_id"]): s.get("cluster_name", f"Cluster {s['cluster_id']}")
                for s in summaries
                if "cluster_id" in s
            }
        except Exception as exc:
            logger.warning("Could not load cluster names from %s: %s", path, exc)

    # Fallback: derive names from BERTopic keywords
    return _bertopic_cluster_names()


def _bertopic_cluster_names(
    mapping_path: str | Path = "data/exports/cluster_topic_mapping.json",
    summary_path: str | Path = "data/exports/topic_summary.json",
) -> dict[int, str]:
    """Build cluster display names from BERTopic top keywords.

    Reads cluster_topic_mapping.json (cluster → dominant BERTopic topic) and
    topic_summary.json (topic → top words), returning {cluster_id: "kw1, kw2, kw3"}.
    Returns empty dict if either file is missing.
    """
    mapping_path = Path(mapping_path)
    summary_path = Path(summary_path)
    if not mapping_path.exists() or not summary_path.exists():
        return {}
    try:
        mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        # Build topic_id → top words lookup (skip topic -1 / outlier topic)
        topic_words: dict[int, list[str]] = {}
        for entry in summary:
            tid = int(entry.get("Topic", -999))
            if tid < 0:
                continue
            topic_words[tid] = [w for w in entry.get("Representation", []) if w != "emoji"][:3]

        names: dict[int, str] = {}
        for cluster_str, topic_counts in mapping.items():
            cid = int(cluster_str)
            # Pick the highest-count BERTopic topic for this cluster
            dominant = max(topic_counts, key=lambda t: topic_counts[t], default=None)
            if dominant is None:
                continue
            dominant = int(dominant)
            words = topic_words.get(dominant, [])
            names[cid] = ", ".join(words) if words else f"Cluster {cid}"

        # Disambiguate: when multiple clusters share the same keyword label
        # (because they map to the same dominant BERTopic topic), append the
        # cluster ID so every label is unique and downstream charts don't break.
        from collections import Counter
        label_counts = Counter(names.values())
        seen: dict[str, int] = {}
        for cid, label in list(names.items()):
            if label_counts[label] > 1:
                seen[label] = seen.get(label, 0) + 1
                names[cid] = f"{label} (C{cid})"
        return names
    except Exception as exc:
        logger.warning("Could not derive cluster names from BERTopic data: %s", exc)
        return {}
