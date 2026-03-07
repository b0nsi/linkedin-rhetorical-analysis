# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Synthesize cluster-level rhetorical insights and cross-cluster comparison via Claude.

Incremental execution
---------------------
Each cluster is fingerprinted by a SHA-256 hash of its sorted (post_id,
text_clean) pairs.  On re-runs, clusters whose fingerprint matches the one
stored in ``cluster_profiles.json`` are skipped entirely — the cached summary
is reused without touching the LLM disk cache.

The cross-cluster comparison is only re-submitted to the LLM when at least
one cluster summary changed.  If all clusters are cache hits, the existing
cross-cluster analysis is preserved unchanged.

The ``_fingerprint`` key stored inside each cluster summary is an internal
metadata field; it is stripped from the payload sent to the LLM.
"""

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from src.llm.client import client
from src.utils.config import settings

logger = logging.getLogger(__name__)

_prompts = yaml.safe_load(Path("config/prompts.yaml").read_text(encoding="utf-8"))
_OUTPUT = Path("data/exports/cluster_profiles.json")


def _cluster_fingerprint(cluster_df: pd.DataFrame) -> str:
    """Stable hash of cluster composition: sorted (post_id, text_clean) pairs.

    Changing cluster membership or post text produces a different fingerprint,
    triggering re-synthesis.  Order-independent within the cluster.
    """
    pairs = sorted(zip(cluster_df["post_id"].tolist(), cluster_df["text_clean"].tolist()))
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()[:16]


def _load_existing_profiles() -> tuple[dict[int, dict], dict[int, str], dict | None]:
    """Return (summaries_by_id, fingerprints_by_id, cross_cluster_analysis)."""
    if not _OUTPUT.exists():
        return {}, {}, None
    try:
        data = json.loads(_OUTPUT.read_text(encoding="utf-8"))
        summaries: dict[int, dict] = {}
        fingerprints: dict[int, str] = {}
        for s in data.get("cluster_summaries", []):
            cid = s.get("cluster_id")
            if cid is not None:
                summaries[int(cid)] = s
                fp = s.get("_fingerprint")
                if fp:
                    fingerprints[int(cid)] = fp
        return summaries, fingerprints, data.get("cross_cluster_analysis")
    except Exception as exc:
        logger.warning("Could not load existing cluster profiles (%s) — reprocessing all", exc)
        return {}, {}, None


def synthesize_cluster(cluster_id: int, cluster_df: pd.DataFrame) -> dict:
    n_total = len(cluster_df)
    max_posts = settings.llm.max_posts_per_cluster

    sample_df = cluster_df
    if n_total > max_posts:
        # Select the most representative posts: those with highest HDBSCAN membership
        # probability sit closest to the cluster core and best represent its rhetorical pattern.
        # Fall back to random sampling if the probability column is absent (e.g. K-Means clusters).
        if "hdbscan_probability" in cluster_df.columns:
            sample_df = cluster_df.nlargest(max_posts, "hdbscan_probability")
        else:
            sample_df = cluster_df.sample(max_posts, random_state=42)
        logger.info(
            "Cluster %d: sampling %d/%d posts for synthesis (centroid-closest)",
            cluster_id, max_posts, n_total,
        )

    posts_text = "\n---\n".join(sample_df["text_clean"].tolist())
    cfg = _prompts["cluster_synthesis"]
    result = client.complete(
        system=cfg["system"],
        user=cfg["user"].format(n_posts=n_total, posts_text=posts_text),
        max_tokens=settings.llm.max_tokens,
    )
    result["cluster_id"] = int(cluster_id)
    result["n_posts"] = int(n_total)
    result["n_sampled"] = int(len(sample_df))
    return result


def synthesize_all_clusters(df: pd.DataFrame, cluster_col: str = "cluster_hdbscan") -> list[dict]:
    """Synthesize all clusters, reusing cached summaries where composition is unchanged.

    Returns the full list of cluster summary dicts (including reused cached ones).
    """
    existing_summaries, existing_fingerprints, existing_cross = _load_existing_profiles()

    cluster_ids = sorted(df[df[cluster_col] >= 0][cluster_col].unique())
    summaries: list[dict] = []
    any_changed = False

    for cid in cluster_ids:
        cluster_df = df[df[cluster_col] == cid]
        fp = _cluster_fingerprint(cluster_df)

        if existing_fingerprints.get(cid) == fp and cid in existing_summaries:
            # Composition unchanged — reuse without any LLM or disk-cache interaction
            logger.info("Cluster %d: fingerprint match — reusing cached synthesis", cid)
            summaries.append(existing_summaries[cid])
            continue

        logger.info(
            "Cluster %d (%d posts): new or changed — synthesising...", cid, len(cluster_df)
        )
        summary = synthesize_cluster(cid, cluster_df)
        summary["_fingerprint"] = fp
        summaries.append(summary)
        any_changed = True

    # ── Cross-cluster comparison ──────────────────────────────────────────
    if not any_changed and existing_cross is not None:
        logger.info(
            "No cluster changes detected — reusing cached cross-cluster analysis"
        )
        cross = existing_cross
    else:
        logger.info("Running cross-cluster comparison (%d clusters)...", len(summaries))
        # Strip internal metadata before sending to LLM
        summaries_for_llm = [
            {k: v for k, v in s.items() if not k.startswith("_")}
            for s in summaries
        ]
        cfg = _prompts["cross_cluster_comparison"]
        cross = client.complete(
            system=cfg["system"],
            user=cfg["user"].format(
                n_clusters=len(summaries),
                cluster_summaries=json.dumps(summaries_for_llm, indent=2),
            ),
            max_tokens=settings.llm.max_tokens,
        )

    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT.write_text(
        json.dumps(
            {"cluster_summaries": summaries, "cross_cluster_analysis": cross},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    changed_count = sum(1 for s in summaries if s.get("_fingerprint") and
                        existing_fingerprints.get(s.get("cluster_id")) != s.get("_fingerprint"))
    logger.info(
        "Saved cluster profiles (%d clusters, %d updated) → %s",
        len(summaries),
        changed_count,
        _OUTPUT,
    )
    return summaries
