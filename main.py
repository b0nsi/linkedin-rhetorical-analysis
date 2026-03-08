#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""
End-to-end LinkedIn rhetorical homogeneity analysis pipeline.

Usage
-----
    python main.py                       # full pipeline (no article)
    python main.py --skip-llm            # skip Claude API calls (saves cost)
    python main.py --skip-viz            # skip visualization stage
    python main.py --force-recompute     # delete ALL artifacts and recompute from scratch
    python main.py --generate-report     # regenerate analysis report only (no pipeline stages)
    python main.py --generate-article    # generate the LinkedIn article from existing outputs
    python main.py --generate-report --generate-article  # report + article together

Intermediate results are cached in data/processed/, data/features/, data/exports/, and
data/.llm_cache/ so individual stages can be re-run without repeating expensive steps.
--force-recompute deletes every generated artifact (including figures and the LLM disk
cache) so the entire pipeline runs on a genuinely clean slate.

Article generation (--generate-article) requires:
  - reports/summaries/analysis_report.md        (run --generate-report first)
  - data/exports/cluster_profiles.json          (requires LLM stage — no --skip-llm)
  - data/exports/llm_rhetorical_annotations.parquet  (required for placeholder replacement)
  - reports/linkedin_article_template.md        (disclaimer source, never deleted)

Source data (data/raw/) and the article template
(reports/linkedin_article_template.md) are never deleted by --force-recompute.
"""

import argparse
import logging
from pathlib import Path

import numpy as np

from src.utils.logging_setup import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LinkedIn rhetorical homogeneity pipeline")
    p.add_argument("--skip-llm", action="store_true", help="Skip LLM analysis stage")
    p.add_argument("--skip-viz", action="store_true", help="Skip visualization stage")
    p.add_argument(
        "--generate-report",
        action="store_true",
        help="Regenerate analysis report from existing pipeline outputs (no pipeline stages)",
    )
    p.add_argument(
        "--generate-article",
        action="store_true",
        help=(
            "Generate the LinkedIn article from analysis_report.md and cluster profiles. "
            "Requires --generate-report to have been run first (or use both flags together). "
            "Uses the disk cache — repeated calls are free if inputs are unchanged."
        ),
    )
    p.add_argument(
        "--force-recompute",
        action="store_true",
        help=(
            "Delete ALL generated artifacts (data/processed, data/features, data/exports, "
            "data/.llm_cache, reports/figures, reports/summaries) and recompute from scratch. "
            "Source data (data/raw/) and reports/linkedin_article_template.md are preserved."
        ),
    )
    return p.parse_args()


# ─── Artifact cleanup ────────────────────────────────────────────────────────

#: Directories and glob patterns for every generated artifact.
#: data/raw/ and reports/linkedin_article.md are intentionally excluded.
_ARTIFACT_DIRS: list[tuple[str, list[str]]] = [
    ("data/processed",   ["*.parquet"]),
    ("data/features",    ["*.npy", "*.npz", "*.joblib"]),
    ("data/exports",     ["*.parquet", "*.csv", "*.json"]),
    ("data/.llm_cache",  ["*.json"]),
    ("reports/figures",  ["*.png"]),
    ("reports/html",     ["*.html"]),
    ("reports/summaries", ["*.md"]),
]


def _clean_artifacts() -> None:
    """Delete every generated artifact so the pipeline starts from a clean slate.

    Preserved (never deleted):
      - data/raw/                    — source data
      - reports/linkedin_article_template.md  — verbatim sections source
      - config/                      — settings and prompts
      - notebooks/                   — exploration notebooks
    """
    total = 0
    for dir_str, patterns in _ARTIFACT_DIRS:
        d = Path(dir_str)
        if not d.exists():
            continue
        dir_total = 0
        for pattern in patterns:
            for f in d.glob(pattern):
                f.unlink()
                dir_total += 1
        if dir_total:
            logger.info("Cleaned %s — removed %d file(s)", dir_str, dir_total)
        total += dir_total
    logger.info(
        "[bold yellow]Force-recompute:[/bold yellow] removed %d artifact file(s). "
        "Pipeline will run from scratch.",
        total,
    )


# ─── Pipeline ────────────────────────────────────────────────────────────────

def run_pipeline(
    *,
    skip_llm: bool = False,
    skip_viz: bool = False,
    force_recompute: bool = False,
    generate_report: bool = True,
    generate_article: bool = False,
) -> None:
    """Run all pipeline stages in order, short-circuiting via cached files where possible."""
    from src.utils import io

    # ── Pre-flight: clean artifacts if requested ──────────────────────────────
    if force_recompute:
        _clean_artifacts()

    # ── Stage 1: Ingestion ───────────────────────────────────────────────────
    logger.info("[bold]Stage 1 — Ingestion[/bold]")
    raw_path = Path("data/processed/posts_raw.parquet")
    if not force_recompute and raw_path.exists():
        logger.info("Cache hit — loading raw posts from %s", raw_path)
        df = io.load_parquet(raw_path)
    else:
        from src.ingestion.loader import load_raw
        df = load_raw()
        io.save_parquet(df, raw_path)

    # ── Stage 2: Preprocessing ───────────────────────────────────────────────
    logger.info("[bold]Stage 2 — Preprocessing[/bold]")
    clean_path = Path("data/processed/posts_clean.parquet")
    struct_path = Path("data/processed/structural_features.parquet")
    if not force_recompute and clean_path.exists() and struct_path.exists():
        logger.info("Cache hit — loading preprocessed data")
        df = io.load_parquet(clean_path)
        structural = io.load_parquet(struct_path)
    else:
        from src.preprocessing.cleaner import clean_corpus
        from src.preprocessing.structural import extract_all_structural_features
        df = clean_corpus(df)
        io.save_parquet(df, clean_path)
        structural = extract_all_structural_features(df)
        io.save_parquet(structural, struct_path)

    df = df.merge(structural, on="post_id", how="left", suffixes=("", "_dup"))

    # ── Stage 3: Embeddings ──────────────────────────────────────────────────
    logger.info("[bold]Stage 3 — Embeddings[/bold]")
    emb_path = Path("data/features/embeddings.npy")
    if not force_recompute and emb_path.exists():
        logger.info("Cache hit — loading embeddings from %s", emb_path)
        embeddings = io.load_npy(emb_path)
    else:
        from src.features.embeddings import generate_embeddings
        embeddings = generate_embeddings(df, output_path=emb_path)

    # ── Stage 4: TF-IDF ─────────────────────────────────────────────────────
    logger.info("[bold]Stage 4 — TF-IDF[/bold]")
    tfidf_path = Path("data/features/tfidf_matrix.npz")
    if not force_recompute and tfidf_path.exists():
        logger.info("Cache hit — loading TF-IDF matrix from %s", tfidf_path)
        from src.features.tfidf import load_tfidf
        tfidf_matrix, vectorizer = load_tfidf()
    else:
        from src.features.tfidf import build_tfidf
        tfidf_matrix, vectorizer = build_tfidf(df)

    # ── Stage 5: Dimensionality Reduction ────────────────────────────────────
    logger.info("[bold]Stage 5 — UMAP Reduction[/bold]")
    umap5_path = Path("data/features/umap_5d.npy")
    umap2_path = Path("data/features/umap_2d.npy")

    if not force_recompute and umap5_path.exists():
        logger.info("Cache hit — loading UMAP 5D")
        umap_5d = io.load_npy(umap5_path)
    else:
        from src.clustering.reduction import reduce_for_clustering
        umap_5d = reduce_for_clustering(embeddings)

    if not force_recompute and umap2_path.exists():
        logger.info("Cache hit — loading UMAP 2D")
        umap_2d = io.load_npy(umap2_path)
    else:
        from src.clustering.reduction import reduce_for_visualization
        umap_2d = reduce_for_visualization(embeddings)

    # ── Stage 6: HDBSCAN Clustering ──────────────────────────────────────────
    logger.info("[bold]Stage 6 — HDBSCAN Clustering[/bold]")
    from src.clustering.evaluation import evaluate_clustering
    from src.clustering.hdbscan_cluster import run_hdbscan

    df, hdbscan_model = run_hdbscan(df, umap_5d)
    hdbscan_metrics = evaluate_clustering(umap_5d, df["cluster_hdbscan"].values, prefix="hdbscan")
    logger.info("HDBSCAN metrics: %s", hdbscan_metrics)

    # ── Stage 7: K-Means Clustering ──────────────────────────────────────────
    logger.info("[bold]Stage 7 — K-Means Clustering[/bold]")
    from src.clustering.evaluation import evaluate_kmeans_sweep, select_optimal_k
    from src.clustering.kmeans_cluster import run_kmeans, run_kmeans_sweep

    kmeans_results = run_kmeans_sweep(tfidf_matrix)
    eval_df = evaluate_kmeans_sweep(tfidf_matrix, kmeans_results)
    optimal_k = select_optimal_k(eval_df)
    logger.info(
        "Optimal k=%d (silhouette=%.3f)", optimal_k, eval_df.loc[optimal_k, "silhouette"]
    )
    kmeans_labels, _ = run_kmeans(tfidf_matrix, optimal_k)
    df["cluster_kmeans"] = kmeans_labels
    io.save_parquet(eval_df.reset_index(), "data/exports/kmeans_evaluation.parquet")

    # Save clustered data and stakeholder CSV
    clustered_path = Path("data/processed/posts_clustered.parquet")
    io.save_parquet(df, clustered_path)
    export_cols = [
        c for c in
        ["post_id", "date", "text_clean", "cluster_hdbscan", "hdbscan_probability", "cluster_kmeans"]
        if c in df.columns
    ]
    df[export_cols].to_csv("data/exports/clusters.csv", index=False)
    logger.info("Stakeholder CSV exported → data/exports/clusters.csv")

    # ── Stage 8: Topic Modeling ──────────────────────────────────────────────
    logger.info("[bold]Stage 8 — BERTopic[/bold]")
    from src.features.topic_model import fit_topic_model, save_topic_summary, topic_info_per_cluster

    topic_model, topics, probs = fit_topic_model(df, embeddings)
    df["bertopic_topic"] = topics
    cluster_topics = topic_info_per_cluster(topic_model, df, topics)
    save_topic_summary(topic_model)
    io.save_json(cluster_topics, "data/exports/cluster_topic_mapping.json")

    # ── Stage 9: LLM Analysis ────────────────────────────────────────────────
    # All three functions are incremental: they skip posts/clusters whose
    # content fingerprint matches what is already stored on disk.  A re-run
    # with no corpus changes completes in seconds with zero API calls.
    annotations = None
    if not skip_llm:
        logger.info("[bold]Stage 9 — LLM Analysis (incremental)[/bold]")
        from src.llm.classifier import classify_corpus
        from src.llm.cluster_analyst import synthesize_all_clusters
        from src.llm.framing import extract_all_frames

        annotations = classify_corpus(df)
        extract_all_frames(df)
        synthesize_all_clusters(df)
    else:
        logger.info("Skipping LLM stage (--skip-llm)")
        # Load existing annotations so the visualization stage can still render
        # the schema bar chart even when LLM calls are disabled.
        ann_path = Path("data/exports/llm_rhetorical_annotations.parquet")
        if ann_path.exists():
            import pandas as _pd
            annotations = _pd.read_parquet(ann_path)
            logger.info("Loaded cached rhetorical annotations from %s", ann_path)

    # ── Load cluster names (available after LLM stage) ───────────────────────
    from src.utils.io import load_cluster_names
    cluster_names = load_cluster_names()
    if cluster_names:
        logger.info("Loaded %d cluster names from LLM profiles", len(cluster_names))

    # ── Stage 10: Visualization ──────────────────────────────────────────────
    if not skip_viz:
        logger.info("[bold]Stage 10 — Visualization[/bold]")
        from src.visualization.heatmap import cluster_feature_heatmap, schema_bar_chart
        from src.visualization.network import semantic_similarity_network
        from src.visualization.radar import cluster_radar
        from src.visualization.scatter import (
            ai_tell_score_histogram,
            lexical_diversity_histogram,
            similarity_cdf,
            umap_scatter_interactive,
            umap_scatter_static,
        )
        from src.visualization.wordcloud_gen import cluster_wordclouds

        umap_scatter_interactive(df, umap_2d, cluster_names=cluster_names)
        umap_scatter_static(df, umap_2d, cluster_names=cluster_names)
        similarity_cdf(embeddings)
        lexical_diversity_histogram(df)
        cluster_feature_heatmap(df, cluster_names=cluster_names)
        cluster_wordclouds(df, cluster_names=cluster_names)
        cluster_radar(df, cluster_names=cluster_names)
        semantic_similarity_network(df, embeddings)

        if annotations is not None and "schema" in annotations.columns:
            schema_bar_chart(annotations, df, cluster_names=cluster_names)

        if annotations is not None and "ai_tell_score" in annotations.columns:
            ai_tell_score_histogram(annotations, df)
    else:
        logger.info("Skipping visualization stage (--skip-viz)")

    # ── Stage 11: Report ─────────────────────────────────────────────────────
    if generate_report:
        logger.info("[bold]Stage 11 — Report[/bold]")
        from src.reporting.report_generator import generate_report as _gen
        report_path = _gen()
        logger.info("Report → %s", report_path)

    # ── Stage 12: Article (explicit opt-in only) ──────────────────────────────
    if generate_article:
        logger.info("[bold]Stage 12 — Article generation[/bold]")
        from src.reporting.article_finalizer import finalize_article, generate_article as _gen_art
        article_path = _gen_art()
        if article_path:
            finalize_article()
            logger.info("Article → %s", article_path)

    logger.info(
        "[bold green]Pipeline complete.[/bold green] "
        "Outputs → data/exports/  reports/figures/  reports/summaries/"
    )


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = _parse_args()

    if (args.generate_report or args.generate_article) and not args.force_recompute:
        # Shortcut: regenerate report/article from existing pipeline outputs, no pipeline stages.
        # When --force-recompute is also set, the full pipeline runs instead (see below)
        # so artifacts are cleaned and recomputed before the report is written.
        if args.generate_report:
            from src.reporting.report_generator import generate_report as _gen
            _gen()
        if args.generate_article:
            from src.reporting.article_finalizer import finalize_article, generate_article as _gen_art
            article_path = _gen_art()
            if article_path:
                finalize_article()
                logger.info("Article → %s", article_path)
    else:
        run_pipeline(
            skip_llm=args.skip_llm,
            skip_viz=args.skip_viz,
            force_recompute=args.force_recompute,
            generate_article=args.generate_article,
        )
