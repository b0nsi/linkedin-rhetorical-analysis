# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Generate the academic analysis report from pipeline outputs."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.sparse

from src.utils.config import settings

logger = logging.getLogger(__name__)

_REPORT_PATH = Path("reports/summaries/analysis_report.md")
_FIGURES_DIR = Path("reports/figures")   # PNG outputs
_HTML_DIR = Path("reports/html")         # Interactive HTML outputs


def _load_optional_json(path: str | Path) -> dict | list | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _load_optional_parquet(path: str | Path) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_parquet(p)


def _figure_ref(filename: str, label: str | None = None) -> str:
    """Return a markdown link/image reference with the correct relative path."""
    if filename.endswith(".html"):
        display = label or filename
        return f"[{display}](../../reports/html/{filename})"
    display = label or filename
    return f"![{display}](../../reports/figures/{filename})"


def _compute_similarity_metrics(
    emb_path: str = "data/features/embeddings.npy",
) -> dict | None:
    """Compute pairwise cosine similarity stats from the full embedding matrix."""
    p = Path(emb_path)
    if not p.exists():
        return None
    emb = np.load(p)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    normed = emb / np.clip(norms, 1e-9, None)
    sim = normed @ normed.T
    upper = sim[np.triu_indices(len(normed), k=1)]
    return {
        "n_total": len(normed),
        "n_pairs": len(upper),
        "median": float(np.median(upper)),
        "mean": float(np.mean(upper)),
        "p25": float(np.percentile(upper, 25)),
        "p75": float(np.percentile(upper, 75)),
        "p85": float(np.percentile(upper, 85)),
        "frac_above_45": float((upper > 0.45).mean()),
        "frac_above_75": float((upper > 0.75).mean()),
        "frac_above_90": float((upper > 0.90).mean()),
    }


def _compute_cluster_cohesion(
    emb_path: str = "data/features/embeddings.npy",
    df: pd.DataFrame | None = None,
    cluster_col: str = "cluster_hdbscan",
) -> dict[int, dict] | None:
    """Mean intra-cluster cosine similarity per cluster."""
    p = Path(emb_path)
    if not p.exists() or df is None or cluster_col not in df.columns:
        return None
    emb = np.load(p)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    normed = emb / np.clip(norms, 1e-9, None)
    labels = df[cluster_col].values
    result: dict[int, dict] = {}
    for cid in sorted(set(labels)):
        if cid < 0:
            continue
        idx = np.where(labels == cid)[0]
        if len(idx) < 2:
            continue
        sub = normed[idx]
        sim = sub @ sub.T
        upper = sim[np.triu_indices(len(idx), k=1)]
        result[int(cid)] = {
            "n": len(idx),
            "mean_cosine": float(upper.mean()),
        }
    return result or None


def _compute_separation(
    emb_path: str = "data/features/embeddings.npy",
    df: pd.DataFrame | None = None,
    cluster_col: str = "cluster_hdbscan",
) -> tuple[float, float] | None:
    """Return (within_cluster_mean, between_cluster_mean) cosine similarity."""
    p = Path(emb_path)
    if not p.exists() or df is None or cluster_col not in df.columns:
        return None
    emb = np.load(p)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    normed = emb / np.clip(norms, 1e-9, None)
    labels = df[cluster_col].values
    labelled_mask = labels >= 0
    emb_l = normed[labelled_mask]
    lab_l = labels[labelled_mask]
    within, between = [], []
    step = max(1, len(emb_l) // 50)   # sample for speed
    for i in range(0, len(emb_l), step):
        for j in range(i + 1, min(i + 20, len(emb_l))):
            s = float(emb_l[i] @ emb_l[j])
            (within if lab_l[i] == lab_l[j] else between).append(s)
    if not within or not between:
        return None
    return float(np.mean(within)), float(np.mean(between))


def _compute_cluster_quality(
    umap_path: str = "data/features/umap_5d.npy",
    df: pd.DataFrame | None = None,
    cluster_col: str = "cluster_hdbscan",
) -> dict | None:
    """Silhouette and Davies-Bouldin on the UMAP 5D space used for clustering."""
    from src.clustering.evaluation import evaluate_clustering
    p = Path(umap_path)
    if not p.exists() or df is None or cluster_col not in df.columns:
        return None
    emb = np.load(p)
    labels = df[cluster_col].values
    return evaluate_clustering(emb, labels, prefix="hdbscan")


def generate_report() -> Path:
    """Assemble a markdown report from all available pipeline outputs.

    Returns the path to the written report file.
    """
    lines: list[str] = []
    w = lines.append  # shorthand

    # ── Load available data ────────────────────────────────────────────────
    df = _load_optional_parquet("data/processed/posts_clustered.parquet")
    structural = _load_optional_parquet("data/processed/structural_features.parquet")
    kmeans_eval = _load_optional_parquet("data/exports/kmeans_evaluation.parquet")
    annotations = _load_optional_parquet("data/exports/llm_rhetorical_annotations.parquet")
    frames = _load_optional_parquet("data/exports/llm_framing_annotations.parquet")
    profiles = _load_optional_json("data/exports/cluster_profiles.json")
    topic_summary = _load_optional_json("data/exports/topic_summary.json")
    topic_map = _load_optional_json("data/exports/cluster_topic_mapping.json")

    has_llm = annotations is not None and not annotations.empty
    has_profiles = profiles is not None and "cluster_summaries" in profiles

    from src.utils.io import load_cluster_names
    cluster_names: dict[int, str] = load_cluster_names()

    # ── Header ────────────────────────────────────────────────────────────
    w(f"# LinkedIn Rhetorical Homogeneity — Analysis Report")
    w(f"")
    w(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*")
    w(f"")
    w("---")
    w("")

    # ── Executive Summary ─────────────────────────────────────────────────
    w("## Executive Summary")
    w("")
    if df is not None and "cluster_hdbscan" in df.columns:
        n_posts = len(df)
        cluster_ids = sorted(df[df["cluster_hdbscan"] >= 0]["cluster_hdbscan"].unique())
        n_clusters = len(cluster_ids)
        n_noise = int((df["cluster_hdbscan"] == -1).sum())
        w(f"A corpus of **{n_posts} LinkedIn posts** was analysed using sentence embeddings "
          f"(all-mpnet-base-v2), UMAP dimensionality reduction, and HDBSCAN density-based "
          f"clustering. The analysis identified **{n_clusters} semantic clusters** with "
          f"{n_noise} posts ({n_noise/n_posts*100:.0f}%) classified as rhetorical outliers.")
        w("")
        if has_profiles:
            cross = profiles.get("cross_cluster_analysis", {})
            verdict = cross.get("homogeneity_verdict", "")
            if verdict:
                w(f"**Homogeneity verdict:** {verdict}")
                w("")
        if has_llm and annotations is not None and "ai_tell_score" in annotations.columns:
            scores = pd.to_numeric(annotations["ai_tell_score"], errors="coerce").dropna()
            _thresh = settings.llm.ai_tell_threshold
            w(f"**AI-tell score** (0 = human, 1 = AI): mean={scores.mean():.2f}, "
              f"median={scores.median():.2f}. "
              f"{(scores > _thresh).sum()} posts ({(scores > _thresh).mean()*100:.0f}%) "
              f"scored above {_thresh}.")
            w("")
        if not has_llm:
            w("*LLM rhetorical annotations pending. "
              "Run `python main.py` (without `--skip-llm`) to add schema and AI-tell analysis.*")
    else:
        w("*Run the full pipeline (`python main.py`) to populate this section.*")
    w("")
    w("---")
    w("")

    # ── Corpus Overview ───────────────────────────────────────────────────
    w("## 1. Corpus Overview")
    w("")
    if df is not None and structural is not None:
        sf = structural if "word_count" in structural.columns else df
        n = len(df)

        if "date" in df.columns:
            dates = pd.to_datetime(df["date"], errors="coerce").dropna()
            if not dates.empty:
                w(f"- **Date range:** {dates.min().date()} – {dates.max().date()}")

        w(f"- **Total posts:** {n}")
        if "word_count" in sf.columns:
            wc = sf["word_count"]
            w(f"- **Word count:** mean={wc.mean():.0f}, median={wc.median():.0f}, "
              f"range={wc.min():.0f}–{wc.max():.0f}")
        if "lexical_diversity" in sf.columns:
            ld = sf["lexical_diversity"]
            w(f"- **Lexical diversity (TTR):** mean={ld.mean():.3f}, std={ld.std():.3f}")
        if "ai_tell_count" in sf.columns:
            at = sf["ai_tell_count"]
            w(f"- **AI-tell phrases:** {(at >= 1).sum()} posts ({(at >= 1).mean()*100:.0f}%) "
              f"contain ≥1 AI-tell phrase; mean={at.mean():.2f}")
        if "has_cta" in sf.columns:
            w(f"- **Call-to-action present:** {sf['has_cta'].mean()*100:.0f}% of posts")
        if "opening_hook_type" in sf.columns:
            top_hook = sf["opening_hook_type"].value_counts().idxmax()
            w(f"- **Most common opening hook:** {top_hook} "
              f"({sf['opening_hook_type'].value_counts().iloc[0]} posts)")
    else:
        w("*No structural data found. Run pipeline stages 1–2.*")
    w("")

    # ── Semantic Similarity Distribution ─────────────────────────────────
    w("## 2. Semantic Similarity Distribution")
    w("")
    w(_figure_ref("similarity_cdf.html", "Interactive pairwise cosine similarity CDF"))
    w("")
    sim_stats = _compute_similarity_metrics()
    if sim_stats:
        w(f"All-pairs cosine similarity across all {sim_stats['n_total']} posts "
          f"({sim_stats['n_pairs']:,} pairs, 768-dimensional sentence embeddings):")
        w("")
        w(f"- **Median:** {sim_stats['median']:.3f} — the corpus baseline is low-to-moderate "
          f"similarity; posts are semantically diverse at the individual level")
        w(f"- **IQR:** [{sim_stats['p25']:.3f}, {sim_stats['p75']:.3f}]  |  "
          f"**p85:** {sim_stats['p85']:.3f}")
        w(f"- **Fraction > 0.45** (network edge threshold): {sim_stats['frac_above_45']*100:.1f}% of pairs")
        w(f"- **Fraction > 0.75** (high similarity): {sim_stats['frac_above_75']*100:.1f}% of pairs")
        w(f"- **Fraction > 0.90** (near-duplicate): {sim_stats['frac_above_90']*100:.1f}% of pairs")
        w("")
        sep = _compute_separation(df=df)
        if sep:
            w_mean, b_mean = sep
            ratio = w_mean / b_mean if b_mean > 0 else 0
            w(f"Within-cluster mean cosine: **{w_mean:.3f}** vs "
              f"between-cluster mean: **{b_mean:.3f}** (separation ratio: **{ratio:.2f}×**). "
              f"Clusters are semantically coherent despite the low corpus-wide baseline.")
    w("")

    # ── Semantic Clustering ───────────────────────────────────────────────
    w("## 3. Semantic Clustering (HDBSCAN)")
    w("")
    w(_figure_ref("umap_scatter.html", "Interactive UMAP scatter — hover to read post excerpts"))
    w("")
    w(_figure_ref("umap_scatter.png", "Static UMAP scatter"))
    w("")
    cohesion = _compute_cluster_cohesion(df=df)
    if df is not None and "cluster_hdbscan" in df.columns:
        cluster_ids = sorted(df[df["cluster_hdbscan"] >= 0]["cluster_hdbscan"].unique())
        n_noise = int((df["cluster_hdbscan"] == -1).sum())
        w(f"HDBSCAN on 5-dimensional UMAP projections identified **{len(cluster_ids)} clusters** "
          f"with {n_noise} noise points ({n_noise/len(df)*100:.0f}% of corpus). "
          f"The UMAP scatter shows the 2D projection coloured by cluster — "
          f"density islands correspond to rhetorical attractor states.")
        w("")
        w("| Cluster | Name | Posts | % of labelled | Cosine cohesion |")
        w("|---|---|---|---|---|")
        labelled = len(df[df["cluster_hdbscan"] >= 0])
        for cid in cluster_ids:
            n_c = int((df["cluster_hdbscan"] == cid).sum())
            name = cluster_names.get(cid, f"Cluster {cid}")
            prob = n_c / labelled * 100 if labelled else 0
            coh = cohesion.get(cid, {}).get("mean_cosine") if cohesion else None
            coh_str = f"{coh:.3f}" if coh is not None else "—"
            w(f"| {cid} | {name} | {n_c} | {prob:.0f}% | {coh_str} |")
        w("")
        if cohesion:
            tightest = max(cohesion, key=lambda c: cohesion[c]["mean_cosine"])
            most_diffuse = min(cohesion, key=lambda c: cohesion[c]["mean_cosine"])
            w(f"**Most cohesive cluster:** {cluster_names.get(tightest, f'Cluster {tightest}')} "
              f"(mean cosine={cohesion[tightest]['mean_cosine']:.3f}) — "
              f"posts within this cluster are the most semantically uniform in the corpus.")
            w("")
            w(f"**Most diffuse cluster:** {cluster_names.get(most_diffuse, f'Cluster {most_diffuse}')} "
              f"(mean cosine={cohesion[most_diffuse]['mean_cosine']:.3f}) — "
              f"broad topic range united by rhetorical grammar rather than subject matter.")
            w("")

        # Cluster quality metrics
        quality = _compute_cluster_quality(df=df)
        if quality:
            sil = quality.get("hdbscan_silhouette")
            dbi = quality.get("hdbscan_davies_bouldin")
            noise_frac = quality.get("hdbscan_noise_fraction")
            parts = []
            if sil is not None:
                parts.append(f"silhouette={sil:.3f}")
            if dbi is not None:
                parts.append(f"Davies-Bouldin={dbi:.3f}")
            if noise_frac is not None:
                parts.append(f"noise={noise_frac*100:.1f}%")
            if parts:
                w(f"**Cluster quality (UMAP 5D space):** {', '.join(parts)}. "
                  f"Silhouette > 0.2 on high-dimensional embeddings indicates non-trivial structure; "
                  f"lower Davies-Bouldin indicates better-separated clusters.")
                w("")

        # K-Means comparison
        if kmeans_eval is not None and not kmeans_eval.empty:
            best_k = int(kmeans_eval["silhouette"].idxmax())
            best_sil = float(kmeans_eval.loc[best_k, "silhouette"])
            w(f"**K-Means comparison (TF-IDF lexical space):** optimal k={best_k} "
              f"(silhouette={best_sil:.3f}). "
              f"Divergence between HDBSCAN semantic clusters and K-Means lexical clusters "
              f"is itself a signal — posts that cluster differently across the two methods "
              f"are rhetorical outliers regardless of surface vocabulary.")
            w("")
            w("| k | Silhouette | Davies-Bouldin | Inertia |")
            w("|---|---|---|---|")
            for k_val, row in kmeans_eval.iterrows():
                marker = " ← optimal" if k_val == best_k else ""
                w(f"| {k_val} | {row['silhouette']:.4f} | {row['davies_bouldin']:.4f} | "
                  f"{row['inertia']:.0f}{marker} |")
            w("")
    w("")

    # ── Cluster Profiles ──────────────────────────────────────────────────
    w("## 4. Cluster Profiles")
    w("")
    if has_profiles:
        w(_figure_ref("cluster_heatmap.html"))
        w("")
        w(_figure_ref("cluster_radar.html"))
        w("")
        for summary in profiles.get("cluster_summaries", []):
            cid = summary.get("cluster_id", "?")
            name = summary.get("cluster_name", f"Cluster {cid}")
            w(f"### {name} (Cluster {cid})")
            w("")
            if "rhetorical_grammar" in summary:
                w(f"**Rhetorical grammar:** {summary['rhetorical_grammar']}")
                w("")
            if "dominant_schema" in summary:
                w(f"**Dominant schema:** `{summary['dominant_schema']}`")
                w("")
            if "shared_worldview" in summary:
                w(f"**Shared worldview:** {summary['shared_worldview']}")
                w("")
            if "distinguishing_vocabulary" in summary:
                vocab = summary["distinguishing_vocabulary"]
                if isinstance(vocab, list):
                    vocab = ", ".join(f"`{v}`" for v in vocab)
                w(f"**Distinctive vocabulary:** {vocab}")
                w("")
            if "ai_homogeneity_assessment" in summary:
                w(f"**AI homogeneity:** {summary['ai_homogeneity_assessment']}")
                w("")
            if "exemplar_excerpt" in summary:
                w(f"> {summary['exemplar_excerpt']}")
                w("")
    else:
        w("*LLM cluster synthesis not yet generated. "
          "Run `python main.py` (without `--skip-llm`) to populate cluster profiles.*")
        w("")

    # ── Topic Modeling ────────────────────────────────────────────────────
    w("## 5. Topic Modeling (BERTopic)")
    w("")
    if topic_summary:
        topic_df = pd.DataFrame(topic_summary)
        non_outlier = topic_df[topic_df["Topic"] != -1] if "Topic" in topic_df.columns else topic_df
        n_topics = len(non_outlier)
        outlier_count = int(topic_df[topic_df["Topic"] == -1]["Count"].sum()) if "Count" in topic_df.columns else "?"
        w(f"BERTopic identified **{n_topics} latent topics** across the corpus "
          f"({outlier_count} posts assigned to the outlier topic).")
        w("")
        _EN_STOPS = {
            "the", "and", "to", "of", "in", "is", "it", "that", "as", "are",
            "with", "for", "this", "on", "at", "be", "was", "by", "an", "or",
            "but", "not", "from", "we", "you", "your", "our", "have", "has",
            "had", "will", "they", "their", "them", "what", "which", "who",
            "how", "its", "my", "so", "if", "do", "than", "into", "can", "all",
            "more", "about", "been", "when", "no", "up", "out", "one", "a",
        }
        label_col = next((c for c in ["Representation", "Name"] if c in topic_df.columns), None)
        if label_col:
            w("| Topic | Posts | Top terms |")
            w("|---|---|---|")
            for _, row in non_outlier.head(10).iterrows():
                count = int(row.get("Count", 0))
                raw = row.get(label_col, [])
                if isinstance(raw, list):
                    meaningful = [t for t in raw if t.lower() not in _EN_STOPS][:6]
                    label = ", ".join(meaningful) if meaningful else ", ".join(raw[:6])
                else:
                    label = str(raw)[:80]
                w(f"| {row['Topic']} | {count} | {label} |")
    else:
        w("*Topic summary not found. Run `python main.py`.*")
    w("")

    # ── LLM Analysis ─────────────────────────────────────────────────────
    w("## 6. LLM Rhetorical Analysis")
    w("")
    if has_llm:
        if "schema" in annotations.columns:
            top_schemas = annotations["schema"].value_counts()
            w("### Rhetorical Schema Distribution")
            w("")
            w(_figure_ref("schema_distribution.html"))
            w("")
            w("| Schema | Posts | % |")
            w("|---|---|---|")
            for schema, count in top_schemas.items():
                w(f"| {schema} | {count} | {count/len(annotations)*100:.0f}% |")
            w("")

            # Decompose "other" entries using other_label + other_label_confidence
            if "other_label" in annotations.columns and (annotations["schema"] == "other").any():
                other_rows = annotations[annotations["schema"] == "other"].copy()
                if "other_label_confidence" in other_rows.columns:
                    conf = pd.to_numeric(other_rows["other_label_confidence"], errors="coerce")
                    high_conf = other_rows[conf >= settings.llm.classification_confidence_threshold]
                    low_conf_n = len(other_rows) - len(high_conf)
                    w(f"**'Other' schema breakdown** — {len(other_rows)} posts; "
                      f"{len(high_conf)} with `other_label_confidence ≥ {settings.llm.classification_confidence_threshold:.2f}`:")
                    w("")
                    if len(high_conf) > 0:
                        label_counts = high_conf["other_label"].value_counts()
                        for label, cnt in label_counts.items():
                            if label and str(label).strip().lower() not in ("none", "nan", ""):
                                w(f"- **{label}** — {cnt} post{'s' if cnt > 1 else ''}")
                    if low_conf_n > 0:
                        w(f"- *{low_conf_n} post{'s' if low_conf_n > 1 else ''} below confidence "
                          f"threshold — sub-label uncertain, counted as unresolved 'other'*")
                else:
                    label_counts = other_rows["other_label"].value_counts()
                    w(f"**'Other' schema breakdown** ({len(other_rows)} posts):")
                    w("")
                    for label, cnt in label_counts.items():
                        if label and str(label).strip().lower() not in ("none", "nan", ""):
                            w(f"- **{label}** — {cnt} post{'s' if cnt > 1 else ''}")
                w("")

        if "ai_tell_score" in annotations.columns:
            scores = pd.to_numeric(annotations["ai_tell_score"], errors="coerce").dropna()
            w("### AI-Tell Score Analysis")
            w("")
            w(_figure_ref("lexical_diversity_hist.html"))
            w("")
            w(f"- Mean: **{scores.mean():.2f}**")
            w(f"- Median: **{scores.median():.2f}**")
            _thresh = settings.llm.ai_tell_threshold
            w(f"- Posts likely AI-assisted (score > {_thresh}): **{(scores > _thresh).sum()}** "
              f"({(scores > _thresh).mean()*100:.0f}%)")
            w("")

        # Hook type distribution — filtered by hook_confidence
        if "hook_type" in annotations.columns:
            w("### Hook Type Distribution (LLM-Classified)")
            w("")
            if "hook_confidence" in annotations.columns:
                hook_conf = pd.to_numeric(annotations["hook_confidence"], errors="coerce")
                hc_mask = hook_conf >= settings.llm.classification_confidence_threshold
                high_conf_hook = annotations[hc_mask]
                low_hook_n = int(len(annotations) - hc_mask.sum())
                mean_hconf = float(hook_conf.dropna().mean()) if hook_conf.notna().any() else 0.0
                w(f"Mean hook classification confidence: **{mean_hconf:.2f}**. "
                  f"Classifications ≥ {settings.llm.classification_confidence_threshold:.2f}: "
                  f"**{int(hc_mask.sum())}** of {len(annotations)} posts "
                  f"({hc_mask.mean()*100:.0f}%).")
                w("")
            else:
                high_conf_hook = annotations
                low_hook_n = 0
            hook_counts = high_conf_hook["hook_type"].value_counts()
            if len(hook_counts) > 0:
                n_h = len(high_conf_hook)
                w("| Hook type | Posts | % of high-confidence |")
                w("|---|---|---|")
                for hook, cnt in hook_counts.items():
                    w(f"| {hook} | {cnt} | {cnt/n_h*100:.0f}% |")
                if low_hook_n > 0:
                    w(f"| *(confidence < {settings.llm.classification_confidence_threshold:.2f} — excluded)* | "
                      f"*{low_hook_n}* | — |")
            w("")

        # Closing type distribution — filtered by closing_confidence
        if "closing_type" in annotations.columns:
            w("### Closing Type Distribution (LLM-Classified)")
            w("")
            if "closing_confidence" in annotations.columns:
                clos_conf = pd.to_numeric(annotations["closing_confidence"], errors="coerce")
                hc_mask = clos_conf >= settings.llm.classification_confidence_threshold
                high_conf_clos = annotations[hc_mask]
                low_clos_n = int(len(annotations) - hc_mask.sum())
                mean_cconf = float(clos_conf.dropna().mean()) if clos_conf.notna().any() else 0.0
                w(f"Mean closing classification confidence: **{mean_cconf:.2f}**. "
                  f"Classifications ≥ {settings.llm.classification_confidence_threshold:.2f}: "
                  f"**{int(hc_mask.sum())}** of {len(annotations)} posts "
                  f"({hc_mask.mean()*100:.0f}%).")
                w("")
            else:
                high_conf_clos = annotations
                low_clos_n = 0
            closing_counts = high_conf_clos["closing_type"].value_counts()
            if len(closing_counts) > 0:
                n_c = len(high_conf_clos)
                w("| Closing type | Posts | % of high-confidence |")
                w("|---|---|---|")
                for closing, cnt in closing_counts.items():
                    w(f"| {closing} | {cnt} | {cnt/n_c*100:.0f}% |")
                if low_clos_n > 0:
                    w(f"| *(confidence < {settings.llm.classification_confidence_threshold:.2f} — excluded)* | "
                      f"*{low_clos_n}* | — |")
            w("")

        if frames is not None and "primary_frame" in frames.columns:
            frame_counts = frames["primary_frame"].value_counts()
            n_unique = int((frame_counts == 1).sum())
            n_total_framed = len(frames)
            w("### Conceptual Frame Diversity")
            w("")
            w(f"Claude classified {n_total_framed} posts into primary conceptual frames. "
              f"**{n_unique} of {len(frame_counts)} distinct frames appear only once** — "
              f"indicating high frame diversity across the corpus (frames are free-text, "
              f"not drawn from a closed taxonomy).")
            recurring = frame_counts[frame_counts > 1]
            if len(recurring) > 0:
                w("")
                w("Frames appearing in more than one post:")
                for frame, count in recurring.items():
                    w(f"- **{frame}** — {count} posts")
            else:
                w("")
                w("*No frame was assigned to more than one post. "
                  "This is consistent with the open-text classification approach; "
                  "a closed-taxonomy reanalysis would be needed to quantify frame convergence.*")
            w("")

        # Noise vs clustered comparison
        if df is not None and "cluster_hdbscan" in df.columns and annotations is not None:
            noise_ids = set(df[df["cluster_hdbscan"] == -1]["post_id"].tolist())
            clustered_ids = set(df[df["cluster_hdbscan"] >= 0]["post_id"].tolist())
            noise_ann = annotations[annotations["post_id"].isin(noise_ids)]
            clust_ann = annotations[annotations["post_id"].isin(clustered_ids)]
            if "ai_tell_score" in annotations.columns and len(noise_ann) > 0:
                ns = pd.to_numeric(noise_ann["ai_tell_score"], errors="coerce").dropna()
                cs = pd.to_numeric(clust_ann["ai_tell_score"], errors="coerce").dropna()
                sn_noise = pd.to_numeric(noise_ann.get("structural_novelty", pd.Series(dtype=float)), errors="coerce").dropna() if "structural_novelty" in noise_ann.columns else pd.Series(dtype=float)
                sn_clust = pd.to_numeric(clust_ann.get("structural_novelty", pd.Series(dtype=float)), errors="coerce").dropna() if "structural_novelty" in clust_ann.columns else pd.Series(dtype=float)
                w("### Noise Posts vs Clustered Posts")
                w("")
                w(f"The {len(noise_ann)} noise posts (HDBSCAN outliers) show a counterintuitive pattern:")
                w("")
                w(f"| Metric | Noise posts (n={len(noise_ann)}) | Clustered posts (n={len(clust_ann)}) |")
                w("|---|---|---|")
                w(f"| AI-tell score (mean) | **{ns.mean():.2f}** | {cs.mean():.2f} |")
                w(f"| AI-tell score (median) | {ns.median():.2f} | {cs.median():.2f} |")
                if len(sn_noise) > 0 and len(sn_clust) > 0:
                    w(f"| Structural novelty (mean) | {sn_noise.mean():.2f} | {sn_clust.mean():.2f} |")
                # Confidence comparisons — lower confidence in noise posts would suggest
                # their rhetorical structure is genuinely harder to classify, not just rare.
                ns_hconf = pd.to_numeric(noise_ann["hook_confidence"], errors="coerce").dropna() if "hook_confidence" in noise_ann.columns else pd.Series(dtype=float)
                cs_hconf = pd.to_numeric(clust_ann["hook_confidence"], errors="coerce").dropna() if "hook_confidence" in clust_ann.columns else pd.Series(dtype=float)
                ns_cconf = pd.to_numeric(noise_ann["closing_confidence"], errors="coerce").dropna() if "closing_confidence" in noise_ann.columns else pd.Series(dtype=float)
                cs_cconf = pd.to_numeric(clust_ann["closing_confidence"], errors="coerce").dropna() if "closing_confidence" in clust_ann.columns else pd.Series(dtype=float)
                if len(ns_hconf) > 0 and len(cs_hconf) > 0:
                    w(f"| Hook classification confidence (mean) | {ns_hconf.mean():.2f} | {cs_hconf.mean():.2f} |")
                if len(ns_cconf) > 0 and len(cs_cconf) > 0:
                    w(f"| Closing classification confidence (mean) | {ns_cconf.mean():.2f} | {cs_cconf.mean():.2f} |")
                w("")
                # Build interpretation — extend with confidence finding if data is available
                interp = (
                    "**Interpretation:** Noise posts score *higher* on AI-tell yet *lower* on structural "
                    "novelty than clustered posts. This suggests AI-assisted writing in this corpus "
                    "produces semantically diffuse content that resists topical clustering, while "
                    "remaining structurally predictable — the opposite of what 'outlier' intuitively implies. "
                    "Rhetorical idiosyncrasy and AI assistance may be correlated, not opposed."
                )
                if len(ns_hconf) > 0 and len(cs_hconf) > 0:
                    hconf_diff = cs_hconf.mean() - ns_hconf.mean()
                    if abs(hconf_diff) >= 0.05:
                        direction = "lower" if hconf_diff > 0 else "higher"
                        interp += (
                            f" The {direction} hook classification confidence for noise posts "
                            f"({ns_hconf.mean():.2f} vs {cs_hconf.mean():.2f} for clustered) "
                            f"suggests their opening structures are genuinely less legible to the "
                            f"classifier — consistent with structural idiosyncrasy rather than merely topical diffuseness."
                        )
                w(interp)
                w("")

        if has_profiles:
            cross = profiles.get("cross_cluster_analysis", {})
            # Unwrap raw_response if LLM returned JSON inside a markdown code fence
            if "raw_response" in cross:
                import re as _re
                raw = cross["raw_response"]
                # Strip markdown fences, then find the outermost JSON object
                stripped = _re.sub(r"^```[a-z]*\s*", "", raw.strip(), flags=_re.IGNORECASE)
                stripped = _re.sub(r"\s*```$", "", stripped.strip())
                try:
                    cross = json.loads(stripped)
                except json.JSONDecodeError:
                    # Try to extract whatever partial JSON is recoverable
                    m = _re.search(r"\{[\s\S]+\}", stripped)
                    if m:
                        try:
                            cross = json.loads(m.group())
                        except json.JSONDecodeError:
                            logger.warning(
                                "Cross-cluster JSON unparseable — likely truncated. "
                                "Re-run `python main.py` to regenerate."
                            )
                            cross = {}

            w("### Cross-Cluster Synthesis")
            w("")
            if "shared_infrastructure" in cross:
                w(f"**Shared infrastructure:** {cross['shared_infrastructure']}")
                w("")
            if "homogeneity_verdict" in cross:
                w(f"**Homogeneity verdict:** {cross['homogeneity_verdict']}")
                w("")
            if "ai_hypothesis_assessment" in cross:
                w(f"**AI hypothesis assessment:** {cross['ai_hypothesis_assessment']}")
                w("")
            if not any(k in cross for k in ("shared_infrastructure", "homogeneity_verdict", "ai_hypothesis_assessment")):
                w("*Cross-cluster synthesis pending or truncated. "
                  "Re-run `python main.py` (without `--skip-llm`) to regenerate.*")
                w("")
    else:
        w("*LLM annotations not available. Run `python main.py` (without `--skip-llm`).*")
    w("")

    # ── Visualisation Index ───────────────────────────────────────────────
    w("## 7. Figure Index")
    w("")
    w("| Figure | File |")
    w("|---|---|")
    figure_descriptions = {
        "umap_scatter.html": "Interactive UMAP scatter (HDBSCAN clusters)",
        "umap_scatter.png": "Static UMAP scatter",
        "cluster_heatmap.html": "Cluster × structural feature heatmap",
        "cluster_radar.html": "Cluster structural profiles — radar chart",
        "similarity_cdf.html": "Pairwise cosine similarity CDF",
        "lexical_diversity_hist.html": "Lexical diversity distribution",
        "schema_distribution.html": "Rhetorical schema distribution per cluster",
        "similarity_network.html": "Semantic similarity network graph",
    }
    wc_files = sorted(_FIGURES_DIR.glob("wordcloud_cluster_*.png")) if _FIGURES_DIR.exists() else []
    for f in wc_files:
        cid_str = f.stem.replace("wordcloud_cluster_", "")
        cid = int(cid_str) if cid_str.isdigit() else cid_str
        figure_descriptions[f.name] = f"Word cloud — {cluster_names.get(cid, f'Cluster {cid}')}"

    for fname, desc in figure_descriptions.items():
        # HTML files live in reports/html/, PNG files in reports/figures/
        fpath = (_HTML_DIR if fname.endswith(".html") else _FIGURES_DIR) / fname
        exists = "✓" if fpath.exists() else "○"
        w(f"| {exists} {desc} | `{fname}` |")
    w("")
    w("---")
    w("")
    w("*This report was generated automatically from pipeline outputs. "
      "Re-run `python main.py` and `python main.py --generate-report` to refresh.*")

    # ── Write to disk ─────────────────────────────────────────────────────
    _REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written → %s", _REPORT_PATH)
    return _REPORT_PATH
