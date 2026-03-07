# LinkedIn Rhetorical Homogeneity Analyzer — Architecture

## Thesis

LinkedIn posts may share a deep **rhetorical grammar** — a common structural logic and conceptual framing — regardless of surface variation in topic, tone, or style. The hypothesis is that AI-assisted writing accelerates convergence toward a narrow set of rhetorical templates. This project applies digital humanities and computational NLP methods to test that hypothesis across a corpus of ~160 posts.

---

## Analytical Framework

| Concept | Application |
|---|---|
| **Distant reading** (Moretti) | Macro-level patterns across the corpus, not individual posts |
| **Stylometry** | Authorial fingerprints: sentence length, lexical richness, punctuation cadence |
| **Conceptual framing** (Lakoff/Johnson) | Hidden assumptions that make the argument coherent |
| **Rhetorical schema analysis** | Hook → Body → Resolution → CTA — the underlying grammar |
| **Topic modeling** | BERTopic to surface latent thematic clusters |
| **Semantic clustering** | UMAP + HDBSCAN on sentence embeddings |

---

## Pipeline Stages

```
Excel Input
    │
    ▼
[Stage 1 — INGESTION]           Load, validate, deduplicate, language detection
    │                           → data/processed/posts_raw.parquet
    ▼
[Stage 2 — PREPROCESSING]       Clean hashtags/emojis, normalize whitespace,
    │                           tokenize, lemmatize, stop-word removal,
    │                           extract structural features
    │                           → posts_clean.parquet, structural_features.parquet
    ▼
[Stage 3 — EMBEDDINGS]          sentence-transformers (all-mpnet-base-v2)
    │                           → data/features/embeddings.npy
    ▼
[Stage 4 — TF-IDF]              Sparse TF-IDF matrix for K-Means input
    │                           → data/features/tfidf_matrix.npz + tfidf_vectorizer.joblib
    ▼
[Stage 5 — UMAP]                Two independent projections:
    │                             5D (min_dist=0.0) → HDBSCAN input
    │                             2D (min_dist=0.1) → visualization only
    │                           → data/features/umap_5d.npy + umap_2d.npy
    ▼
[Stage 6 — HDBSCAN]             Primary density-based clustering (noise-aware)
    │                           → cluster_hdbscan + hdbscan_probability columns in df
    ▼
[Stage 7 — K-MEANS]             Comparative lexical clustering on TF-IDF
    │                           → cluster_kmeans column; data/exports/kmeans_evaluation.parquet
    ▼
[Stage 8 — BERTOPIC]            Topic modeling on full corpus, informed by embeddings
    │                           → data/exports/topic_summary.json
    │                             data/exports/cluster_topic_mapping.json
    ▼
[Stage 9 — LLM ANALYSIS]        Per-post: rhetorical schema, conceptual frame, AI-tell score
    │                           Cluster-level: synthesis + cross-cluster comparison
    │                           → data/exports/llm_rhetorical_annotations.parquet
    │                             data/exports/llm_framing_annotations.parquet
    │                             data/exports/cluster_profiles.json
    ▼
[Stage 10 — VISUALIZATION]      Scatter, heatmap, word clouds, radar, network graph
    │                           → reports/figures/ (PNG) + reports/html/ (interactive)
    ▼
[Stage 11 — REPORT]             Markdown analysis report from all cached outputs
    │                           → reports/summaries/analysis_report.md
    ▼
[Stage 12 — ARTICLE]            LLM generates article; placeholder replacement applied
                                → reports/summaries/linkedin_article_final.md
```

Stages 1–8 are deterministic and cached to disk. Stage 9 (LLM) is cached by prompt hash. Stages 11–12 are opt-in via `--generate-report` and `--generate-article`.

---

## Directory Structure

```
PostAnalysis/
│
├── config/
│   ├── settings.yaml              # All tunable parameters — single source of truth
│   ├── prompts.yaml               # LLM prompt templates (versioned; bump version to invalidate cache)
│   └── article_prompt.yaml        # Article generation prompt (voice profile, structure, disclaimer)
│
├── data/
│   ├── raw/                       # Original Excel file — never modified, git-ignored
│   ├── processed/                 # Cleaned and featurized text
│   │   ├── posts_raw.parquet
│   │   ├── posts_clean.parquet
│   │   └── structural_features.parquet
│   ├── features/                  # Computed numerical features
│   │   ├── embeddings.npy         # 768-dim sentence embeddings (N × 768)
│   │   ├── tfidf_matrix.npz       # Sparse TF-IDF matrix
│   │   ├── tfidf_vectorizer.joblib
│   │   ├── umap_5d.npy            # 5D UMAP projection (HDBSCAN input)
│   │   └── umap_2d.npy            # 2D UMAP projection (visualization only)
│   ├── exports/                   # Final outputs
│   │   ├── clusters.csv           # Stakeholder-facing cluster assignment table
│   │   ├── cluster_profiles.json  # LLM cluster synthesis + cross-cluster comparison
│   │   ├── cluster_topic_mapping.json
│   │   ├── topic_summary.json
│   │   ├── kmeans_evaluation.parquet
│   │   ├── llm_rhetorical_annotations.parquet
│   │   └── llm_framing_annotations.parquet
│   └── .llm_cache/                # Disk cache for all LLM calls (git-ignored)
│
├── src/
│   ├── ingestion/
│   │   └── loader.py              # Excel → DataFrame, dedup, language detection
│   │
│   ├── preprocessing/
│   │   ├── cleaner.py             # Hashtag/emoji/whitespace normalization
│   │   ├── normalizer.py          # NLTK tokenization, lemmatization, stop-word removal
│   │   └── structural.py          # Rule-based structural feature extraction
│   │
│   ├── features/
│   │   ├── embeddings.py          # sentence-transformers inference
│   │   ├── tfidf.py               # TF-IDF vectorization (scikit-learn)
│   │   └── topic_model.py         # BERTopic with lemmatizing CountVectorizer
│   │
│   ├── clustering/
│   │   ├── reduction.py           # UMAP — separate runs for clustering and visualization
│   │   ├── hdbscan_cluster.py     # HDBSCAN + membership probability
│   │   ├── kmeans_cluster.py      # K-Means sweep + elbow/silhouette evaluation
│   │   └── evaluation.py          # Silhouette score, Davies-Bouldin index
│   │
│   ├── llm/
│   │   ├── base_client.py         # Abstract base: SHA-256 disk cache, complete(), complete_text()
│   │   ├── anthropic_client.py    # Claude backend (default; max_tokens=None → 8192)
│   │   ├── ollama_client.py       # Ollama local backend (optional; max_tokens=None → model default)
│   │   ├── client.py              # get_client() factory + module-level singleton
│   │   ├── classifier.py          # Per-post rhetorical schema → structured JSON
│   │   ├── framing.py             # Per-post conceptual frame extraction → structured JSON
│   │   └── cluster_analyst.py     # Cluster synthesis + cross-cluster comparison
│   │
│   ├── reporting/
│   │   ├── report_generator.py    # Markdown report from cached pipeline outputs
│   │   └── article_finalizer.py   # generate_article() (LLM) + finalize_article() (token replacement)
│   │
│   ├── visualization/
│   │   ├── scatter.py             # UMAP scatter (Plotly interactive + Matplotlib static)
│   │   ├── heatmap.py             # Structural feature heatmap across clusters
│   │   ├── wordcloud_gen.py       # Per-cluster word clouds
│   │   ├── radar.py               # Cluster profile radar charts
│   │   └── network.py             # Semantic similarity network graph (NetworkX + Plotly)
│   │
│   └── utils/
│       ├── config.py              # Pydantic Settings loader (module-level singleton)
│       ├── io.py                  # Parquet / NPY / JSON read-write helpers
│       └── logging_setup.py       # Rich-formatted structured logging
│
├── reports/
│   ├── figures/                   # Static PNG exports (git-ignored, regenerated each run)
│   ├── html/                      # Interactive HTML exports (git-ignored)
│   └── summaries/                 # analysis_report.md, linkedin_article_final.md (git-ignored)
│
├── tests/
│   ├── test_cleaner.py
│   ├── test_structural.py
│   └── test_article_finalizer.py
│
├── main.py                        # Single entry point — orchestrates all 12 stages
├── .env.example                   # ANTHROPIC_API_KEY template
├── requirements.txt               # Loose version bounds
├── requirements.lock              # Exact pinned environment (full reproducibility)
├── requirements-dev.txt           # Dev tools: pytest, ruff
└── pyproject.toml                 # Project metadata + optional dependencies
```

---

## Feature Engineering

### Structural features (rule-based, per post)

| Feature | Description |
|---|---|
| `char_count` | Raw character count |
| `word_count` | Token count after cleaning |
| `sentence_count` | Sentence boundary detection |
| `avg_sentence_length` | words / sentences |
| `paragraph_count` | Double-newline segmentation |
| `hashtag_count` | Hashtags extracted before cleaning |
| `emoji_count` | Unicode emoji detection |
| `question_count` | `?` occurrences |
| `exclamation_count` | `!` occurrences |
| `has_bullet_list` | `-`, `•`, `*` bullet patterns |
| `has_numbered_list` | `1.`, `2.` numbered list patterns |
| `has_cta` | "Comment below", "Share if", "Follow me", etc. |
| `opening_hook_type` | Question / Bold claim / Personal story / Stat / Quote |
| `closing_type` | CTA / Rhetorical question / Statement / Hashtag dump |
| `lexical_diversity` | Type-token ratio (TTR) |
| `first_person_ratio` | I/my/me mentions / word count |
| `ai_tell_count` | Rule-based AI-phrase pattern matches |

### LLM analysis tasks (per post, structured JSON output)

| Task | Output fields |
|---|---|
| **Rhetorical schema** | `schema`, `hook_type`, `hook_confidence`, `closing_type`, `closing_confidence`, `emotional_register`, `implied_worldview`, `structural_novelty` |
| **AI-tell scoring** | `ai_tell_score` (0–1), `ai_tell_evidence` (up to 3 phrases) |
| **Conceptual framing** | `primary_frame`, `secondary_frames`, `hidden_assumptions`, `target_identity`, `status_move` |

### LLM analysis tasks (cluster-level)

| Task | Output fields |
|---|---|
| **Cluster synthesis** | `cluster_name`, `rhetorical_grammar`, `dominant_schema`, `shared_worldview`, `distinguishing_vocabulary`, `structural_signature`, `ai_homogeneity_assessment`, `exemplar_excerpt` |
| **Cross-cluster comparison** | `shared_infrastructure`, `key_differentiators`, `homogeneity_verdict`, `ai_hypothesis_assessment` |

---

## Clustering Strategy

```
Embeddings (768-dim)
    │
    ├─► UMAP 5D (min_dist=0.0) ──► HDBSCAN       primary: noise-aware, unknown k
    │
    ├─► UMAP 2D (min_dist=0.1) ──► Visualization  scatter plot only, not used for clustering
    │
    └─► TF-IDF                 ──► K-Means        comparative: lexical clustering, fixed k
```

Two parallel clustering methods allow direct comparison:

- **Semantic clusters** (HDBSCAN on UMAP embeddings) — posts that *mean* similarly
- **Lexical clusters** (K-Means on TF-IDF) — posts that *sound* similarly

A post that lands in different clusters across both methods is rhetorically heterodox — that divergence is itself an analytical signal.

### HDBSCAN noise handling

Posts that don't satisfy the minimum cluster density requirement are labelled noise (`cluster_hdbscan = -1`). These are not discarded; they appear in visualization and are counted as a structural finding. High noise rates (~29% in the current corpus) indicate a meaningful minority of genuinely idiosyncratic posts.

---

## LLM Architecture

### Multi-backend client

```
get_client(backend=None)          factory in src/llm/client.py
    │
    ├── "anthropic" (default) ──► AnthropicClient(BaseLLMClient)
    │                              model: claude-opus-4-6
    │                              max_tokens=None → 8192 (model ceiling)
    │
    └── "ollama"              ──► OllamaClient(BaseLLMClient)
                                   model: configurable (llama3.2, mistral, etc.)
                                   max_tokens=None → omits num_predict (model default)
```

`BaseLLMClient` implements shared disk caching and the two public methods:
- `complete(system, user, max_tokens)` → parsed JSON dict
- `complete_text(system, user, max_tokens)` → raw string

Cache key: `SHA-256(backend + model + system_prompt + user_prompt)[:16]`. Identical calls never hit the API twice.

**Token budget discipline:**
- Structured JSON calls (classifier, framing, cluster synthesis) pass `max_tokens=settings.llm.max_tokens` (default 2048)
- Article generation passes no `max_tokens` → model uses its full output capacity

### Cluster synthesis scaling

`synthesize_cluster()` ranks posts by HDBSCAN membership probability (higher = closer to cluster core) and selects at most `settings.llm.max_posts_per_cluster` (default 25) for the synthesis prompt. The full cluster count (`n_posts`) is still reported to the LLM; only the text payload is sampled.

This keeps input tokens bounded regardless of corpus size:

| Corpus size | Largest cluster (est.) | Input tokens without cap | Input tokens with cap |
|---|---|---|---|
| 160 posts (current) | ~30 posts | ~10k | ~10k (no sampling) |
| 800 posts | ~145 posts | ~48k | ~9k |
| 3,200 posts | ~580 posts | ~190k | ~9k |

### Prompt versioning and cache invalidation

`config/prompts.yaml` carries a top-level `version` field. Bumping it changes the cache key for every call that uses that prompt, forcing a full re-run of the LLM stage on the next execution.

---

## Visualization Inventory

| Output | File | What it shows |
|---|---|---|
| UMAP scatter (interactive) | `umap_scatter.html` | Full corpus cluster map, hover = post excerpt |
| UMAP scatter (static) | `umap_scatter.png` | Same, publication-ready PNG |
| Structural feature heatmap | `heatmap.html/png` | Clusters × structural features matrix |
| Per-cluster word clouds | `wordcloud_cluster_N.png` | Dominant vocabulary per cluster |
| Radar chart | `radar.html/png` | Cluster profile across 6 key dimensions |
| Similarity network | `similarity_network.html` | Posts as nodes, edges = cosine sim ≥ threshold |
| Lexical diversity histogram | `lexical_diversity.html/png` | TTR distribution across corpus |
| Similarity CDF | `similarity_cdf.html/png` | Cumulative pairwise cosine similarity distribution |

---

## Article Generation

Article production is a two-step process, both triggered by `--generate-article`:

1. **`generate_article()`** — calls the LLM with the full `analysis_report.md`. The LLM writes all prose and embeds five placeholder tokens (`[TOP SCHEMA]`, `[SCHEMA PERCENT]`, `[MEAN SCORE]`, `[MEDIAN SCORE]`, `[AI PERCENT]`) wherever it cites specific statistics. This separates prose quality from numerical accuracy.

2. **`finalize_article()`** — reads `llm_rhetorical_annotations.parquet`, computes the five statistics exactly, and replaces the tokens in the draft. The AI-tell threshold for `[AI PERCENT]` is read from `settings.llm.ai_tell_threshold` (default 0.7).

The article prompt lives in `config/article_prompt.yaml` (separate from `prompts.yaml`) and includes the disclaimer verbatim, voice profile, and per-section briefs.

---

## Configuration Reference

All parameters live in `config/settings.yaml`. The pydantic `Settings` model in `src/utils/config.py` validates them at startup and provides a module-level singleton (`settings`) imported throughout `src/`.

```yaml
data:
  raw_file: "data/raw/linkedin_posts.xlsx"
  text_column: "Text"
  date_column: "Date"
  min_word_count: 10            # Posts shorter than this are dropped after cleaning

preprocessing:
  remove_hashtags_from_text: true   # Strip from text; kept as metadata
  keep_hashtags_as_metadata: true
  remove_emojis: false              # Emojis kept; counted as structural features
  normalize_unicode: true
  language_filter: "en"             # null = keep all languages

embeddings:
  model: "all-mpnet-base-v2"        # Switch to paraphrase-multilingual-mpnet-base-v2 if multilingual
  batch_size: 32
  normalize_embeddings: true        # Required for cosine similarity to be numerically correct

umap:
  n_neighbors: 15
  min_dist: 0.1                     # 2D visualization
  min_dist_cluster: 0.0             # 5D clustering input — preserves local density for HDBSCAN
  metric: "cosine"
  n_components_cluster: 5
  n_components_viz: 2
  random_state: 42

hdbscan:
  min_cluster_size: 8               # Minimum posts per cluster (~5% of a 160-post corpus)
  min_samples: 5                    # Core-point conservativeness
  cluster_selection_epsilon: 0.0
  cluster_selection_method: "eom"   # "eom" (default) | "leaf" (finer-grained)
  metric: "euclidean"               # Applied to UMAP-reduced space

kmeans:
  k_range: [3, 12]                  # Sweep for elbow + silhouette analysis
  random_state: 42
  n_init: 20

bertopic:
  nr_topics: "auto"                 # BERTopic merges until stable
  min_topic_size: 5
  top_n_words: 10
  min_df: 2                         # Minimum document frequency for CountVectorizer

llm:
  backend: "anthropic"              # "anthropic" | "ollama"
  model: "claude-opus-4-6"
  ollama_base_url: "http://localhost:11434"
  max_tokens: 2048                  # For structured JSON calls only
  temperature: 0.2
  use_cache: true
  cache_dir: "data/.llm_cache"
  ai_tell_threshold: 0.7            # Posts above this score counted as AI-assisted in article
  max_posts_per_cluster: 25         # Centroid-based sample cap for cluster synthesis

visualization:
  similarity_threshold: 0.45        # Network edge threshold (calibrated to corpus p85)
  max_network_edges: 500
  output_format: ["html", "png"]
  png_dpi: 150
  output_dir: "reports/figures"
  output_dir_html: "reports/html"
  color_palette: "tab10"
```

---

## Execution Reference

All stages are orchestrated through `main.py`. Modules in `src/` are library code and are not designed to be run directly.

```bash
# Full pipeline (stages 1–11, no article)
python main.py

# Skip LLM API calls (saves cost; clustering, visualization, and report still run)
python main.py --skip-llm

# Skip both LLM and visualization
python main.py --skip-llm --skip-viz

# Force full recompute — deletes all cached artifacts except raw data
python main.py --force-recompute

# Regenerate the analysis report from existing outputs (no pipeline re-run)
python main.py --generate-report

# Generate the LinkedIn article from existing outputs (requires LLM stage first)
python main.py --generate-article

# Both together
python main.py --generate-report --generate-article
```

Cached artifacts by stage:

| Stages | Cache location |
|---|---|
| 1–2 (ingestion, preprocessing) | `data/processed/` |
| 3–5 (embeddings, TF-IDF, UMAP) | `data/features/` |
| 6–8 (clustering, BERTopic) | columns in df + `data/exports/` |
| 9 (LLM) | `data/.llm_cache/` (prompt hash) + `data/exports/` |
| 10 (visualization) | `reports/figures/`, `reports/html/` |
| 11–12 (report, article) | `reports/summaries/` |

---

## Key Design Decisions

**Why HDBSCAN as the primary clusterer?**
With ~160 posts and no ground truth for cluster count, HDBSCAN avoids forcing every post into a cluster. Noise points (genuinely idiosyncratic posts) are identified as outliers rather than polluting cluster centroids. The noise rate itself (~29% in the current corpus) is a meaningful finding — it measures the degree of rhetorical heterodoxy in the corpus.

**Why sentence-transformers over API embeddings?**
Local inference, zero per-call cost, and full reproducibility. `all-mpnet-base-v2` performs comparably to `text-embedding-ada-002` on semantic similarity benchmarks and produces 768-dim vectors suitable for UMAP. Switch to `paraphrase-multilingual-mpnet-base-v2` if the corpus contains non-English posts.

**Why two UMAP runs?**
HDBSCAN requires tight local density (`min_dist=0.0`) to identify cluster boundaries correctly. Visualizations require spread (`min_dist=0.1`) to be readable. Using the same projection for both produces either bad clusters or ugly scatter plots.

**Why BERTopic over LDA?**
LDA struggles with short texts. BERTopic uses pre-computed sentence embeddings as its backbone, producing more coherent topics for a corpus of LinkedIn posts (50–300 words each).

**Why parquet for intermediate data?**
Parquet preserves dtypes, is 5–10× faster to read/write than CSV, and supports columnar compression. CSVs are produced only for stakeholder exports (`data/exports/clusters.csv`).

**Why a disk cache for LLM calls?**
LLM calls are expensive (cost) and non-deterministic (temperature > 0). The disk cache makes the analysis reproducible across runs without re-billing. The cache is keyed on a SHA-256 hash of the backend, model, system prompt, and user prompt — identical calls return instantly from disk.

**Why centroid-based sampling for cluster synthesis?**
Sending every post in a large cluster would push input tokens toward the context limit as the corpus grows, degrade LLM attention ("lost in the middle"), and inflate cost linearly. HDBSCAN already provides `hdbscan_probability` — the membership probability for each post, where higher values indicate posts closer to the cluster core. Selecting the top N by this score yields the most representative sample with a fixed, predictable token budget regardless of corpus size.

**Why separate `article_prompt.yaml` from `prompts.yaml`?**
Article generation uses a different prompt lifecycle: it is verbose (full voice profile, per-section briefs, embedded disclaimer), uncapped in output tokens, and not subject to the same cache-invalidation semantics as the analytical prompts. Separating the two files keeps each focused and independently versioned.
