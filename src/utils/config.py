# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026 - b0nsi
"""Typed configuration loader using pydantic-settings + YAML."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class DataConfig(BaseModel):
    raw_file: str = "data/raw/linkedin_posts.xlsx"
    text_column: str = "text"
    date_column: str = "date"
    min_word_count: int = 10


class PreprocessingConfig(BaseModel):
    remove_hashtags_from_text: bool = True
    keep_hashtags_as_metadata: bool = True
    remove_emojis: bool = False
    normalize_unicode: bool = True
    language_filter: str | None = "en"
    opening_hook_chars: int = 200         # Characters of post used for opening hook detection


class EmbeddingsConfig(BaseModel):
    model: str = "all-mpnet-base-v2"
    batch_size: int = 32
    normalize_embeddings: bool = True


class UMAPConfig(BaseModel):
    n_neighbors: int = 15
    min_dist: float = 0.1        # For 2D visualization
    min_dist_cluster: float = 0.0  # For clustering input — preserve local density
    metric: str = "cosine"
    n_components_cluster: int = 5
    n_components_viz: int = 2
    random_state: int = 42


class HDBSCANConfig(BaseModel):
    min_cluster_size: int = 8
    min_samples: int = 5
    cluster_selection_epsilon: float = 0.0
    cluster_selection_method: str = "eom"   # "eom" (default) | "leaf" (finer-grained)
    metric: str = "euclidean"


class KMeansConfig(BaseModel):
    k_range: list[int] = Field(default_factory=lambda: [3, 12])
    random_state: int = 42
    n_init: int = 20


class TFIDFConfig(BaseModel):
    max_features: int = 5000              # Vocabulary cap for TF-IDF matrix
    min_df: int = 2                       # Minimum document frequency (ignore rarer terms)
    max_df: float = 0.90                  # Maximum document frequency (ignore near-universal terms)
    ngram_range: list[int] = Field(default_factory=lambda: [1, 2])  # [min_n, max_n]
    sublinear_tf: bool = True             # Apply log(1+tf) instead of raw tf


class BERTopicConfig(BaseModel):
    nr_topics: int | Literal["auto"] = "auto"
    min_topic_size: int = 5
    top_n_words: int = 10
    min_df: int = 2                          # Minimum document frequency for CountVectorizer


class LLMConfig(BaseModel):
    backend: Literal["anthropic", "ollama"] = "anthropic"
    model: str = "claude-opus-4-6"
    ollama_base_url: str = "http://localhost:11434"
    max_tokens: int = 2048                   # Cap for structured JSON calls
    model_max_tokens: int = 8192             # Fallback ceiling when caller passes max_tokens=None
    temperature: float = 0.2
    use_cache: bool = True
    cache_dir: str = "data/.llm_cache"
    ai_tell_threshold: float = 0.7           # Score above which a post is classified as AI-assisted
    classification_confidence_threshold: float = 0.50  # Min confidence to include hook/closing/other_label in distributions
    max_posts_per_cluster: int = 25          # Centroid-based sampling cap for cluster synthesis


class VisualizationConfig(BaseModel):
    similarity_threshold: float = 0.45
    max_network_edges: int = 500
    output_format: list[str] = Field(default_factory=lambda: ["html", "png"])
    output_dir: str = "reports/figures"      # Static PNG outputs
    output_dir_html: str = "reports/html"    # Interactive HTML outputs
    color_palette: str = "tab10"
    png_dpi: int = 150
    wordcloud_max_words: int = 60            # Maximum words displayed per word cloud
    cdf_sample_n: int = 100                  # Posts sampled for pairwise cosine similarity CDF
    histogram_bins: int = 30                 # Bins for lexical diversity histogram


class Settings(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    umap: UMAPConfig = Field(default_factory=UMAPConfig)
    hdbscan: HDBSCANConfig = Field(default_factory=HDBSCANConfig)
    kmeans: KMeansConfig = Field(default_factory=KMeansConfig)
    tfidf: TFIDFConfig = Field(default_factory=TFIDFConfig)
    bertopic: BERTopicConfig = Field(default_factory=BERTopicConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)


def load_settings(config_path: str | Path = "config/settings.yaml") -> Settings:
    path = Path(config_path)
    if not path.exists():
        return Settings()
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Settings.model_validate(data or {})


# Module-level singleton
settings = load_settings()
