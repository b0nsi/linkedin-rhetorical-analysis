# PostAnalysis — LinkedIn Rhetorical Homogeneity Analyzer

A digital humanities NLP pipeline to test whether LinkedIn posts share a common **rhetorical grammar** — the same structural logic, conceptual framing, and argumentative moves — regardless of surface variation in topic or style.

The hypothesis: AI-assisted writing accelerates convergence toward a narrow set of rhetorical templates. This pipeline applies semantic clustering, topic modeling, structural feature extraction, and LLM-based rhetorical analysis to measure that convergence across a corpus of ~160 posts.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full analytical framework and pipeline design.

---

## Requirements

| Requirement | Notes |
|---|---|
| Python 3.11 – 3.14 | Tested on 3.14.3. See [spaCy note](#spacy-3x-is-incompatible-with-python-314) if on 3.11/3.12 |
| pip 24+ | `pip install --upgrade pip` |
| Anthropic API key | Required for LLM analysis only — all clustering stages run without it |
| C compiler | Required to build `hdbscan` from source if no pre-built wheel is available |

---

## Installation — macOS / Linux

### 1. Clone or download the project

```bash
git clone <repo-url> PostAnalysis
cd PostAnalysis
```

### 2. Create and activate the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Your prompt should show `(.venv)`.

### 3. Upgrade pip

```bash
pip install --upgrade pip setuptools wheel
```

### 4. Fix SSL certificates (macOS — one-time per machine)

Python installed from python.org on macOS does not trust system CA certificates. Fix this before installing anything else; otherwise NLTK data downloads and Hugging Face model fetches fail with `CERTIFICATE_VERIFY_FAILED`.

```bash
pip install --upgrade certifi
/Applications/Python\ 3.xx/Install\ Certificates.command
```

If the `.command` script is unavailable (conda, pyenv, etc.), run the equivalent manually:

```python
import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
```

> This step is **not** needed for Python installed via Homebrew or conda — those use the system keychain.

### 5. Install project dependencies

```bash
pip install -r requirements.txt
```

`torch` (~80 MB), `scipy` (~20 MB), and `llvmlite` (~40 MB) are the largest downloads. Expect 5–10 minutes on first run.

`hdbscan` may compile from source if no pre-built wheel exists for your Python version. On macOS this requires Xcode Command Line Tools:

```bash
xcode-select --install
```

To also install dev/testing tools:

```bash
pip install -r requirements-dev.txt
```

### 6. Download NLTK language data (one-time per machine)

```bash
python -c "
import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
import nltk
for pkg in ['punkt', 'punkt_tab', 'wordnet', 'averaged_perceptron_tagger_eng', 'stopwords', 'omw-1.4']:
    nltk.download(pkg)
"
```

Data goes to `~/nltk_data` and is shared across all environments on the machine.

### 7. Add your Anthropic API key

```bash
cp .env.example .env
```

Edit `.env`:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

The LLM analysis stage requires this key. All clustering and feature extraction stages run without it.

### 8. Place your data file

```bash
cp /path/to/your/linkedin_posts.xlsx data/raw/linkedin_posts.xlsx
```

The file must contain at least two columns. The default expected names are `Date` and `Text`. If your column names differ, edit `data.date_column` and `data.text_column` in [config/settings.yaml](config/settings.yaml).

### 9. Verify the installation

```bash
python -c "
packages = [
    'pandas', 'numpy', 'sentence_transformers', 'bertopic',
    'umap', 'hdbscan', 'sklearn', 'anthropic', 'plotly',
    'nltk', 'networkx', 'wordcloud', 'pydantic_settings', 'yaml', 'rich'
]
for p in packages:
    __import__(p)
    print(f'  OK  {p}')
print('All imports passed.')
"
```

---

## Installation — Windows

### 1. Clone or download the project

```powershell
git clone <repo-url> PostAnalysis
cd PostAnalysis
```

### 2. Create and activate the virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Upgrade pip

```powershell
pip install --upgrade pip setuptools wheel
```

### 4. Fix SSL certificates (Windows — one-time per machine)

Windows Python does not automatically use the system certificate store for Python HTTPS connections. This causes `CERTIFICATE_VERIFY_FAILED` errors during NLTK downloads, Hugging Face model fetches, and `pip install` itself on some corporate networks.

**Step 4a — Upgrade certifi**

```powershell
pip install --upgrade certifi
```

> **win32 note.** If you are on 32-bit Python, pin to a specific version that maintains full root CA coverage:
> ```powershell
> pip install "certifi==2024.2.2"
> ```
> Newer certifi releases have removed some root CAs that affect certain download servers on win32.

**Step 4b — Set environment variables for the current session**

```powershell
$cert = python -c "import certifi; print(certifi.where())"
$env:SSL_CERT_FILE = $cert
$env:REQUESTS_CA_BUNDLE = $cert
```

To make this permanent, add `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` as user environment variables pointing to the certifi bundle path.

**Step 4c — On corporate networks with TLS inspection**

If your network uses a proxy that injects its own certificate (common in enterprise environments), pip installs will still fail. Add the `--trusted-host` flags:

```powershell
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org --upgrade pip setuptools wheel
pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```

### 5. Install project dependencies

```powershell
pip install -r requirements.txt
```

`hdbscan` compiles from source on Windows if no pre-built wheel is available. This requires **Microsoft C++ Build Tools**:

1. Download from [visualstudio.microsoft.com/visual-cpp-build-tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/)
2. During installation, select **"Desktop development with C++"**
3. Restart PowerShell after installation, then re-run `pip install -r requirements.txt`

To also install dev/testing tools:

```powershell
pip install -r requirements-dev.txt
```

### 6. Download NLTK language data (one-time per machine)

```powershell
python -c "
import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
import nltk
for pkg in ['punkt', 'punkt_tab', 'wordnet', 'averaged_perceptron_tagger_eng', 'stopwords', 'omw-1.4']:
    nltk.download(pkg)
"
```

Data goes to `%APPDATA%\nltk_data` and is shared across environments on the machine.

### 7. Add your Anthropic API key

```powershell
copy .env.example .env
```

Edit `.env` with any text editor:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### 8. Place your data file

```powershell
copy C:\path\to\linkedin_posts.xlsx data\raw\linkedin_posts.xlsx
```

### 9. Verify the installation

```powershell
python -c "
packages = ['pandas','numpy','sentence_transformers','bertopic','umap','hdbscan','sklearn','anthropic','plotly','nltk','networkx','wordcloud','pydantic_settings','yaml','rich']
[(__import__(p), print(f'  OK  {p}')) for p in packages]
print('All imports passed.')
"
```

---

## Running the analysis

`main.py` orchestrates all 12 pipeline stages. Intermediate results are cached — re-running resumes automatically from the last completed stage.

```bash
# Full pipeline (stages 1–11)
python main.py

# Skip Claude API calls (saves cost; clustering and visualization still run)
python main.py --skip-llm

# Skip both LLM and visualization (preprocessing + clustering only)
python main.py --skip-llm --skip-viz

# Force every stage to recompute from scratch
python main.py --force-recompute

# Regenerate the analysis report from existing cached outputs (no pipeline stages)
python main.py --generate-report

# Generate the LinkedIn article draft from existing outputs (requires LLM stage first)
python main.py --generate-article

# Report + article together
python main.py --generate-report --generate-article
```

> **`--generate-article` prerequisites:** the LLM stage must have run (`cluster_profiles.json` and `llm_rhetorical_annotations.parquet` must exist). Run the full pipeline first, then use this flag to regenerate the article without re-running everything.

---

## Article prompt setup

The article generation prompt lives in `config/article_prompt.yaml`. This file is **git-ignored** — it contains your author voice profile and is personal to you. The repository ships only the example template.

### 1. Create your prompt file

```bash
cp config/article_prompt.example.yaml config/article_prompt.yaml
```

### 2. Fill in your author voice profile

Open `config/article_prompt.yaml` and replace the `AUTHOR VOICE PROFILE` block in the `system:` prompt with a description of your own background, writing style, tone, frame of reference, and what you want readers to understand about you. The more specific you are, the more the generated article will sound like you rather than a generic LLM output.

The `user:` section contains the structural instructions for the article. Edit these to match your research question, findings, and how you want each section handled.

### 3. Bump the version if you regenerate

If you edit your prompt after already generating an article, bump the `version:` field to invalidate the disk cache and force a fresh LLM call:

```yaml
version: "1.1"   # was "1.0" — cache invalidated, fresh generation on next run
```

---

## LLM backend configuration

The LLM backend is configured in [config/settings.yaml](config/settings.yaml):

```yaml
llm:
  backend: "anthropic"       # default
  model: "claude-opus-4-6"
```

To use a local model via [Ollama](https://ollama.ai):

```bash
ollama pull llama3.2
```

```yaml
llm:
  backend: "ollama"
  model: "llama3.2"
  ollama_base_url: "http://localhost:11434"
```

Then install the optional Ollama Python package:

```bash
pip install ollama
# or: pip install "postanalysis[ollama]"
```

---

## Known Issues

### spaCy 3.x is incompatible with Python 3.14

**Symptom:**

```
pydantic.v1.errors.ConfigError: unable to infer type for attribute "REGEX"
```

**Cause.** spaCy 3.x uses `pydantic.v1` internally, which relies on Python internals removed in 3.14.

**Resolution.** spaCy is not listed in `requirements.txt`. NLTK replaces it for all preprocessing tasks:

| spaCy capability | NLTK replacement |
|---|---|
| Tokenization | `nltk.word_tokenize` |
| Lemmatization | `nltk.stem.WordNetLemmatizer` |
| POS tagging | `nltk.pos_tag` |
| Stop-word removal | `nltk.corpus.stopwords` |

For LinkedIn posts (50–300 words), NLTK is fully adequate. If you are on Python 3.11/3.12 and want spaCy: `pip install "spacy>=3.7" && python -m spacy download en_core_web_sm`, then update `src/preprocessing/normalizer.py`.

---

### NLTK / HuggingFace downloads fail with CERTIFICATE_VERIFY_FAILED

**macOS:** Follow step 4 of the macOS installation. Run `pip install --upgrade certifi` and use the SSL context override in the NLTK download command.

**Windows:** Follow step 4 of the Windows installation. Set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to the certifi bundle path. On win32, pin `certifi==2024.2.2`.

---

### hdbscan fails to build on Windows

**Symptom:**

```
error: Microsoft Visual C++ 14.0 or greater is required
```

**Resolution.** Install Microsoft C++ Build Tools (see Windows installation step 5). After installation, open a new terminal, reactivate the venv, and re-run `pip install -r requirements.txt`.

---

### LLM stage fails with KeyError: 'ANTHROPIC_API_KEY'

**Resolution.** Copy `.env.example` to `.env` and add your key. The LLM stage is fully additive — clustering, structural analysis, and visualization all run without it using `--skip-llm`.

---

## Project structure

```
PostAnalysis/
├── config/
│   ├── settings.yaml               # All tunable parameters
│   ├── prompts.yaml                # LLM prompt templates (versioned — bumping version invalidates cache)
│   ├── article_prompt.yaml         # Your article prompt — git-ignored (personal voice)
│   └── article_prompt.example.yaml # Template: copy → article_prompt.yaml, fill in your voice
├── data/
│   ├── raw/                   # Original Excel file — never modified, git-ignored
│   ├── processed/             # posts_clean.parquet, structural_features.parquet
│   ├── features/              # embeddings.npy, tfidf_matrix.npz, umap_2d.npy, umap_5d.npy
│   ├── exports/               # cluster_profiles.json, llm_rhetorical_annotations.parquet,
│   │                          #   llm_framing_annotations.parquet, kmeans_evaluation.parquet,
│   │                          #   topic_summary.json, clusters.csv
│   └── .llm_cache/            # Disk cache for all LLM calls (git-ignored)
├── src/
│   ├── ingestion/
│   │   └── loader.py              # Excel → DataFrame, validation, dedup, language detect
│   ├── preprocessing/
│   │   ├── cleaner.py             # Hashtag/emoji/whitespace normalization
│   │   ├── normalizer.py          # Tokenization, lemmatization, stop-word removal (NLTK)
│   │   └── structural.py          # Rule-based structural feature extraction
│   ├── features/
│   │   ├── embeddings.py          # sentence-transformers embedding generation
│   │   ├── tfidf.py               # TF-IDF vectorization
│   │   └── topic_model.py         # BERTopic topic modeling
│   ├── clustering/
│   │   ├── reduction.py           # UMAP (two runs: 5D for clustering, 2D for visualization)
│   │   ├── hdbscan_cluster.py     # HDBSCAN primary clustering
│   │   ├── kmeans_cluster.py      # K-Means comparative clustering
│   │   └── evaluation.py          # Silhouette, Davies-Bouldin, elbow method
│   ├── llm/
│   │   ├── base_client.py         # Abstract base: caching, complete(), complete_text()
│   │   ├── anthropic_client.py    # Claude backend (default)
│   │   ├── ollama_client.py       # Ollama local backend (optional)
│   │   ├── client.py              # Factory: get_client() + module-level singleton
│   │   ├── classifier.py          # Per-post rhetorical schema classification
│   │   ├── framing.py             # Per-post conceptual frame extraction
│   │   └── cluster_analyst.py     # Cluster synthesis + cross-cluster comparison
│   ├── reporting/
│   │   ├── report_generator.py    # Markdown analysis report from cached pipeline outputs
│   │   └── article_finalizer.py   # Article generation (LLM) + placeholder replacement
│   ├── visualization/
│   │   ├── scatter.py             # UMAP scatter (interactive HTML + static PNG)
│   │   ├── heatmap.py             # Structural feature heatmap across clusters
│   │   ├── wordcloud_gen.py       # Per-cluster word clouds
│   │   ├── radar.py               # Cluster profile radar charts
│   │   └── network.py             # Semantic similarity network graph
│   └── utils/
│       ├── config.py              # Pydantic Settings loader (module-level singleton)
│       ├── io.py                  # Parquet / NPY / JSON read-write helpers
│       └── logging_setup.py       # Rich-formatted structured logging
├── reports/
│   ├── figures/                   # Static PNG exports (git-ignored)
│   ├── html/                      # Interactive HTML exports (git-ignored)
│   └── summaries/                 # analysis_report.md, linkedin_article_final.md (git-ignored)
├── tests/
│   ├── test_cleaner.py
│   ├── test_structural.py
│   └── test_article_finalizer.py
├── main.py                        # Single entry point — orchestrates all 12 stages
├── .env.example                   # API key template
├── requirements.txt               # Loose version bounds
├── requirements.lock              # Exact pinned versions (full reproducible environment)
├── requirements-dev.txt           # Dev tools: pytest, ruff
└── pyproject.toml                 # Project metadata and optional dependencies
```

---

## Reproducibility

- `requirements.lock` pins all installed packages to exact versions. To reproduce the exact environment:

  ```bash
  pip install -r requirements.lock
  ```

- All LLM calls are cached to `data/.llm_cache/` keyed on SHA-256(backend + model + system prompt + user prompt). Re-running does not re-bill if the cache is warm.

- `prompts.yaml` carries a `version` field. Bumping it invalidates the disk cache for that prompt, forcing a fresh LLM call on the next run.

- UMAP has a stochastic element. `umap.random_state: 42` in [config/settings.yaml](config/settings.yaml) fixes the projection across runs.

- HDBSCAN results are deterministic given the same UMAP output and settings.

---

## License

Copyright 2026 - b0nsi

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0-or-later)**.

| Term | Meaning |
|---|---|
| **Copyleft** | Derivative works must be released under the same AGPL-3.0 license |
| **Network use** | If you run a modified version as a network service, you must publish the source |
| **Patent grant** | Contributors grant an express patent license to all recipients |

Full license text: [LICENSE](LICENSE)
Third-party attributions: [NOTICES.md](NOTICES.md)
