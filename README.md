# TamilGPT

First model: **CineGPT-Tiny** (Tamil cinema).

A learning project: a small causal language model trained **from random weights** on Tamil cinema metadata. No pretrained checkpoint, paid API, GPU, or external account is needed. It generates text, not database lookups.

## Run on GitHub

The public repository's default branch is main; active MVP work lives on mvp.
The **Refresh Tamil film catalog and train (CPU)** workflow fetches CC0 Wikidata
film metadata, trains from scratch on a new fingerprint, evaluates and uploads
an artifact. A successful main-branch run publishes an immutable experimental
prerelease. The cron is configured for minute 17 of every hour and becomes active
after the workflow reaches main. The separate seed training workflow is manual
only. [Catalog and schedule documentation](docs/catalog.md).

Public-only standard CPU runners, bounded timeouts, bounded evaluations and
fingerprint-based deduplication constrain resource usage. No paid GPU or API.
MVP branch runs never publish releases.

## Local reproduction

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
tamilgpt train --steps 600
tamilgpt ask 'Who directed Roja?'
```

Run `pytest -q` and `ruff check src tests cinegpt.py` to validate changes. See [architecture](docs/architecture.md), [dataset card](docs/dataset-card.md) and [development guide](CONTRIBUTING.md).

The tiny transformer uses UTF-8 byte tokens, 4 layers, 4 heads, 128 embedding features, 128-token context and tied embeddings. Actual parameter count is written to config.json. Output contains safetensors weights, tokenizer metadata, configuration, a checksum manifest and metrics with model-generated predictions. Training is deterministic in seed and sample selection; floating-point reproducibility across hardware is not guaranteed.

## Seed data and evaluation limitations

The 40-row independently authored seed of factual movie titles, years and directors was compiled as a small educational demonstration, not a validated or exhaustive cinema database. It is English-only, has heavy director imbalance, and contains no lyrics, scripts or copyrighted plot text. Check individual facts before relying on them.

The split holds out eight movies entirely, and a separate paraphrase template for the remaining movies. Exact-match scores on seen questions, unseen wording and unseen movies are separate. The unseen-movie score measures absence of memorized facts, not evidence that a generative model can retrieve unknown information. No accuracy target is promised. The model can hallucinate and is not designed as a reliable chatbot or factual service.

The next phase should source and verify CC0 Wikidata facts with entity IDs, add more diverse cinema relations, train a tokenizer and extend Tamil/Tanglish coverage. The experimental pre-release records the actual training metrics and seed data; any later stable release needs source provenance and quality review.
