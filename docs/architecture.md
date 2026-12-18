# Architecture

TamilGPT is a model laboratory, not a hosted inference service. CineGPT-Tiny is its first model.

## Boundaries

| Module | Responsibility |
|---|---|
| config | Validated, immutable configuration |
| tokenizer | UTF-8 byte IDs and special tokens |
| data | TSV validation, record-level split, templates, collation and answer-only labels |
| model | Causal Transformer, tied input/output embeddings |
| training | Seeded CPU training, loss and validation, weight roundtrip |
| evaluation | Exact-match sample predictions |
| artifacts | Safetensors, versioned JSON and SHA-256 manifest |
| inference | Greedy bounded generation |
| cli | Training and inference interface |

## Data flow

```mermaid
flowchart LR
    A[Seed TSV] --> B[Validate and split records]
    B --> C[Training templates]
    B --> D[Held-out templates and movies]
    C --> E[Tokenizer and collation]
    E --> F[Randomly initialized Transformer]
    F --> G[Training with AdamW]
    G --> H[Evaluation]
    D --> H
    H --> I[Weights, config, metrics, checksums]
    I --> J[GitHub Actions artifact]
```

The model conditions answers on tokenized questions and optimizes cross-entropy
over the answer bytes and end-of-sequence token. Prompt and padding tokens are
masked in the targets. Causal attention prevents future-token leakage.

## Budget and security

Only public-repository standard CPU runners are permitted. Validation has a
15-minute timeout; full training has a 25-minute timeout and bounded step
count. No paid services, tokens or GPU runners are required.
Training and CI jobs have read-only repository permissions. A separate
main-only publication job downloads weights and uses contents:write to
create an experimental release. MVP branch runs never create releases.
Safetensors avoids executable pickle deserialization. No remote model code
or external dataset is fetched during training; dependencies are pinned.

## Known limitations

The seed consists of 40 records, 32 train and eight held out. This is a
pipeline-learning experiment, not a reliable factual assistant. The English-only
seed and byte tokenizer are not Tamil instruction training; multilingual
models and licensed factual data ingestion are future work.

Artifact format v1 includes architecture, tokenizer, metrics and checksums.
Initial flat-config checkpoints can still be loaded. Random seeds are set,
but byte-exact reproducibility across different hardware is not guaranteed.

## Expanded pipeline

See [catalog](catalog.md). The default branch hourly workflow refreshes a normalized source snapshot, deduplicates unchanged releases by fingerprint and trains only when needed. The seed pipeline remains manually dispatchable.
