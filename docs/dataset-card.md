# CineGPT seed dataset

- Source: independently authored educational list of 40 Tamil films with title,
  release year and director. No scraped lyrics, subtitles, scripts or plot text.
- Language: English transliterations only.
- Provenance: manually compiled factual seed, not individually source-verified.
  Do not mistake the records for a complete, validated film database.
- Split: shuffle a copy using seed 42; hold out 20% of movie titles completely.
  Generate training question templates only for training records; separate
  template types are held out for evaluation on known and unseen films.
- Outputs: metrics.json includes movie titles in both partitions, dataset
  SHA-256, all evaluation predictions and exact-match counts.

## Roadmap

1. Collect CC0 structured data with source/entity IDs and retrieval snapshots.
2. Validate release-year and credit ambiguity; represent remakes, alternative
   titles and language variants using stable entity IDs.
3. Add Tamil/Tanglish aliases using permitted sources.
4. Split by entities and question patterns to reduce leakage.
5. Review training dataset licences and factual accuracy before broader release.

The held-out movies have facts absent from training by construction. Their score
is an out-of-domain diagnostic, not proof of knowledge retrieval capability.

## Expanded catalogue

See [catalogue data and schedule](catalog.md) for live CC0 Wikidata data. The original 40-record seed is retained for tests only.
