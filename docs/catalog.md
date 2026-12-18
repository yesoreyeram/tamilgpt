# Hourly Tamil film catalogue

## Scope and licensing

The catalogue collects films in Wikidata with original language Tamil (Q5885)
and an instance/subclass path to film (Q11424). It uses structured facts
from the CC0-licensed Wikidata main namespace. It does not scrape movie
scripts, subtitles, lyrics or plot descriptions. See
[licensing](https://www.wikidata.org/wiki/Wikidata:Licensing) and
[query API](https://www.wikidata.org/wiki/Help:Data_access).

This is **all records matching that query at refresh time, not all Tamil films
ever made**. Missing language/classification claims, unreconciled duplicates,
alternate titles and incomplete dates are limitations of the source. The
catalogue retains film QIDs, source URLs, English and Tamil labels, release
dates, director QIDs and available director labels. The earliest known valid
release year is a convention, not necessarily the original Tamil release.

The training projection retains records with a usable title and at least one
year or named director. Missing facts do not become invented answers. Repeated
titles are disambiguated deterministically. Long questions/answers outside the
small model's context are excluded and counted. Evaluation splits are by film
before generating templates; metrics use deterministic bounded samples of at most
128 per group. Unseen film facts cannot be reliably inferred by this model.

## Operations

Workflow: .github/workflows/catalog.yml.

- Hourly at minute 17 UTC (to avoid scheduling at top of the hour).
- Pushes on mvp trigger an initial expanded train. MVP never publishes releases.
- Once merged to main, scheduled refreshes compare a content fingerprint
  (catalogue, training projection, model code, dependencies, hyperparameters)
  with an existing immutable release. Unchanged data and code skip training.
- On a new fingerprint, train from random weights for 1200 steps on a standard
  public CPU runner; no paid API or hardware. Successful main jobs publish an
  experimental prerelease containing weights, metrics, dataset, metadata, licence.
- Manually dispatch with force_train to run on an unchanged fingerprint. Existing
  releases remain immutable. Failed/undersized/truncated refreshes do not train
  or modify a previous release. Retries are bounded, with a descriptive User-Agent.
- Standard public-repository runners are free subject to GitHub policy; timeout
  limits, public-only jobs and short artifact retention constrain usage. Scheduled
  workflows can be delayed or disabled after 60 days of repository inactivity.
- Catalog/snapshot artifact retention: one day (intermediate); model output:
  seven days on branches; successful main releases persist.

GitHub schedule events run only from the default branch. This schedule is
configured in mvp but not activated until the PR is merged into main.
[GitHub schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).

## Local usage

```sh
# Fetching needs only the Python standard library.
PYTHONPATH=src python -m tamilgpt.catalog refresh --output snapshot
# Exact count of records in the snapshot, never a language model guess.
PYTHONPATH=src python -m tamilgpt.catalog count 1985 1992 --catalog snapshot/catalog.jsonl
# With the project installed:
tamilgpt train --steps 1200 --dataset snapshot/data.tsv
```

No dataset or model weights are committed to Git. Artifacts and releases
preserve generated data for reproducibility. Source aggregation may be
incomplete and model accuracy is not guaranteed.
