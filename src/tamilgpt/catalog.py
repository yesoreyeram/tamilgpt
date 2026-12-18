"""Fetch, normalize and fingerprint CC0 Tamil-language film records from Wikidata."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "TamilGPT/0.1 (https://github.com/yesoreyeram/tamilgpt; educational film catalogue)"
MAX_BYTES = 50 * 1024 * 1024
MAX_BINDINGS = 100_000
QUERY = """SELECT DISTINCT ?film ?title ?tamilTitle ?date ?director ?directorName WHERE {
  ?film wdt:P364 wd:Q5885 ;
        wdt:P31/wdt:P279* wd:Q11424 .
  OPTIONAL { ?film rdfs:label ?title . FILTER(LANG(?title) = "en") }
  OPTIONAL { ?film rdfs:label ?tamilTitle . FILTER(LANG(?tamilTitle) = "ta") }
  OPTIONAL { ?film wdt:P577 ?date . }
  OPTIONAL {
    ?film wdt:P57 ?director .
    OPTIONAL { ?director rdfs:label ?directorName . FILTER(LANG(?directorName) = "en") }
  }
}
LIMIT 100000
"""


def fetch_bindings() -> list[dict]:
    request = Request(
        ENDPOINT,
        data=urlencode({"query": QUERY, "format": "json"}).encode(),
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=90) as response:
                raw = response.read(MAX_BYTES + 1)
                if len(raw) > MAX_BYTES:
                    raise ValueError("Source response exceeds safe maximum")
                data = json.loads(raw)
                rows = data["results"]["bindings"]
                if not isinstance(rows, list) or len(rows) >= MAX_BINDINGS:
                    raise ValueError("Truncated or invalid source response")
                return rows
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            retry_after = exc.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 5 * (2 ** attempt)
            if wait > 60:
                raise RuntimeError("Source asked client to retry later") from exc
            time.sleep(wait)
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(5 * (2 ** attempt))
    raise RuntimeError("Source retries exhausted")


def value(binding: dict, key: str) -> str:
    return binding.get(key, {}).get("value", "")


def entity_id(uri: str) -> str:
    match = re.fullmatch(r"https?://www\.wikidata\.org/entity/(Q[1-9][0-9]*)", uri)
    if not match:
        raise ValueError(f"Unexpected Wikidata entity URI: {uri}")
    return match.group(1)


def clean(text: str) -> str:
    return " ".join(text.split())


def normalize(bindings: list[dict]) -> list[dict]:
    """Group all bindings by film QID, deduplicate dates and directors."""
    grouped = {}
    for b in bindings:
        qid = entity_id(value(b, "film"))
        record = grouped.setdefault(qid, {
            "film_id": qid, "en": set(), "ta": set(), "dates": set(), "directors": {},
            "unknown_director": False,
        })
        for key, source in (("en", "title"), ("ta", "tamilTitle")):
            text = clean(value(b, source))
            if text:
                record[key].add(text)
        date = value(b, "date")
        if date and re.match(r"^[+-]?\d{4,}-\d{2}-\d{2}T", date):
            record["dates"].add(date)
        director_uri = value(b, "director")
        if director_uri:
            if b.get("director", {}).get("type") == "bnode" or "/.well-known/genid/" in director_uri:
                record["unknown_director"] = True
                continue
            did = entity_id(director_uri)
            names = record["directors"].setdefault(did, set())
            name = clean(value(b, "directorName"))
            if name:
                names.add(name)
    result = []
    for qid in sorted(grouped, key=lambda x: int(x[1:])):
        r = grouped[qid]
        years = sorted({
            int(d[:4]) for d in r["dates"]
            if len(d) >= 4 and d[:4].isdigit() and 1900 <= int(d[:4]) <= 2100
        })
        result.append({
            "film_id": qid,
            "source_url": f"https://www.wikidata.org/wiki/{qid}",
            "title": sorted(r["en"])[0] if r["en"] else "",
            "title_ta": sorted(r["ta"])[0] if r["ta"] else "",
            "release_dates": sorted(r["dates"]),
            "year": years[0] if years else None,
            "unknown_director": r["unknown_director"],
            "directors": [
                {"id": did, "name": sorted(names)[0] if names else ""}
                for did, names in sorted(r["directors"].items())
            ],
        })
    return result


def training_records(catalog: list[dict]) -> list[dict]:
    """One row per usable film, retain partial metadata, disambiguate titles."""
    rows = []
    for r in catalog:
        title = r["title"] or r["title_ta"]
        directors = ", ".join(sorted({d["name"] for d in r["directors"] if d["name"]}))
        if title and (r["year"] is not None or directors):
            rows.append({
                "film_id": r["film_id"], "title": title,
                "year": str(r["year"] or ""), "director": directors,
            })
    counts = Counter(r["title"].casefold() for r in rows)
    for r in rows:
        if counts[r["title"].casefold()] > 1:
            r["title"] += f" ({r['year'] or r['film_id']})"
    counts = Counter(r["title"].casefold() for r in rows)
    for r in rows:
        if counts[r["title"].casefold()] > 1:
            r["title"] += f" [{r['film_id']}]"
    if len({r["title"].casefold() for r in rows}) != len(rows):
        raise ValueError("Duplicate canonical training titles")
    return rows


def write_snapshot(bindings: list[dict], output: Path, min_films: int = 1000) -> dict:
    catalog = normalize(bindings)
    rows = training_records(catalog)
    if len(catalog) < min_films or len(rows) < min_films:
        raise ValueError(
            f"Source coverage too small: {len(catalog)} catalog / {len(rows)} training films"
        )
    output.mkdir(parents=True, exist_ok=True)
    encoded = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in catalog)
    (output / "catalog.jsonl").write_text(encoded, encoding="utf-8")
    with (output / "data.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["film_id", "title", "year", "director"],
            delimiter="\t", lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    info = {
        "source": ENDPOINT, "license": "CC0-1.0",
        "query": QUERY, "films": len(catalog), "training_films": len(rows),
        "with_year": sum(r["year"] is not None for r in catalog),
        "with_tamil_title": sum(bool(r["title_ta"]) for r in catalog),
        "with_named_director": sum(any(d["name"] for d in r["directors"]) for r in catalog),
        "catalog_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "training_sha256": hashlib.sha256((output / "data.tsv").read_bytes()).hexdigest(),
    }
    (output / "catalog-metadata.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    refresh = sub.add_parser("refresh")
    refresh.add_argument("--output", type=Path, default=Path("snapshot"))
    count = sub.add_parser("count")
    count.add_argument("from_year", type=int)
    count.add_argument("to_year", type=int)
    count.add_argument("--catalog", type=Path, default=Path("snapshot/catalog.jsonl"))
    args = parser.parse_args()
    if args.command == "refresh":
        print(json.dumps(write_snapshot(fetch_bindings(), args.output), indent=2))
    else:
        if args.from_year > args.to_year:
            parser.error("from_year must not exceed to_year")
        rows = [json.loads(line) for line in args.catalog.read_text(encoding="utf-8").splitlines()]
        count = sum(
            r["year"] is not None and args.from_year <= r["year"] <= args.to_year
            for r in rows
        )
        print(json.dumps({"count": count, "catalog_size": len(rows),
                          "from_year": args.from_year, "to_year": args.to_year,
                          "scope": "Known earliest release years in this Wikidata snapshot"}))


if __name__ == "__main__":
    main()
