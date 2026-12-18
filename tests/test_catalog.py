import json

import pytest

from tamilgpt.catalog import normalize, training_records, write_snapshot
from tamilgpt.data import examples, fitting_examples, read_records
from tamilgpt.tokenizer import ByteTokenizer


def binding(film, title="", ta="", date="", director="", name=""):
    result = {"film": {"value": f"http://www.wikidata.org/entity/{film}"}}
    for key, val in (("title", title), ("tamilTitle", ta), ("date", date),
                     ("directorName", name)):
        if val:
            result[key] = {"value": val}
    if director:
        result["director"] = {"value": f"http://www.wikidata.org/entity/{director}"}
    return result


def test_normalize_groups_entities_and_handles_partial_metadata():
    bindings = [
        binding("Q1", "Same title", "தமிழ்", "1992-01-01T00:00:00Z", "Q10", "A"),
        binding("Q1", "Same title", "தமிழ்", "1993-01-01T00:00:00Z", "Q11", "B"),
        binding("Q2", "Same title", date="2001-01-01T00:00:00Z"),
        binding("Q3", "Missing credits"),
    ]
    catalog = normalize(bindings)
    assert catalog == normalize(list(reversed(bindings)))
    assert len(catalog) == 3
    assert catalog[0]["year"] == 1992
    assert catalog[0]["title_ta"] == "தமிழ்"
    assert len(catalog[0]["directors"]) == 2
    rows = training_records(catalog)
    assert len(rows) == 2
    assert rows[0]["title"] == "Same title (1992)"
    assert rows[1]["director"] == ""
    assert len(examples([rows[1]], [0, 1])) == 2


def test_snapshot_is_canonical_and_rejects_partial_fetch(tmp_path):
    rows = [binding(f"Q{i}", f"Film {i}", date="1995-01-01T00:00:00Z") for i in range(1, 8)]
    with pytest.raises(ValueError, match="coverage too small"):
        write_snapshot(rows, tmp_path, min_films=8)
    assert not (tmp_path / "catalog.jsonl").exists()
    first = write_snapshot(rows, tmp_path, min_films=5)
    second = write_snapshot(list(reversed(rows)), tmp_path, min_films=5)
    assert first == second
    assert len(read_records(tmp_path / "data.tsv")) == 7
    assert json.loads((tmp_path / "catalog-metadata.json").read_text())["films"] == 7


def test_oversize_example_filter():
    assert fitting_examples([("X" * 500, "Y"), ("X", "Y")], ByteTokenizer(), 128) == [("X", "Y")]


def test_unknown_director_is_not_an_entity_or_a_fabricated_fact():
    row = binding("Q1", "Unknown credit film", date="2005-01-01T00:00:00Z")
    row["director"] = {"type": "uri", "value": "http://www.wikidata.org/.well-known/genid/abc"}
    catalog = normalize([row])
    assert catalog[0]["unknown_director"]
    assert catalog[0]["directors"] == []
    assert training_records(catalog)[0]["director"] == ""
