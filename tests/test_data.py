from pathlib import Path

import pytest

from tamilgpt.data import collate, examples, read_records, split_records
from tamilgpt.tokenizer import ByteTokenizer

DATA = Path(__file__).resolve().parents[1] / "data.tsv"


def test_partition_is_deterministic_nonoverlapping_and_complete():
    rows = read_records(DATA)
    train, test = split_records(rows, 42)
    assert (train, test) == split_records(rows, 42)
    assert len(train) + len(test) == len(rows)
    assert {r["title"] for r in train}.isdisjoint(r["title"] for r in test)
    assert set(examples(train, [0, 1])).isdisjoint(examples(train, [2]))


def test_collate_masks_prompt_and_padding_and_supervises_eos():
    t = ByteTokenizer()
    q, a = "Who directed Roja?", "Mani Ratnam"
    x, y = collate([(q, a), ("Q", "A")], t, 128)
    prompt = t.prompt(q)
    assert x.shape == y.shape
    assert all(v == -100 for v in y[0, :len(prompt)-1].tolist())
    assert y[0, len(prompt)-1:].tolist() == t.encode(a) + [t.eos]
    assert y[1, -1].item() == -100


def test_rejects_oversize_examples():
    with pytest.raises(ValueError, match="too long"):
        collate([("long question", "long answer")], ByteTokenizer(), 5)


def test_invalid_data_is_rejected(tmp_path):
    path = tmp_path / "data.tsv"
    path.write_text("title\tyear\tdirector\nRoja\tx\tMani Ratnam\n")
    with pytest.raises(ValueError, match="Invalid release year"):
        read_records(path)
