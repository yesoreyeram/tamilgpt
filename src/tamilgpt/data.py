"""Load, validate and partition factual cinema records before templating."""

import csv
import random
from pathlib import Path

import torch

from tamilgpt.tokenizer import ByteTokenizer

TEMPLATES = {
    "director": [
        "Who directed {title}?",
        "Director of {title}?",
        "{title} was directed by whom?",
    ],
    "year": [
        "When was {title} released?",
        "Release year of {title}?",
        "In what year was {title} released?",
    ],
}
Record = dict[str, str]
Example = tuple[str, str]


def read_records(path: Path) -> list[Record]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames not in (["title", "year", "director"], ["film_id", "title", "year", "director"]):
            raise ValueError("Data must contain title, year, director columns")
        rows = list(reader)
    seen = set()
    for row in rows:
        if None in row or any(row[k] is None for k in ("title", "year", "director")):
            raise ValueError("Malformed data row")
        if not row["title"] or not row["title"].strip() or not (row["year"] or row["director"]):
            raise ValueError("Missing field in dataset")
        key = row["title"].strip().casefold()
        if key in seen:
            raise ValueError(f"Duplicate title: {row['title']}")
        seen.add(key)
        if row["year"] and (not row["year"].isdigit() or not 1900 <= int(row["year"]) <= 2100):
            raise ValueError(f"Invalid release year: {row['year']}")
    if len(rows) < 5:
        raise ValueError("At least five records are required")
    return rows


def split_records(rows: list[Record], seed: int) -> tuple[list[Record], list[Record]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    holdout = max(1, len(rows) // 5)
    return shuffled[:-holdout], shuffled[-holdout:]


def examples(rows: list[Record], indices: list[int]) -> list[Example]:
    return [
        (templates[i].format(title=row["title"]), row[key])
        for row in rows
        for key, templates in TEMPLATES.items()
        if row[key]
        for i in indices
    ]


def collate(
    ex: list[Example], tokenizer: ByteTokenizer, context: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher forcing; mask prompt and padding, supervise answer bytes and EOS."""
    if not ex:
        raise ValueError("Empty batch")
    inputs, targets = [], []
    for question, answer in ex:
        prompt = tokenizer.prompt(question)
        seq = prompt + tokenizer.encode(answer) + [tokenizer.eos]
        if len(seq) > context + 1:
            raise ValueError("Example too long for model context")
        x, y = seq[:-1], seq[1:]
        y[:len(prompt)-1] = [-100] * (len(prompt)-1)
        inputs.append(x)
        targets.append(y)
    length = max(map(len, inputs))
    return (
        torch.tensor([x + [tokenizer.pad] * (length-len(x)) for x in inputs]),
        torch.tensor([y + [-100] * (length-len(y)) for y in targets]),
    )


def fitting_examples(ex: list[Example], tokenizer: ByteTokenizer, context: int) -> list[Example]:
    return [
        (q, a) for q, a in ex
        if len(tokenizer.prompt(q)) + len(tokenizer.encode(a)) + 1 <= context + 1
    ]
