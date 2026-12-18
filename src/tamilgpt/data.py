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
        if reader.fieldnames != ["title", "year", "director"]:
            raise ValueError("Data must contain title, year, director columns")
        rows = list(reader)
    seen = set()
    for row in rows:
        if any(not row[k] or not row[k].strip() for k in ("title", "year", "director")):
            raise ValueError("Missing field in dataset")
        key = row["title"].strip().casefold()
        if key in seen:
            raise ValueError(f"Duplicate title: {row['title']}")
        seen.add(key)
        if not row["year"].isdigit() or not 1900 <= int(row["year"]) <= 2100:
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
