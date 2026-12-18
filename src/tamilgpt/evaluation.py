"""Exact-match metrics with all individual predictions retained."""

import re

from tamilgpt.data import Example
from tamilgpt.inference import answer
from tamilgpt.model import CineGPT
from tamilgpt.tokenizer import ByteTokenizer


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().casefold())


def evaluate(model: CineGPT, ex: list[Example], tokenizer: ByteTokenizer) -> dict:
    if not ex:
        raise ValueError("Cannot evaluate an empty set")
    rows = [
        {"question": q, "expected": a, "predicted": answer(model, q, tokenizer)}
        for q, a in ex
    ]
    hits = sum(normalize(r["expected"]) == normalize(r["predicted"]) for r in rows)
    return {"exact_match": hits / len(rows), "correct": hits, "total": len(rows), "examples": rows}
