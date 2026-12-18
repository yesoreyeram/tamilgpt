"""Greedy autoregressive generation."""

import torch

from tamilgpt.model import CineGPT
from tamilgpt.tokenizer import ByteTokenizer


@torch.no_grad()
def answer(model: CineGPT, question: str, tokenizer: ByteTokenizer, max_new: int = 40) -> str:
    if max_new < 1:
        raise ValueError("max_new must be positive")
    model.eval()
    ids = tokenizer.prompt(question)
    if len(ids) >= model.config.context:
        raise ValueError("Prompt exceeds context")
    out = []
    device = next(model.parameters()).device
    for _ in range(min(max_new, model.config.context-len(ids))):
        token = int(model(torch.tensor([ids], device=device))[0, -1].argmax())
        if token in (tokenizer.pad, tokenizer.eos, tokenizer.bos):
            break
        ids.append(token)
        out.append(token)
    return tokenizer.decode(out).strip()
