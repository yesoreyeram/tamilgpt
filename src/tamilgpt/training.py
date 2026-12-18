"""Bounded, deterministic-seeded CPU training with explicit evaluation splits."""

import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from tamilgpt.artifacts import load_model, save_model, sha256_file, write_json, write_manifest
from tamilgpt.config import ModelConfig, TrainingConfig
from tamilgpt.data import collate, examples, fitting_examples, read_records, split_records
from tamilgpt.evaluation import evaluate
from tamilgpt.model import CineGPT
from tamilgpt.tokenizer import ByteTokenizer


def train(
    dataset: Path, output: Path, config: ModelConfig, settings: TrainingConfig,
) -> dict:
    torch.manual_seed(settings.seed)
    torch.set_num_threads(settings.threads)
    rng = random.Random(settings.seed)
    tokenizer = ByteTokenizer()
    records = read_records(dataset)
    train_rows, unseen_rows = split_records(records, settings.seed)
    raw_sets = [examples(train_rows, [0, 1]), examples(train_rows, [2]), examples(unseen_rows, [2])]
    train_ex, val_ex, unseen_ex = [
        fitting_examples(ex, tokenizer, config.context) for ex in raw_sets
    ]
    if not all((train_ex, val_ex, unseen_ex)):
        raise ValueError("At least one training and evaluation example is required in each split")
    eval_rng = random.Random(settings.seed + 1)
    def sample(ex):
        return eval_rng.sample(ex, min(len(ex), settings.eval_limit))
    seen_eval, val_eval, unseen_eval = sample(train_ex), sample(val_ex), sample(unseen_ex)

    model = CineGPT(config)
    opt = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    history = []
    for step in range(1, settings.steps+1):
        model.train()
        x, y = collate(rng.choices(train_ex, k=settings.batch_size), tokenizer, config.context)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, config.vocab), y.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % settings.eval_interval == 0 or step == settings.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = collate(val_eval, tokenizer, config.context)
                vl = F.cross_entropy(
                    model(vx).reshape(-1, config.vocab), vy.reshape(-1), ignore_index=-100,
                )
            item = {"step": step, "train_loss": float(loss), "validation_loss": float(vl)}
            history.append(item)
            print(json.dumps(item), flush=True)

    save_model(model, output, tokenizer)
    report = {
        "available_examples": {"train": len(train_ex), "unseen_template": len(val_ex), "unseen_movie": len(unseen_ex)},
        "skipped_oversize_examples": [len(raw) - len(filtered) for raw, filtered in zip(raw_sets, [train_ex, val_ex, unseen_ex])],
        "config": {**asdict(config), **asdict(settings),
                   "parameters": sum(p.numel() for p in model.parameters())},
        "dataset_sha256": sha256_file(dataset),
        "history": history,
        "train_records": len(train_rows),
        "unseen_records": len(unseen_rows),
        "train_titles": [r["title"] for r in train_rows],
        "unseen_titles": [r["title"] for r in unseen_rows],
        "seen_template": evaluate(model, seen_eval, tokenizer),
        "unseen_template": evaluate(model, val_eval, tokenizer),
        "unseen_movie": evaluate(model, unseen_eval, tokenizer),
    }
    write_json(output / "metrics.json", report)
    restored = load_model(output)
    model.eval()
    with torch.no_grad():
        probe = torch.tensor([[tokenizer.bos, 65]])
        torch.testing.assert_close(model(probe), restored(probe))
    write_manifest(output)
    print(json.dumps({k: {f: report[k][f] for f in ("correct", "total", "exact_match")}
                      for k in ("seen_template", "unseen_template", "unseen_movie")}), flush=True)
    print("Saved-weight roundtrip verified.", flush=True)
    return report
