"""Minimal causal transformer: CPU training, no downloaded model weights."""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

PAD, BOS, EOS = 256, 257, 258
VOCAB = 259
CONTEXT = 128
TEMPLATES = {
    "director": ["Who directed {title}?", "Director of {title}?", "{title} was directed by whom?"],
    "year": ["When was {title} released?", "Release year of {title}?", "In what year was {title} released?"],
}


def encode(s):
    return list(s.encode("utf-8"))


def decode(ids):
    return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")


def read_data():
    with Path(__file__).with_name("data.tsv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def examples(rows, indices):
    return [(t.format(title=r["title"]), r[k])
            for r in rows for k, ts in TEMPLATES.items() for t in (ts[i] for i in indices)]


def batch(ex, randomizer, size):
    inputs, targets = [], []
    for q, a in randomizer.choices(ex, k=size):
        prompt = [BOS] + encode(q + "\nAnswer: ")
        seq = prompt + encode(a) + [EOS]
        if len(seq) > CONTEXT + 1:
            raise ValueError("Example too long")
        x, y = seq[:-1], seq[1:]
        y = [-100] * (len(prompt) - 1) + y[len(prompt) - 1:]
        # Last target for each answer is EOS; ignore padded positions.
        inputs.append(x)
        targets.append(y)
    length = max(map(len, inputs))
    return (torch.tensor([x + [PAD] * (length-len(x)) for x in inputs]),
            torch.tensor([y + [-100] * (length-len(y)) for y in targets]))


class CineGPT(nn.Module):
    def __init__(self, width=128, layers=4, heads=4):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, width)
        self.pos = nn.Embedding(CONTEXT, width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0,
                                       batch_first=True, norm_first=True, activation="gelu")
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(width)
        # Tied embeddings/output head.
        self.register_buffer("mask", torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1), persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        n = x.shape[1]
        h = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        for layer in self.layers:
            h = layer(h, src_mask=self.mask[:n, :n])
        return F.linear(self.norm(h), self.emb.weight)


@torch.no_grad()
def answer(model, q, max_new=40):
    model.eval()
    ids = [BOS] + encode(q + "\nAnswer: ")
    if len(ids) >= CONTEXT:
        raise ValueError("Prompt exceeds context")
    out = []
    for _ in range(min(max_new, CONTEXT-len(ids))):
        token = int(model(torch.tensor([ids]))[0, -1].argmax())
        if token in (PAD, EOS, BOS):
            break
        ids.append(token)
        out.append(token)
    return decode(out).strip()


def evaluate(model, ex):
    rows = [{"question":q, "expected":a, "predicted":answer(model,q)} for q,a in ex]
    norm = lambda s: re.sub(r"\s+", " ", s.strip().casefold())
    hits = sum(norm(r["expected"]) == norm(r["predicted"]) for r in rows)
    return {"exact_match": hits / len(rows), "correct": hits, "total": len(rows), "examples": rows}


def train(steps, output, seed):
    if not 1 <= steps <= 1200:
        raise ValueError("steps must be between 1 and 1200")
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = random.Random(seed)
    records = read_data()
    rng.shuffle(records)
    train_rows, unseen_rows = records[:-8], records[-8:]
    train_ex = examples(train_rows, [0, 1])
    val_ex = examples(train_rows, [2])
    unseen_ex = examples(unseen_rows, [2])
    model = CineGPT()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    for step in range(1, steps+1):
        model.train()
        x, y = batch(train_ex, rng, 12)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val_ex, random.Random(seed+1), 16)
                vl = F.cross_entropy(model(vx).reshape(-1,VOCAB), vy.reshape(-1), ignore_index=-100)
            item = {"step":step, "train_loss":float(loss), "validation_loss":float(vl)}
            history.append(item)
            print(json.dumps(item), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    # Tied head has no independently registered weight; save pure tensor data.
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()}, str(output/"model.safetensors"))
    config = {"width":128,"layers":4,"heads":4,"context":CONTEXT,"vocab":VOCAB,"seed":seed,"steps":steps,
              "parameters":sum(p.numel() for p in model.parameters())}
    (output/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    (output/"tokenizer.json").write_text(json.dumps({"type":"utf8-byte","pad":PAD,"bos":BOS,"eos":EOS},indent=2)+"\n")
    report = {"config":config,"history":history,"train_records":len(train_rows),"unseen_records":len(unseen_rows),
              "seen_template":evaluate(model,train_ex[:16]),
              "unseen_template":evaluate(model,val_ex),
              "unseen_movie":evaluate(model,unseen_ex)}
    (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:{x:v[x] for x in ("correct","total","exact_match")} for k,v in report.items() if k in ("seen_template","unseen_template","unseen_movie")}),flush=True)
    # Ensure the saved weights load into a fresh model, with identical logits.
    restored = CineGPT()
    restored.load_state_dict(load_file(str(output/"model.safetensors")))
    model.eval(); restored.eval()
    with torch.no_grad():
        probe = torch.tensor([[BOS, 65]])
        torch.testing.assert_close(model(probe), restored(probe))
    print("Saved-weight roundtrip verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--steps", type=int, default=600)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--output", type=Path, default=Path("output"))
    query = sub.add_parser("ask")
    query.add_argument("question")
    query.add_argument("--model", type=Path, default=Path("output/model.safetensors"))
    args = parser.parse_args()
    if args.command == "train":
        train(args.steps,args.output,args.seed)
    else:
        torch.set_num_threads(2)
        model = CineGPT()
        model.load_state_dict(load_file(str(args.model)))
        print(answer(model,args.question))
