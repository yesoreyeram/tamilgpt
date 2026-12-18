"""Non-pickle model serialization and checksummed manifest."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from safetensors.torch import load_file, save_file

from tamilgpt.config import ModelConfig
from tamilgpt.model import CineGPT
from tamilgpt.tokenizer import ByteTokenizer


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model(model: CineGPT, output: Path, tokenizer: ByteTokenizer):
    output.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(weights, str(output / "model.safetensors"))
    write_json(output / "config.json", {
        "format_version": 1,
        "architecture": asdict(model.config),
        "parameters": sum(p.numel() for p in model.parameters()),
    })
    write_json(output / "tokenizer.json", tokenizer.metadata())


def load_model(output: Path) -> CineGPT:
    cfg = json.loads((output / "config.json").read_text(encoding="utf-8"))
    if cfg.get("format_version") == 1:
        architecture = cfg["architecture"]
    else:
        # Support the initial v0.1 flat config.
        architecture = {k: cfg[k] for k in ("width", "layers", "heads", "context", "vocab")}
    model = CineGPT(ModelConfig(**architecture))
    model.load_state_dict(load_file(str(output / "model.safetensors"), device="cpu"))
    return model.eval()


def write_manifest(output: Path):
    names = ["model.safetensors", "config.json", "tokenizer.json", "metrics.json"]
    write_json(output / "manifest.json", {name: sha256_file(output / name) for name in names})
