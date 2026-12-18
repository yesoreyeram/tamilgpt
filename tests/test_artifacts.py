import json

import torch

from tamilgpt.artifacts import load_model, save_model
from tamilgpt.config import ModelConfig
from tamilgpt.model import CineGPT
from tamilgpt.tokenizer import ByteTokenizer


def test_safetensors_roundtrip(tmp_path):
    """Regression: missing NumPy previously broke the real Safetensors export."""
    model = CineGPT(ModelConfig(width=16, layers=1, heads=2)).eval()
    save_model(model, tmp_path, ByteTokenizer())
    assert (tmp_path / "model.safetensors").stat().st_size > 0
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["format_version"] == 1
    restored = load_model(tmp_path)
    with torch.no_grad():
        probe = torch.tensor([[257, 12, 13]])
        torch.testing.assert_close(model(probe), restored(probe))
