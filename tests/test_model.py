import pytest
import torch

from tamilgpt.config import ModelConfig, TrainingConfig
from tamilgpt.model import CineGPT


def test_config_validation():
    with pytest.raises(ValueError):
        ModelConfig(width=7, heads=2)
    with pytest.raises(ValueError):
        TrainingConfig(steps=1201)


def test_model_shapes_and_causality():
    torch.manual_seed(7)
    cfg = ModelConfig(width=16, layers=1, heads=2, context=32)
    model = CineGPT(cfg).eval()
    first = torch.tensor([[257, 4, 5, 6]])
    second = torch.tensor([[257, 4, 99, 100]])
    with torch.no_grad():
        a, b = model(first), model(second)
    assert a.shape == (1, 4, 259)
    torch.testing.assert_close(a[:, :2], b[:, :2])


def test_weights_receive_gradients():
    model = CineGPT(ModelConfig(width=16, layers=1, heads=2, context=32))
    model(torch.tensor([[257, 0, 1]])).sum().backward()
    assert model.emb.weight.grad is not None
    assert torch.isfinite(model.emb.weight.grad).all()
