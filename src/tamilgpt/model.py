"""A causal decoder with tied embeddings, initialized from scratch."""

import torch
from torch import nn
from torch.nn import functional as F

from tamilgpt.config import ModelConfig


class CineGPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(config.vocab, config.width)
        self.pos = nn.Embedding(config.context, config.width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                config.width, config.heads, 4 * config.width, dropout=0,
                batch_first=True, norm_first=True, activation="gelu",
            )
            for _ in range(config.layers)
        ])
        self.norm = nn.LayerNorm(config.width)
        self.register_buffer(
            "mask", torch.ones(config.context, config.context, dtype=torch.bool).triu(1),
            persistent=False,
        )
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        if not 1 <= n <= self.config.context:
            raise ValueError("Input exceeds model context")
        h = self.emb(x) + self.pos(torch.arange(n, device=x.device))
        for layer in self.layers:
            h = layer(h, src_mask=self.mask[:n, :n])
        return F.linear(self.norm(h), self.emb.weight)
