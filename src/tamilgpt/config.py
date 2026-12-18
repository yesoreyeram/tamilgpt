"""Validated, serializable model and training configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    width: int = 128
    layers: int = 4
    heads: int = 4
    context: int = 128
    vocab: int = 259

    def __post_init__(self):
        if min(self.width, self.layers, self.heads, self.context) < 1:
            raise ValueError("Architecture dimensions must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.vocab != 259:
            raise ValueError("Byte vocabulary must have 259 tokens")


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 600
    seed: int = 42
    batch_size: int = 12
    learning_rate: float = 0.001
    threads: int = 2
    eval_interval: int = 50
    eval_limit: int = 128

    def __post_init__(self):
        if not 1 <= self.steps <= 1200:
            raise ValueError("steps must be between 1 and 1200")
        if min(self.batch_size, self.threads, self.eval_interval, self.eval_limit) < 1:
            raise ValueError("batch size, threads and eval interval must be positive")
        if not 0 < self.learning_rate < 1:
            raise ValueError("Invalid learning rate")
