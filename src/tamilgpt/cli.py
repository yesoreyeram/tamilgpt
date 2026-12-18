"""Command-line interface to training and standalone inference."""

import argparse
from pathlib import Path

import torch

from tamilgpt.artifacts import load_model
from tamilgpt.config import ModelConfig, TrainingConfig
from tamilgpt.inference import answer
from tamilgpt.tokenizer import ByteTokenizer
from tamilgpt.training import train


def main():
    parser = argparse.ArgumentParser(description="TamilGPT experimental cinema language model")
    sub = parser.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--dataset", type=Path, default=Path("data.tsv"))
    tr.add_argument("--steps", type=int, default=600)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--output", type=Path, default=Path("output"))
    query = sub.add_parser("ask")
    query.add_argument("question")
    query.add_argument("--model", type=Path, default=Path("output/model.safetensors"))
    args = parser.parse_args()
    if args.command == "train":
        train(args.dataset, args.output, ModelConfig(), TrainingConfig(steps=args.steps, seed=args.seed))
    else:
        torch.set_num_threads(2)
        if args.model.name != "model.safetensors":
            parser.error("--model must point to model.safetensors with its sibling config.json")
        print(answer(load_model(args.model.parent), args.question, ByteTokenizer()))


if __name__ == "__main__":
    main()
