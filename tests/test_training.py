import json
from pathlib import Path

from tamilgpt.artifacts import sha256_file
from tamilgpt.config import ModelConfig, TrainingConfig
from tamilgpt.training import train


def test_end_to_end_cpu_train_evaluate_export(tmp_path):
    dataset = Path(__file__).resolve().parents[1] / "data.tsv"
    report = train(
        dataset, tmp_path, ModelConfig(width=16, layers=1, heads=2),
        TrainingConfig(steps=2, batch_size=2, threads=1),
    )
    assert report["history"][-1]["step"] == 2
    assert report["train_records"] == 32
    assert report["unseen_records"] == 8
    assert report["dataset_sha256"] == sha256_file(dataset)
    for name in ("seen_template", "unseen_template", "unseen_movie"):
        assert 0 <= report[name]["exact_match"] <= 1
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for name, digest in manifest.items():
        assert sha256_file(tmp_path / name) == digest
