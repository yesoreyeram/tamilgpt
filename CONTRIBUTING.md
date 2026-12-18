# Contributing

Development happens on the `mvp` branch. Keep main changes behind reviewed PRs
and successful checks. Use small commits with descriptive messages.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python -m pip check
ruff check src tests cinegpt.py
pytest -q
```

Do not commit checkpoints, caches, credentials or real restricted data.
Use `tamilgpt train --steps 2 --output output/smoke` for a local CLI smoke.
The CI integration test executes a genuinely trained tiny model, writes real
Safetensors weights and verifies their roundtrip.

## Review checklist

- Keep functions cohesive; validate inputs and document configuration.
- Test failure paths and artifact load/save.
- Track dataset provenance and avoid train/test leakage.
- Report actual metrics, not claimed capabilities.
- Keep training on standard public CPU runners with fixed timeout and step cap.
- Update docs and model card when capabilities or formats change.
