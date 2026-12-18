# CineGPT Tiny — proposed first experiment

Status: experimental educational model. The workflow generates metrics and downloadable model weights; inspect the specific release and metrics to establish actual training status. This is a small, educational, randomly initialized decoder-only transformer with byte tokenization. Do not use for reliable cinema facts, high stakes decisions or general conversation.

Training: CPU-only PyTorch, AdamW, answer-token loss, seed 42, 600 update steps, 40 movie metadata records split 32/8 by movie. See README and metrics.json for limitations. The training source is licensed MIT; the project-owned generated weights are released under MIT; the seed facts are independently authored factual metadata, not a verified reference dataset. No pretrained weights or proprietary lyrics are used.
