# Farabi

A micro-lab for local frontier intelligence. Farabi takes the LLM apart and
recombines its parts to find what yields the most intelligence on one consumer
GPU: an RTX 5070 laptop card with 8 GB of VRAM.

Two tracks share one lab:

- **Farabi-0**: an open-weights donor model, modified at the component level
  (attention operators, looping blocks, probability readout, sparse
  activation) and tuned to act as an agent.
- **Explorations**: open-ended architecture research on a micro-bench of tiny
  models trained from scratch, plus measurements on the donor.

Every experiment is written down as a card before it runs, every GPU job goes
through one queue, and every claimed win is measured against a baseline on the
same harness.

Design: `docs/superpowers/specs/2026-11-15-farabi-0-design.md`

## Setup

```bash
uv sync
uv run pytest              # everything, including GPU tests
uv run pytest -m "not gpu" # CPU-only tests
```

Environment as first built (2026-11-15): Python 3.12, PyTorch 2.15.0 with the
CUDA 13.4 wheel, transformers 5.23.0, bitsandbytes 0.50.2.
