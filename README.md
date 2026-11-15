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

System requirement: `bubblewrap` (`bwrap` on PATH). The evaluation sandbox runs
model-written Python inside it; without it those tasks score as failed rather
than running unconfined. On Debian or Ubuntu: `sudo apt install bubblewrap`.

```bash
uv sync
uv run pytest              # everything, including GPU tests
uv run pytest -m "not gpu" # CPU-only tests
```

Environment as first built (2026-11-15): Python 3.12, PyTorch 2.15.0 with the
CUDA 13.4 wheel, transformers 5.23.0, bitsandbytes 0.50.2.

## Worked example

The smoke model on the tiny test fixtures (two dev items per suite, so the
means say only that the harness runs end to end, not how good the model is):

```bash
uv run farabi eval --model Qwen/Qwen2.5-0.5B-Instruct --precision bf16 \
  --suites toolcall,sandbox,reasoning --split dev --data-dir tests/eval/fixtures/tiny
```

Report, as printed on 2026-11-15 on the RTX 5070 laptop GPU:

```json
{
  "model": "Qwen/Qwen2.5-0.5B-Instruct@bf16",
  "split": "dev",
  "status": "ok",
  "notes": "",
  "suites": {
    "toolcall": {
      "n": 2,
      "mean": 1.0
    },
    "sandbox": {
      "n": 2,
      "mean": 0.0
    },
    "reasoning": {
      "n": 2,
      "mean": 1.0
    }
  },
  "peak_vram_mib": 1000.8,
  "tokens_per_s": 47.0,
  "gpu_hours": 0.0053
}
```

A held-out run (`--split heldout`) is refused unless `--final` is given, and
every held-out run is logged to `experiments/heldout_log.jsonl`. How to read
each field: `docs/smoke-eval-example.md`.

## Commands

```bash
uv run farabi eval --model <hf-id> --precision <bf16|8bit|4bit> --out reports/<name>.json
uv run farabi micro --data <text-file> --minutes 20 [--block baseline] [--loops 3]
uv run farabi leaderboard
```

`--precision` has no default: how weights are held on the GPU is a design
choice under study. `--out` saves per-item scores, which the paired bootstrap
needs to compare two runs. A run given `--card` records a `measured` result
and the hardware it ran on; win, tie or loss comes only from a comparison.

Smoke model for tests: see `docs/smoke-model.md`.
