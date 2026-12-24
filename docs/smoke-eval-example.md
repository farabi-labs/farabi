# Worked example: `farabi eval` on the smoke model

> Historical run. The meter reported allocated tensor memory. Generation inherited
> the model’s sampling settings. See the [source audit](experiments/2026-12-24-november-source-audit.md).

Run on this machine (RTX 5070 Laptop GPU, 8151 MiB) on 2026-11-15, from the repository root,
against the tiny fixtures in `tests/eval/fixtures/tiny/` (2 tool-calling items, 2 sandbox
tasks with 1 seed each, 2 reasoning items, all `dev`). It took about 23 s of wall-clock time.

```
uv run farabi eval --model Qwen/Qwen2.5-0.5B-Instruct --precision bf16 \
    --suites toolcall,sandbox,reasoning --split dev --data-dir tests/eval/fixtures/tiny
```

Printed report (stdout; exit code 0):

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
  "tokens_per_s": 48.4,
  "gpu_hours": 0.0052
}
```

stderr carries only the `transformers` weight-loading progress bar.

## Reading it

- These fixtures exercise the pipeline, not the model. Two items per suite cannot rank anything;
  the real sets (at least 1,000 tool-calling items, 200 sandbox tasks x 3 seeds, 500 reasoning
  items) go in `data/eval/`, the default `--data-dir`.
- The sandbox score of 0.0 is the 0.5B model failing the tasks, not the harness: in a separate
  probe on the same two tasks it called `search_docs` correctly on the lookup task and then gave
  a wrong final answer, and on the ledger task it described a plan without making a tool call,
  which the loop takes as its final answer.
- `tokens_per_s` is generated tokens divided by time spent inside `generate`, over all suites.
  `gpu_hours` is the wall-clock time the run held the GPU slot, model loading included.
- `--precision` has no default. The held-out split needs `--split heldout --final`; without
  `--final` the command exits 2 before loading the model, and every final run appends a line to
  `experiments/heldout_log.jsonl`.
