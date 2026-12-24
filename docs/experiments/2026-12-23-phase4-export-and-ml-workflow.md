# Phase 4 export and ML-workflow proof

## Setup

The source is the cached `reports/phase3-qwen25-05b-bf16` package for `Qwen/Qwen2.5-0.5B-Instruct` (494,032,768 parameters). Its original provenance records `git_dirty: true` and has no `parity_passed` field; export preserves that uncertainty. The smoke card was committed before the run as `57f7597`.

The run used the RTX 5070 Laptop GPU (8,151 MiB total), PyTorch 2.15.0+cu134, bf16, greedy decoding, `--local-files-only`, and the pre-registered four-task dev screen. Bubblewrap task processes hid CUDA and ran CPU-only under `ml_bwrap`.

## Export retargeting

`farabi export` produced three temporary packages from the cached source: `16gb-consumer`, `80gb-h100`, and a CPU profile. Each graph validated against its target profile and `load_graph_package` loaded all 494,032,768 parameters on the available RTX laptop. The larger profile checks validate graph/package compatibility and loading on this laptop; no 16 GB or 80 GB device was available to test those hardware classes. Temporary packages and raw reports are under `/tmp/farabi-phase4-*` and are not repository deliverables.

## Bounded ML-workflow screen

Command: `uv run --locked --no-sync farabi eval --model Qwen/Qwen2.5-0.5B-Instruct --precision bf16 --suites ml_workflow --limit 4 --local-files-only --card experiments/phase4-ml-workflow-qwen25-05b/card.yaml --data-dir /tmp/farabi-phase4-eval --out /tmp/farabi-phase4-eval/report.json` (run outside the command sandbox for GPU access). The data directory contained `{"n_tasks":4,"seeds":[0]}`.

| Measure | Result |
|---|---:|
| Status | `ok` |
| Score | `0/4` (`0.0`) |
| `sandbox_profile` | `ml_bwrap` |
| Reserved peak VRAM | `1,040 MiB` |
| Idle-context telemetry | `0 MiB` reported; source unavailable under WSL |
| Conservative total (reserved + profile 550 MiB idle allowance) | `1,590 MiB` |
| Throughput | `64.77 tokens/s` |
| Wall time | `29.944 s` |
| Monotonic time | `29.944 s` |
| GPU time | `0.00832 h` |
| Kernel backends | `causal_conv1d=torch-fallback`, `flash_linear_attention=torch-fallback` |

All four task transcripts were retained in `/tmp/farabi-phase4-eval/report.transcripts.jsonl`; their IDs are `dev-0-000-data_hygiene`, `dev-0-001-train_debug`, `dev-0-002-exp_workflow`, and `dev-0-003-profile_opt`. The model completed the screen but solved none of these tasks. This is a bounded screen, not evidence of useful ML-workflow competence.

## Validation and limits

The full non-GPU suite passed after the Phase 4 implementation: 399 passed, 9 GPU tests deselected, with one Python `fork()` deprecation warning. Focused Task 5 tests passed (16 before the provenance follow-up and 10 after it). CUDA agent generation was not directly exercised by those unit tests; the Qwen GPU eval above exercised the existing HF generator and CPU sandbox suite.

The targeted offline cached-model GPU test also passed: `TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 uv run --locked --no-sync pytest tests/models/test_hf.py -k 'generates_and_reports_tokens' -q` — 1 passed, 1 deselected in 8.95s. The deselected test intentionally requests a nonexistent remote model.
