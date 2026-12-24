# November 15 source audit and result impact

## Scope

At `dff6162`, 1,872 lines across 20 tracked source files trace to nine of the eleven
November 15 commits with Claude co-author trailers. Counts include comments and blank lines.
The two documentation commits contribute no source lines. The review covered the surviving
lines and the current callers that determine how their results are used.

| Commit | Lines | Area |
|---|---:|---|
| de2f478 | 20 | Package and CLI |
| 1ffee50 | 129 | GPU queue, meter and hardware |
| 90f078d | 156 | Cards and leaderboard |
| 733c0b0 | 174 | Generators and JSON calls |
| 032af9e | 695 | Bootstrap, tool scoring and sandbox |
| d799a23 | 274 | Micro blocks and training |
| 356da5d | 247 | Evaluation, reasoning and reports |
| d4f6bcb | 34 | Meter, decoding and run failures |
| 9bb5f2f, a55d49c | 0 | Scout documents |
| 8b91131 | 143 | Formats and scoring |

To reproduce the inventory, select full hashes with
`git log dff6162 -i --grep='co-authored-by:.*claude' --format=%H`,
then count matching header hashes in `git blame --line-porcelain dff6162 -- FILE`
for each file in `git ls-tree -r --name-only dff6162 src`.

## Published measurements

| Result | What the evidence supports |
|---|---|
| [November Qwen smoke model](../smoke-model.md) | The reported 981, 648 and 503 MiB are historical allocated peaks. The three printed add calls still parse and 17 + 25 = 42. |
| [November Qwen smoke evaluation](../smoke-eval-example.md) | 1000.8 MiB also used allocated memory. Both smoke documents precede d4f6bcb. The pinned Qwen snapshot enables sampling by default. Treat the 2/2 tool, 0/2 sandbox, 2/2 reasoning, 48.4 tokens/s and 0.0052 GPU hours as historical observations under that configuration. The ledger and lookup failures described in the separate probe still fail. The original outputs are unavailable for full rescoring. |
| [MiniCPM5-2B bf16 historical baseline](../superpowers/specs/2026-12-21-farabi-modular-core-design.md) | The local JSON contains 152/200 tool calls, 167/200 sandbox and 183/200 reasoning. The published means 0.760, 0.835 and 0.915 match those sums. All three are exposed to scoring changes below. The local card lacks the screen prefix despite the 200-item limit on the file suites. Keep the historical, unverified designation. |
| [Phase 2 scratch](2026-12-22-phase2-scratch-smoke.md) and [Phase 3 transplant and distillation](2026-12-22-phase3-transplant-and-distill.md) | No affected result identified. These measurements use separate graph training and parity paths. No published result used a non-finite score, invalid micro budget, blank win verifier or bootstrap/guard verdict. |
| [Phase 4 Qwen screen](2026-12-23-phase4-export-and-ml-workflow.md) | The separate ML sandbox has its own startup checks. Reparsed all five saved turns across the four tasks from the original local transcript. Calls and malformed flags matched on every turn. The documented replay supports 0/4. |

The local MiniCPM probe also contains 6/12 tool calls, 11/12 sandbox and 12/12 reasoning.
Neither MiniCPM report includes raw outputs. No corrected mean can be recovered from binary
scores alone. A rerun would be a new measurement. The 200-task sandbox vector, grouped by
the documented five-family cycle, has 34 ledger, 37 lookup, 40 compute, 19 program and
37 fix passes out of 40 each. These are counts to review, not counts of wrong grades.

## Failure cases and changes

The regression cases in `tests/eval/test_november_audit.py` and `tests/cards/test_schema.py`
failed before the corresponding fixes.

- **Sandbox**. A missing or unusable interpreter now fails startup before model load.
  Each isolated invocation signals readiness before model code runs. Late launch failures
  and startup timeouts abort scoring. Model exceptions and post-start timeouts still return
  tool errors. An empty final turn cannot finish a task. The profile test now checks actual
  address-space and process limits and absence of ML packages. The old Git diff check
  could pass for any committed change.
- **Task checks**. Dev ledger 0 totals 952 + 131 + 345 + 816 + 129 = 2,373.
  A file containing multiple guesses fails. Lookup requires retrieval of the relevant
  documents. Dev compute 2 gives 212.7 × 60 / 521 = 24.4952015… and requires the rounded
  value 24.50. Fix tasks reject extra paths and incorrect filename lists.
- **Tool calls**. For gold choices {1, 2} and {1}, predictions 1 and 2 match by assigning
  2 to the first call. Matching can now revise earlier assignments. Duplicate arguments,
  truncated tags, non-finite JSON numbers and blank generations no longer get silent credit.
  Integer IDs above 2⁵³ remain distinct. Alternate JSON tags detected on the tokenizer
  now reach the parser.
- **Reasoning**. The versioned extractor handles signed answers, leading decimals and
  exponents. It compares decimal values exactly and rejects a fraction's denominator
  as a standalone answer. The guard accepts report means from 0 to 1. A drop from
  0.60 to 0.58 passes and 0.60 to 0.579 fails. Percentage callers must use
  `reasoning_guard_pct`. Invalid bootstrap values cannot turn into ties.
- **Run controls**. Sampling explicitly enables sampling and greedy decoding selects
  one beam. An unfinished thinking block yields no answer. Invalid limits, duplicate
  suites or seeds, missing registration and invalid generation timings fail visibly.
  A limited run is a prefix in dataset or task/seed order. It need not be representative.
- **Cards and training**. Non-finite budgets fail validation, non-finite scores cannot
  be recorded, and whitespace cannot verify a win. Micro training refuses invalid
  durations and unsupported device strings that bypassed the CUDA budget and lock.
