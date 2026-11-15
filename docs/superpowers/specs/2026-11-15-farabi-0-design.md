# Farabi-0 — Design

Date: 2026-11-15
Status: draft, awaiting approval

## Intent

Project Farabi is an open-source research project that takes the LLM apart and
recombines its parts to find what yields the most intelligence on consumer
hardware: one RTX 5070 laptop GPU with 8 GB of VRAM.

Farabi-0 is the first model. It starts from an open-weights donor model and is
then modified at the component level. It must be able to act as an agent: call
tools, and carry a task across several steps.

The work is carried out by Opus 5.5 agents orchestrated by Fable 5.2. Testing
that way of working is itself part of the purpose.

### The ultimate vision (owner's words, 2026-11-15)

"People being able to take the model itself and transform it to their own
infra." The 8 GB laptop is the first target, not the only one. Learning how a
model reaches the edge at the bare minimum is what makes that possible.

What this changes in the lab (orchestrator's reading):

- The product is the **method** as much as the model. Each win is recorded as
  a transformation someone else could re-run on their own model and hardware,
  not only as a set of weights.
- The hardware is an **input**, not a constant. Every result records the
  machine it was measured on (VRAM, system RAM, disk, GPU). The 8 GB limit is
  written as one profile, so a 4 GB or 16 GB profile can be added later
  without rewriting the lab.
- Findings are stated as trade-offs where possible ("this much VRAM buys this
  much capability at this precision"), because a curve transfers to other
  machines and a single number does not.
- Nothing in the lab may depend on a tool or format that only works on this
  one machine.

### The thesis (orchestrator's framing, to be tested, not assumed)

VRAM limits how many **parameters** a model can hold. It does not limit how much
**computation** the model does per token. A small model that fits in 8 GB can
spend more compute per token than its layer count suggests, if its parts are
arranged to allow it. The three directions the project owner named all attack
this same gap:

| Axis | What the owner said | What it means here |
|---|---|---|
| A. Attention operators | "finding different attention operators" | Replace or alter the attention inside existing blocks: cheaper, sharper, or longer-context per GB |
| B. Looping | "looping transformers together" | Reuse blocks more than once per token: more depth with no extra parameters |
| C. Probability readout | "optimizing how each probability is analyzed" | Change how the output distribution is read and acted on: decoding, layer contrast, confidence signals, constrained output for tool calls |

| D. Sparse activation | "a brain may activate 1-2% of its weights at any given time, and doesn't need to activate full cache or memory on startup" | Only the parts of the model a token needs are computed, and only the parts a task needs are loaded into VRAM. The rest stays on disk or in system RAM |

B and C connect: the output distribution's uncertainty can decide how many
loops a token deserves. That combination ("uncertainty-gated depth") is the
lead hypothesis. It may be wrong; the plan is built so that it fails cheaply.

Axis D widens the thesis. VRAM limits the parameters that are **active**, not
the parameters the model **has**. If activation is sparse and predictable, a
model larger than 8 GB can live on disk and page in only what each task uses.
The machine has 684 GB of disk against 8 GB of VRAM, so this is the largest
untapped ratio on the hardware. The first Axis D experiment is a measurement,
not a build: how sparse are the donor's activations already, and how
predictable is which part fires?

### Weight precision is part of the architecture (owner's decision)

Whether to quantize is not a packaging step at the end. It is a design choice
studied like any other. At a fixed 8 GB, precision trades directly against
size: raw BF16 weights hold the fewest parameters at full fidelity, FP8 holds
about twice as many, and 4-bit about four times as many. Which wins for agent
work, a smaller model held exactly or a larger one held coarsely, is an open
question the lab measures. So:

- No precision is the default anywhere in the lab. Every run names its own.
- Donor baselines are taken at every precision that fits.
- Raw FP8 weights on the GPU are a slated experiment. The loader for them is
  part of that experiment, since it is not an off-the-shelf path.
- Precision can differ by component (for example attention in BF16, MLPs
  coarser). That is an Axis D question: what must be held exactly, and what
  need not be.

## Two tracks

The owner asked for more than a base model: the project must also be able to
explore new architectures and new ways of "thinking". So the work runs on two
tracks that share one lab.

- **Track 1, Farabi-0 (the ladder).** Donor plus surgery, as described below.
  It has a finish line.
- **Track 2, Explorations.** Open-ended architecture research with no
  obligation to ship. It has two instruments:
  - a **micro-bench**: tiny models (roughly 10M to 50M parameters) trained
    from scratch in under an hour each, so a genuinely new block design,
    routing scheme, or memory mechanism can be compared with a plain
    transformer at equal parameters and equal training compute;
  - **donor dissection**: measurements on the donor (activation sparsity,
    which layers matter for which tokens, what can be skipped or paged).

Track 2 uses the same experiment cards, GPU queue and leaderboard. Its
findings graduate into Track 1 only by winning on the ladder. Track 2 never
blocks Farabi-0. A micro-bench result is evidence about tiny models; whether
it transfers to a multi-billion-parameter donor is a separate question each
time, and is labelled as such.

## Goals

1. A model, Farabi-0, that runs entirely on the 8 GB GPU and beats its own
   unmodified donor on a fixed agentic evaluation at equal VRAM.
2. A reusable lab: evaluation harness, experiment records, and a leaderboard,
   so every later Farabi experiment is comparable with every earlier one.
3. A written record of what was tried on each axis, including what failed.
4. A working multi-agent research workflow, with notes on how it behaved.

"Frontier lab level" is read as two things: the rigor of the method (baselines,
pre-stated metrics, independent re-runs), and the best capability reachable at
8 GB. It is **not** read as parity with cloud frontier models. That reading is
the orchestrator's; the owner can overrule it.

## Non-goals

- Pretraining a large model from scratch.
- Vision, audio, or other modalities.
- Publishing to GitHub or Hugging Face in this pass. (The GitHub connector is
  failing to authenticate, and publishing needs the owner's explicit go-ahead.)
- A polished chat product. The agent runtime is a minimal tool loop.

## Anti-goals (failure even if it "works")

- A result claimed without a donor baseline measured on the same harness.
- "It feels smarter" with no number behind it.
- A model that only fits in 8 GB with a context too short for agent work.
- Gains that come from the evaluation leaking into training data.
- An architecture change kept because it is interesting, not because it won.

## Constraints

Measured on the machine, 2026-11-15:

- GPU: RTX 5070 laptop, 8,151 MiB VRAM. One GPU, so GPU work is strictly
  one job at a time.
- System RAM visible to WSL2: 15 GB, 4 GB swap. This limits model loading and
  quantization. Raising the WSL memory limit is recommended but is the owner's
  machine setting to change.
- 24 CPU threads, 684 GB free disk.
- Python 3.14 system-wide, no PyTorch. The project pins its own environment
  (Python 3.12 via `uv`) rather than relying on 3.14 wheels existing.

Budget rules (orchestrator's calls):

- Farabi-0 at inference: peak VRAM at most 7.5 GB with at least 8k tokens of
  context. Speed is measured and reported; the floor is set after the donor
  baseline is known.
- No single GPU job over 6 hours without the owner's approval.
- No single download over 30 GB without the owner's approval.
- GPU time (owner's decision): 5 to 10 days of compute per month as a
  minimum, with room to go above. That is 120 to 240 GPU-hours a month.
- Split: 60% to Track 1 and 40% to Track 2 (owner's decision) until
  Farabi-0 is done.
- WSL memory (owner's decision: raise it to a level that leaves the laptop
  safe). The Windows host has 31.4 GB. Orchestrator's threshold: 22 GB for
  WSL plus 16 GB swap, leaving about 9 GB for Windows. The owner applies
  this; it needs a WSL restart.
- The Phase 2 checkpoint blocks: Phases 3 to 5 wait for the owner's yes on
  the donor and slate. After that the work runs without further approval
  unless a budget rule is hit.
- Donor size: up to about 4B parameters once WSL has 22 GB; about 3B until
  then.

## Approaches considered

1. **Inference-time surgery only.** Loop layers, change decoding, exit early,
   all with frozen weights. Each test takes minutes. Low ceiling: frozen
   weights were never trained to be looped or re-read.
2. **Retrain modified components end to end.** Highest ceiling. Does not fit:
   full backpropagation through a multi-billion-parameter model exceeds 8 GB.
3. **A staged ladder (chosen).** Three rungs, each funded only by a win on the
   rung below:
   - Rung 1: inference-only probes (minutes each, no training).
   - Rung 2: block-local training. Train one replacement block at a time to
     match the donor block's outputs. Only one block needs gradients, so it
     fits in 8 GB.
   - Rung 3: light adapters (LoRA) to heal the assembled model and tune it
     for tool use.

The ladder was chosen because it puts the cheapest falsification first and
keeps every step inside the VRAM limit. The owner handed over the "how"; this
is the orchestrator's pick.

## How the work is organised

### Roles

- **Fable 5.2 (orchestrator):** chooses the experiment slate, launches agent
  workflows, reads results, decides what advances. Owns the leaderboard.
- **Opus 5.5 agents:** scouts (read literature, no GPU), builders (write and
  test code), runners (execute one experiment), verifiers (independently
  re-run a claimed result). A verifier never checks its own work.

### The GPU queue

Agents work in parallel; the GPU cannot. Every GPU job goes through one
lock-based queue, so two agents can never load models at the same time and
run each other out of memory. Scouting and code-writing run in parallel;
measurement is serial.

### The experiment card

Every experiment is a small record written **before** it runs:
hypothesis, the change, the metric it should move, the size of movement that
counts as a win, and its GPU budget. The result is appended after. Cards live
in the repo; the leaderboard is generated from them.

### Phases

| Phase | What happens | GPU | Owner checkpoint |
|---|---|---|---|
| 0. Foundation | Repo, pinned environment, GPU queue, eval harness | smoke tests | — |
| 1. Scout | Parallel agents: one per axis (A, B, C, D), one for donor choice, one for agentic evals and tool-use data. Each returns ranked proposals with cost estimates and sources | none | — |
| 2. Slate | Orchestrator picks donor and experiment slate; donor baseline is measured | baseline | **Yes: slate and donor shown to owner** |
| 3. Probes | Rung 1 experiments, serial on GPU | minutes each | report only |
| 4. Surgery | Rung 2 and 3 for the winners | hours | only if a job exceeds the budget rules |
| 5. Assemble | Combine winners into Farabi-0 at the precision the experiments chose, wire the tool loop, full eval vs donor, independent verifier re-run | hours | — |
| 6. Report | What was tried, what won, what failed, how the workflow behaved | none | **Yes: results** |

The workflow is dynamic: what Phase 3 runs depends on what Phase 1 finds, and
what Phase 4 trains depends on what Phase 3 measures. Phases are not all
planned in detail up front.

### Donor choice

Decided in Phase 2 from the scout's findings, not in this document. Criteria:

- Permissive licence (Apache-2.0 or MIT preferred) so Farabi can be released.
- Small enough for block-local training in 8 GB: roughly 1.5B to 4B parameters.
- Native tool-calling support in its chat format.
- Standard, well-documented block structure so surgery is tractable.

### Evaluation

Built before any experiment, and frozen once the baseline is taken:

- **Tool calling:** does the model emit the right call with the right
  arguments (a held-out function-calling set).
- **Multi-step tasks:** a small local sandbox (files, calculator, Python,
  document search) with tasks that need several calls in sequence.
- **Reasoning:** a fixed subset of a standard reasoning benchmark, to catch
  surgery that helps tool format but damages thinking.
- **Cost:** peak VRAM, tokens per second, context length reached.

A held-out split is never used for training or for picking between variants.

### What Farabi-0 is compared against (orchestrator's calls)

Three baselines are measured on the same harness:

- **D-base:** the donor at the same weight precision and VRAM as Farabi-0.
- **D-tuned:** D-base plus the same tool-use adapter training Farabi-0 gets.
  This is the control that matters: an architectural change only counts as a
  win if it beats D-tuned. Beating D-base alone could be the tuning, not the
  architecture.
- **D-time:** D-tuned given the same wall-clock time per task as Farabi-0, and
  allowed to spend it on plain test-time tricks (several samples, pick the
  majority). Looping costs time; if the donor does as well by simply sampling
  more in that time, the looping has not earned its place.

Both results are reported: equal VRAM, and equal VRAM plus equal time.
Test-time sampling is a legitimate Axis C technique for Farabi-0, which is
exactly why D-time is allowed it too.

### Margins and sizes (orchestrator's calls)

- Tool-calling set: at least 1,000 held-out items. Multi-step sandbox: at
  least 200 tasks, 3 seeds each. Reasoning subset: at least 500 items.
- "Beats" means the paired-bootstrap 95% interval on the difference excludes
  zero. Noise-level differences are reported as ties.
- "Not materially worse" on reasoning means a drop of no more than 2 points.

### Training data (orchestrator's call, conservative; owner may overrule)

Only openly licensed datasets, and data generated locally by open-weight
models, are used for training. No text written by the Claude agents goes into
training data. This keeps an open release clean and removes one source of
evaluation leakage. The agents write code and analysis, not training examples.

## What "done" means for Farabi-0

- Runs on the 8 GB GPU within the budget rules.
- Beats the donor on the agentic evaluation, confirmed by a verifier agent's
  independent re-run, with the reasoning score not materially worse.
- At least one experiment from each of axes A, B, C and D has a completed card,
  whether it won or lost.
- If no modification beats the donor, that is reported as the result. The
  fallback deliverable is the donor with the tool-use tuning alone, labelled
  honestly as such.

## Known risks

- **Looping frozen blocks may simply degrade output.** Known from prior work
  on layer repetition to be hit-and-miss; this is why it is a Rung 1 probe
  before any training is spent on it.
- **Block-local training may not compose.** Blocks that each match the donor
  alone can drift when stacked. Rung 3 healing exists for this; it may not be
  enough.
- **15 GB of system RAM** may block loading or quantizing larger donors before
  VRAM does.
- **Small evals are noisy.** A few-point gain on a few hundred items can be
  chance. Wins need a stated margin and a re-run.
- **Agent cost.** Multi-agent phases use a large number of tokens. Each
  workflow is kept under ten agents.

## Left to the builder

- Exact libraries, repo layout, and the queue's implementation.
- Which specific benchmarks fill the evaluation slots (from the Phase 1 scout).
- The micro-bench's training corpus and its exact model sizes.
