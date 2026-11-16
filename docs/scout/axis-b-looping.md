# Scout report: Axis B, looping

Date: 2026-11-15. Scout: Opus 5.5 (Task 10, Axis B). No code, no GPU, no installs.

**Bottom line.** You can loop the donor without training, and it is cheap to test, but the gains seen so far are small and come with conditions. Three conditions matter. The loop must be damped. It must cover a narrow band of layers in the middle of the network. The key/value cache must be handled correctly. On knowledge multiple-choice tasks the best published gains are 1 to 3 points. On tool calling the evidence is thin.

The strongest evidence against looping comes from a controlled study published two weeks ago. At 4B and 9B, a loop added after pretraining did not beat the same model trained the same way without the loop. On a released 8B model, looping also did not beat plain majority voting given the same time. The same paper names the one regime where looping a released model is worth paying for: when weight memory, not decoding time, is the binding constraint. Farabi is in that regime.

So the Axis B slate should start with a training-free probe and a cheap measurement of the donor, run it against the D-time control from the start, and fund training only if the probe wins.

How statements are labelled in this report:

- **[verified]**: I opened the source in this session, and the quote is in Sources.
- **[prior]**: my background knowledge.
- **[inference]**: my own reasoning.
- **unverified**: a claim I could not back with a quotable sentence.

The donor has not been chosen yet. Wherever a layer index is needed, I use Qwen3-4B (36 layers [verified, S3]) as the worked example, and give each rule as a fraction of depth so it carries over to any donor.

---

## 1. Ranked proposals

Proposals are ranked by expected value per GPU-hour. The suggested run order is cheapest falsification first: P6, then P1, then P3, P7 and P2, then P8, then P4. P5 runs on Track 2 in parallel.

### Throughput assumptions behind every estimate (unverified, to be measured)

- Prefill (scoring text in one pass) for a ~4B donor at 4-bit: about 2,000 tokens/s.
- Decode (generating one sequence): about 15 tokens/s.
- QLoRA training: about 1,500 tokens/s.

These are **unverified** guesses [prior/inference]. The only measured figure in the lab is 47 tokens/s decode for the 0.5B smoke model at bf16 (README). Task 11 Step 3 measures the donor's real throughput. Every estimate below should be rescaled once that number exists. If `farabi eval` batches generation, the eval costs fall several-fold.

Eval costs used throughout [inference]:

- Toolcall dev slice: 300 items × about 50 output tokens = 15k tokens, which is about 17 minutes at 15 tokens/s. With a loop, about 20 minutes, so **0.33 h**.
- Reasoning dev slice: 200 items × about 250 tokens = 50k tokens, which is about 56 minutes. With a loop, **about 1 h**.

### What the evals can detect (inference)

With a paired bootstrap, the 95% half-width on a difference is about 1.96 × sqrt(d/n), where d is the share of items on which the two systems disagree. At d = 0.10:

- 300-item dev slice: ±3.6 points.
- 1,000-item held-out toolcall set: ±2.0 points.
- 500-item reasoning set (at d = 0.15): ±3.4 points.

The published training-free gains are 1 to 3 points (S3, S4, S10). **A dev-split screen of 300 items cannot reliably see them.** The screen is for discarding configurations that do harm. Only the 1,000-item held-out run can confirm a win.

---

### P1. Damped training-free loop of a mid-depth window, with the right cache strategy

- **Hypothesis.** Re-running a contiguous window of about 4 layers centred at 0.43 to 0.71 of depth, as K = 2 or 3 damped sub-steps with cache=last, raises the frozen donor's toolcall accuracy without lowering reasoning by more than 2 points.
- **Rung:** probe.
- **Metric:** toolcall accuracy (primary); reasoning accuracy (guard); tokens/s (cost).
- **Evidence.**
  - Naive re-application usually hurts. The damped sub-step version improved Qwen3-4B-Instruct by +2.64 points on MMLU-Pro [verified, S3].
  - The best window centre for models above 1.7B lies at 0.43 to 0.71 of depth [verified, S3]. A second paper found 40 to 60% [verified, S4]. A third found an inverted U on Qwen3-8B: windows starting in the first seven of 36 layers destroy the model, windows starting at layers 8 to 16 help [verified, S10].
  - The cache strategy matters most. cache=none is catastrophic. "Last" is better for short structured output: MBPP +0.80 points against +0.20 for "first" [verified, S3]. A tool call is short structured output [inference].
- **Procedure.**
  1. Screen windows by calibrated perplexity on held-out text, using the No Free Loop method: temperature-scaled perplexity predicted benchmark order better than plain perplexity [verified, S10].
  2. Take the top 5 windows × 2 cache strategies to the toolcall dev slice.
  3. Take the top 2 to the reasoning dev slice.
  4. Run the D-time control (majority vote of 2 and 4 samples) at the same wall-clock time.
- **GPU-hours: about 11.**
  - Perplexity screen: window starts across 0.25 to 0.75 of 36 layers is about 19 starts × widths {2, 4, 6} × K {2, 3} = about 114 configurations. Each scores 100k tokens at about 2,000 tokens/s, about 50 s. Total 114 × 50 s ≈ **1.6 h**.
  - Toolcall dev: (5 × 2 + 1 baseline) × 0.33 h ≈ **3.6 h**.
  - Reasoning dev: 3 × 1 h ≈ **3 h**.
  - D-time majority vote: about **3 h**.
  - Total ≈ 11.2 h, run as four jobs, each under 6 h.
- **Why it fits in 8 GB.** No new weights. With the two-phase KV scheme, the cache holds exactly one entry per token per layer, the same shape as the unmodified model [verified, S3]. Peak VRAM equals the D-base peak plus one window's activations [inference].
- **What kills it.** Any one of these:
  - On the toolcall dev slice, no window × cache configuration beats D-base by at least the screen's resolution (about 3.6 points) and none ties it.
  - On the held-out confirmation, the paired-bootstrap interval includes zero.
  - Majority voting at equal time matches or beats it. This happened for Qwen3-1.7B and 8B on AIME and thinking-mode GSM8K [verified, S10].

### P6. Loopability and early-exit map of the donor

- **Hypothesis.** Three cheap per-layer statistics, measured in one pass over dev transcripts, predict where the donor tolerates repetition and where it can exit early. They are:
  - block influence: the cosine between a layer's input and output;
  - logit-lens agreement: the share of tokens whose top-1 at layer l equals the final top-1;
  - a per-window contraction ratio: ‖f(f(h)) − f(h)‖ / ‖f(h) − h‖.
- **Rung:** measure (Track 2, donor dissection).
- **Metric:**
  - Spearman correlation between the contraction ratio and P1's calibrated-perplexity ranking of windows.
  - The share of tool-call tokens already settled at 50%, 75% and 90% of depth.
- **Evidence.**
  - Middle layers are surprisingly uniform [verified, S5].
  - Second-half layers contribute much less than first-half layers [verified, S6].
  - Up to half of the layers can be pruned, with healing, at minimal loss [verified, S7].
  - The loop works only where the block contracts. Wide windows blow up, and Anderson acceleration, which assumes contraction, was the worst configuration [verified, S3].
  - The contraction ratio is my own construction [inference]. No source proposes it.
- **GPU-hours: about 1.**
  - Hidden-state pass: 300k tokens / 2,000 tokens/s ≈ 2.5 min.
  - 57 windows × 50k tokens at about 25 s each ≈ 24 min.
  - Skip-one-layer sweep: 36 × 25 s ≈ 15 min.
  - Plus model load. Total ≈ 0.8 to 1 h.
- **Why it fits in 8 GB.** It is inference only. Hidden states are streamed to disk per batch [inference].
- **What kills it.**
  - As a placement method: Spearman below 0.5 against P1's ranking. Then drop the contraction ratio and keep the perplexity screen.
  - As the early-exit branch: fewer than 30% of tool-call-span tokens settled at 75% of depth. Then early exit gets no card for this donor.

### P3. Uncertainty-gated looping (the B×C lead hypothesis)

- **Hypothesis.** Looping only the tokens the model is unsure of keeps most of P1's accuracy gain at a fraction of the decode cost. Unsure means:
  - high entropy read at the loop window's input through the logit lens, or
  - the token falls inside a tool-call span, as tracked by the Axis C grammar state.
  The gate should also beat a random gate at the same loop rate.
- **Rung:** probe.
- **Metric:** toolcall accuracy at matched average loop rate; tokens/s.
- **Evidence.**
  - For frozen backbones, refining only selected tokens with monotonic halting beat fixed one-step and two-step refinement while using fewer steps [verified, S15].
  - Simple post-hoc confidence readouts often match or beat learned halting gates [verified, S14].
  - On BFCL, adaptive stopping in Ouro matched or beat the best fixed depth with fewer iterations [verified, S12].
  - Looping only the first n decode tokens cost +4.6% wall-clock, against +21.6% for looping every decode step [verified, S3].
- **Arms (10).** Never; always (P1's best); entropy gate at 3 thresholds, looping 10%, 25% and 50% of tokens; random gate at the same 3 rates; tool-span gate; first-n = 32.
- **GPU-hours: about 6.5.** Toolcall dev 10 × 0.33 h ≈ 3.3 h. Reasoning dev for the best 2 arms plus the matched random arm, 3 × 1 h. Total ≈ 6.3 h.
- **Why it fits in 8 GB.** Same footprint as P1. The gate is a logit-lens projection of one hidden state per token [inference].
- **What kills it.**
  - P1 is killed (P3 inherits the loop).
  - At every matched rate, the entropy gate's paired difference against the random gate is not positive on the toolcall dev slice.

### P2. The loop-versus-bits curve at fixed VRAM (the transferable deliverable)

- **Hypothesis.** At a fixed VRAM budget, there is a range where holding a smaller or less-quantized model and spending the saved memory on loop compute beats holding a larger, more-quantized model without a loop.
- **Rung:** measure.
- **Metric:**
  - toolcall and reasoning accuracy against peak VRAM;
  - the same against tokens/s.
  Each cell's precision is named explicitly. No precision is a default.
- **Evidence.**
  - "Looping a released model is therefore only useful when weight memory, and not decoding time, is the limiting constraint" [verified, S10].
  - "A loop is therefore only useful under a fixed parameter budget" [verified, S10].
  - The design fixes precision as an architectural variable (spec, owner's decision).
- **Cells (6).** The donor D (about 4B) at 4-bit, with and without the loop. D at 8-bit, with and without. A smaller sibling (about 1.7B) at bf16, with and without, using its own loop window.
- **GPU-hours: about 10.**
  - Perplexity screen for the sibling's window: about 0.8 h.
  - D at 4-bit: 2 × (0.33 + 1) h ≈ 2.7 h.
  - D at 8-bit: about 2× slower [prior: bitsandbytes 8-bit matmul is slow], so 2 × 2.7 h ≈ 5.3 h.
  - Sibling at bf16: 2 × 0.7 h ≈ 1.4 h.
  - Total ≈ 10.2 h.
- **Why it fits in 8 GB.** Every cell is chosen to fit by construction. D bf16 (about 8 GB of weights alone) is excluded. That is weight-size arithmetic [inference].
- **What kills it.** At every VRAM point, the no-loop cell wins or ties. The curve is then still a publishable null.
- **Known risk.** Sub-1.7B Qwen3 and sub-3B Llama checkpoints "lack the mid-layer redundancy the loop relies on" [verified, S3], so the sibling's loop may fail. That would itself be a point on the curve.

### P7. Iso-FLOP skip-and-loop

- **Hypothesis.** Skipping s late, low-influence layers (chosen by P6) and spending the same FLOPs on looping P1's mid window keeps or raises toolcall accuracy at the baseline's cost. This removes the latency penalty that D-time punishes.
- **Rung:** probe.
- **Metric:** toolcall accuracy at equal FLOPs per token; tokens/s.
- **Evidence.**
  - Per-sample chains of skipped and repeated layers exist that are shorter and correct for over 75% of samples, and that fix over 60% of wrong ones. That was found by search, not a deployable rule [verified, S8].
  - A learned skip/loop program improved math accuracy "often while executing fewer layers" [verified, S9].
  - Deeper layers are partly redundant [verified, S6, S7].
- **Arms (5).** Baseline; skip 2 + loop window of 4 with K = 2 (FLOPs about equal to baseline); skip 4 + loop of 4; skip-only 2; skip-only 4. The skip-only arms isolate the skip effect.
- **GPU-hours: about 3.7.** 5 × 0.33 h toolcall + 2 × 1 h reasoning ≈ 3.7 h.
- **Why it fits in 8 GB.** Inference only. Footprint at or below D-base [inference].
- **What kills it.** Skip-and-loop is worse than baseline at equal FLOPs, or no better than skip-only.

### P8. A natively looped reference curve on the lab's own harness (Ouro)

- **Hypothesis.** A model pretrained with loops shows toolcall accuracy rising with loop count on the lab's harness. That gives the ceiling for what a loop could buy, against which P1, P3 and P4 are read.
- **Rung:** measure.
- **Metric:** toolcall and reasoning accuracy at recurrent steps 1, 2, 3 and 4.
- **Evidence.**
  - Ouro-1.4B and Ouro-2.6B are Apache-2.0 [verified, S17, S18].
  - Base-model accuracy peaks at the trained 4 steps and degrades when extrapolated to 5 to 8 [verified, S11].
  - After matched SFT, Ouro-2.6B scored 86.4 BFCL overall against 56.7 for Qwen3-4B. Qwen3-4B-Instruct scored 90.9 [verified, S12]. In that table the Qwen3 SFT baselines score 2.5 and 5.5 on the parallel categories, which suggests the SFT recipe, not the architecture, failed them [inference]. Read the 86.4 against 90.9, not against 56.7.
- **GPU-hours: about 10.** Ouro-1.4B at bf16, 4 depths × (0.25 + 0.75) h ≈ 4 h. Ouro-2.6B at 4-bit, 4 × 1.4 h ≈ 5.6 h.
- **Why it fits in 8 GB.** 1.4B at bf16 is about 2.8 GB of weights [inference]. During prefill each recurrent step needs its own KV cache (reusing it costs more than 10 points on GSM8K). During decode, last-step reuse cuts KV memory 4× at almost no cost [verified, S11]. At 8k context, prefill KV is about 4× a plain model's. That is an **unverified** fit for 2.6B and must be measured.
- **Blocker to check first.**
  - The model card says "Please use `transformers<4.56.0`" [verified, S17]. The lab pins transformers 5.23.
  - The card also credits a fix for transformers ≥ 4.56. Whether it runs on 5.23 is **unverified**.
  - If it needs a separate environment, that is a builder and owner decision, not mine.
- **What kills it.** On the lab's toolcall dev slice, steps 3 to 4 are not better than step 2. If so, the depth-helps-tool-calls claim does not reproduce on this harness, and P3 and P4 lose their motivation.

### P4. Train the loop in during tool-use tuning (looped LoRA against D-tuned)

- **Hypothesis.** If P1 wins, training P1's damped loop into the donor during the same tool-use LoRA run that produces D-tuned yields a model that beats D-tuned on the 1,000-item held-out toolcall set.
- **Rung:** adapter.
- **Metric:** held-out toolcall accuracy against D-tuned (paired bootstrap); reasoning drop of at most 2 points.
- **Evidence, which is mixed and mostly negative at 4B. Read it before funding.**
  - Against: at 4B and 9B, no post-training loop recipe changed accuracy significantly, and anchored recurrent depth lowered it [verified, S10]. Converting a training-free loop by light training left it within a point of its twin: "What the loop added is therefore largely what light training also gives" [verified, S10].
  - For: under matched SFT, looping helped compositional tool calls [verified, S12]. The retrofitted Llama-3.2-1B went from 21.4 to 32.9 BFCL overall [verified, S12]. But those retrofitted models are the ones from S13, which saw about 50B tokens of extra training [verified, S13]. Their non-looped SFT baseline did not [inference]. So that gain is confounded.
  - On BFCL, a searched loop led every control, but only the gap to a random structure was significant [verified, S10].
  - This proposal is the cheapest decisive test of whether agent tasks are the exception. The D-tuned twin is already paid for by the lab.
- **GPU-hours: about 11.** 20M tokens of open tool-use data / 1,500 tokens/s ≈ 3.7 h. The loop adds about w(K−1)/L = 4/36 ≈ 11%, so about 4.1 h per seed. Two seeds ≈ 8.2 h. Dev evals 2 × 1.4 h ≈ 2.8 h. Total ≈ 11 h. Each training job is under 6 h with a checkpoint.
- **Why it fits in 8 GB.** It is the same QLoRA footprint as D-tuned, plus one window's extra activations under gradient checkpointing. That the fit holds is **unverified** [prior]; measure it on the first steps.
- **What kills it.** The held-out toolcall difference against D-tuned has a paired-bootstrap interval that includes zero (S10 predicts this at 4B), or reasoning drops by more than 2 points.

### P5. Micro-bench: where looping wins at equal parameters and where it loses at equal FLOPs

- **Hypothesis.** On a byte-level corpus of locally generated multi-hop and arithmetic text, MicroLM(n_layers=4, loops=3) matches a 12-layer dense model at equal training FLOPs and beats a 4-layer dense model at equal parameters. On plain open text, it beats the 4-layer model but loses to the 12-layer one.
- **Rung:** micro (Track 2).
- **Metric:** val_loss, seed spread over 3 seeds.
- **Evidence.**
  - A k-layer model looped L times nearly matches a kL-layer model on synthetic reasoning [verified, S16].
  - At 113M parameters on open web text, a looped model beat the dense model of equal parameters (loss 3.289 against 3.308) but lost to the dense model of equal FLOPs (3.250) [verified, S10].
  - Input-injected recurrence was worst (3.389) [verified, S10].
- **Arms.** {dense 4-layer, loops=1}, {4-layer, loops=3}, {dense 12-layer, loops=1}, on 2 corpora with 3 seeds each, at equal minutes, so FLOPs are equal.
  - The trainer stops at max_steps or max_minutes, whichever comes first, so `--minutes` must be the binding limit (src/farabi/micro/train.py).
- **GPU-hours: about 6.** 3 arms × 2 corpora × 3 seeds = 18 runs × 20 min = 6.0 h.
- **Why it fits in 8 GB.** Models are 10M to 50M parameters.
- **What kills it.** On the synthetic corpus, loops=3 is not better than 4-layer dense by more than the seed spread. The micro-bench then cannot see looping, and further micro work on halting or damping has no footing at this scale.
- **Caveat.** val_loss over all bytes dilutes the answer bytes, so the effect may be hidden by the measurement [inference]. See Open questions.

### Summary table

| Rank | Proposal | Rung | GPU-h | Depends on |
|---|---|---|---|---|
| 1 | P1 damped training-free mid-window loop | probe | 11 | donor baseline |
| 2 | P6 loopability and early-exit map | measure | 1 | donor |
| 3 | P3 uncertainty-gated looping | probe | 6.5 | P1, Axis C entropy readout |
| 4 | P2 loop-versus-bits curve | measure | 10 | P1 |
| 5 | P7 iso-FLOP skip-and-loop | probe | 3.7 | P1, P6 |
| 6 | P8 Ouro native-loop reference | measure | 10 | transformers compatibility |
| 7 | P4 looped LoRA against D-tuned | adapter | 11 | P1 win, tool-use data |
| 8 | P5 micro equal-params against equal-FLOPs | micro | 6 | synthetic corpus |

Total is about 59 GPU-hours: about 52 on Track 1 and about 7 on Track 2 (P5, P6). That fits inside one month's floor of 120 GPU-hours [arithmetic].

---

## 2. Sources

Every quote below is copied from the page as fetched in this session. For arXiv abstracts I used the arXiv API's verbatim abstract. For body text I used the arXiv HTML rendering with tags stripped. Where the HTML rendered a symbol as math, the symbol is missing in my copy, so I avoided those sentences or say so.

**S1.** https://arxiv.org/abs/2502.05171. Geiping et al., recurrent depth (Huginn-3.5B).
> "We scale a proof-of-concept model to 3.5 billion parameters and 800 billion tokens."

Supports the claim that native recurrent-depth models need pretraining at a scale far beyond this budget (P4 context; Tried and failed).

**S2.** https://arxiv.org/abs/2510.25741. Ouro abstract.
> "Ouro 1.4B and 2.6B models enjoy superior performance that match the results of up to 12B SOTA LLMs across a wide range of benchmarks."

Supports P8 (a native looped reference exists at a size that fits).

**S3.** https://arxiv.org/abs/2605.23872 (body text from https://arxiv.org/html/2605.23872v1). Training-Free Looped Transformers. Supports P1, P2, P3, P6, and Tried and failed.

- > "We show that naive block reapplication usually degrades performance, highlighting the importance of the loop application strategy."

  Supports P1 (damping is required).
- > "Across seven dense, sparse MoE, and MLA+MoE model families, our method improves Qwen3-4B-Instruct by +2.64 pp on MMLU-Pro, Qwen3-30B-A3B-Instruct by +1.14 pp on CommonsenseQA, and Moonlight-16B-A3B-Instruct by +1.20 pp on OpenBookQA."

  Supports P1 (effect size).
- > "For models larger than 1.7B, the optimum lies in the upper half (0.43–0.71, mode 0.50); for sub-1B models, it shifts earlier (0.25–0.56)."

  Supports P1 and P6 (where to loop).
- Figure 6 legend: "Qwen3-4B (36)".

  Supports the 36-layer worked example.
- > "cache=first (pre-loop hidden state) and cache=last (post-loop hidden state) both work; first dominates for long CoT and last for short structured output."

  Supports P1.
- Table 20 row: "MBPP 3-shot pass@1 [ 3 ] +0.20 +0.80 -23.40" (columns cache=first, cache=last, cache=none).

  Supports P1 (structured output prefers last; none collapses).
- > "(i) bypass mode—loop only during prefill, no decode loop—imposes no wall-clock cost."

  Table 15 rows: "first_n , 203 +4.6% full 236 +21.6%".

  Supports P1 and P3 (cost of decode looping).
- > "In particular, applying the entire model twice is not a meaningful operation under training-free patching."

  Supports Tried and failed.
- > "Sub-scale models below 1.7B for Qwen3 and 3B for Llama lack the mid-layer redundancy the loop relies on."

  Supports P2 (risk) and Tried and failed.
- > "The 16-task suite is not a robust target for sub-1pp claims; small per-task MMLU subjects (100–300 examples) drive false signal."

  Supports P1 (dev-split overfitting risk).
- > "The wrapper does not degrade language modeling fluency; in fact, it slightly improves perplexity on the dense Qwen3 backbones."

  Supports P1 (perplexity is not the failure mode).
- > "Layer-mode tolerates only mild Runge–Kutta; iterating individual layers more than twice produces strongly out-of-distribution per-layer states."

  Supports Tried and failed.
- > "In both block-mode and layer-mode, Heun, midpoint, and RK4 lose to damped Euler."

  > "For completeness, Anderson on Qwen3-1.7B-Base [12--15] drops 16-task macro by -18.06 pp."

  Supports Tried and failed and P6 (contraction).
- > "Approximately 20,000 NVIDIA H100 HBM3-80GB GPU hours were used for the experiments."

  Supports the open question on search cost (we must search far less).

**S4.** https://arxiv.org/abs/2602.14759 (body text from https://arxiv.org/html/2602.14759v2). Inner loop inference.

- > "Across multiple benchmarks, inner looping yields modest but consistent accuracy improvements."

  Supports P1.
- > "For other models, the selected intervals consistently fall within comparable relative depths, roughly 40–60% of the network, matching the stage-wise inference dynamics reported in [ lad2024the ] ."

  Supports P1 and P6.
- > "All looped configurations perform worse than the baseline accuracy, with some settings collapsing to near-chance performance."

  This is about naive looping of Gemma2-2B. Supports Tried and failed.

**S5.** https://arxiv.org/abs/2407.09298. Transformer Layers as Painters.
> "We present a series of empirical studies on frozen models that show that the lower and final layers of pretrained transformers differ from middle layers, but that middle layers have a surprising amount of uniformity."

Supports P1 and P6 (the middle tolerates reuse; the ends do not).

**S6.** https://arxiv.org/abs/2505.13898. Do Language Models Use Their Depth Efficiently?
> "First, comparing the output of the sublayers to the residual stream reveals that layers in the second half contribute much less than those in the first half, with a clear phase transition between the two halves."

Supports P6 and P7.

**S7.** https://arxiv.org/abs/2403.17887. The Unreasonable Ineffectiveness of the Deeper Layers.
> "Surprisingly, with this method we find minimal degradation of performance until after a large fraction (up to half) of the layers are removed for some common open-weight models."

Supports P6 and P7. Note that this result uses healing by fine-tuning.

**S8.** https://arxiv.org/abs/2507.07996. Skip a Layer or Loop it? (CoLa).
> "(1) For >75% of samples with correct predictions by the original LLM, we can find shorter CoLa, suggesting a large space for improving inference efficiency; (2) For >60% of samples with originally incorrect predictions, we can identify CoLa achieving correct predictions, suggesting a large space of performance enhancement."

Supports P7. These chains come from a per-sample oracle search, which is an upper bound, not a method [inference].

**S9.** https://arxiv.org/abs/2606.06574. PoLar.
> "Experiments on mathematical reasoning benchmarks demonstrate that PoLar consistently improves accuracy over standard inference and prior dynamic-depth methods, often while executing fewer layers, and that these gains persist under out-of-distribution evaluation."

Supports P7.

**S10.** https://arxiv.org/abs/2610.42030 (body text from https://arxiv.org/html/2610.42030v1). There Is No Free Loop (Microsoft, 2026-10-30). Supports P1, P2, P4, P5, and Tried and failed. **This is the most important negative source for this axis.**

- > "Across Qwen3 and Qwen3.5 models from 0.8B to 9B parameters, only the looped 0.8B model beats both baselines. At 4B and 9B, the looped model does not beat the first baseline, i.e. the same model trained without the loop."

  Supports P4 (expected null) and Tried and failed.
- > "Windows starting in the first seven layers destroy the model, windows starting at layers 8–16 help, and deeper ones are neutral or harmful."

  Qwen3-8B. Supports P1 and P6.
- > "Undamped repetition of the same seven layers cuts accuracy sharply (MATH-500 54.0% vs 76.3%), so damping, not repetition, makes reuse of these layers safe."

  Supports P1 and Tried and failed.
- > "Without training, S-noattn beats the unmodified model on all three benchmarks (GSM8K 92.0% vs 88.7%)."

  Supports P1. It conflicts with another sentence in the same paper: "The training-free loop in Qwen3-8B brings no significant gain on GSM8K or MATH-500, and training the same loop into the model does not help either (Appendix D.3 )." Both sentences are there. I report the conflict rather than resolve it.
- > "On Qwen3-8B, the best calibrated configuration significantly improves GSM8K and MMLU-Pro at an estimated 1.74 decoding slowdown."

  The multiplication sign is lost in rendering. Supports P1 (cost).
- > "On AIME 2024 and thinking-mode GSM8K, looping and self-consistency (a majority vote over 2 or 4 samples) do not differ significantly (Table 11 )."

  Supports P1 (the D-time kill).
- > "Looping a released model is therefore only useful when weight memory, and not decoding time, is the limiting constraint."

  > "A loop is therefore only useful under a fixed parameter budget, for example for an on-device model or with a limited training budget."

  Supports P2.
- > "What the loop added is therefore largely what light training also gives."

  > "On two benchmarks never used for selection, tool calling on the Berkeley Function Calling Leaderboard (BFCL v3) [ 52 ] and BIG-Bench Hard (BBH) [ 53 ] , it leads every control, but only the gap to the random structure is significant (Figure 6 , right)."

  Supports P4.
- > "At 4B and 9B, none of the three post-training recipes changes accuracy significantly, and ARD even lowers it (§ 4.4 )."

  > "After post-training, ARD lowers accuracy by nine points, and accuracy falls further with every extra pass."

  Supports Tried and failed.
- Excerpt: "The looped 0.8B model scores 48.3% against 44.2% for its twin".

  Supports P2 (small models gain).
- Table 6 rows, verbatim:
  > "Dense, FLOP-matched to looped pretraining 1.83 1.22 1.00 3.250 … Looped during pretraining 1.50 1.22 1.22 3.289 … Dense, pretrained without loop 1.50 1.00 1.00 3.308 … Input-injected recurrence, test depth 1.50 1.47 1.71 3.389"

  The ellipses mark where I cut the other columns. Supports P5.
- > "Converting an existing model into a looped one also works, but every successful conversion so far spends tens of billions of tokens on learning the loop (Table 1 )."

  Supports Tried and failed (cost) and P4.
- > "Placement stops mattering after conversion."

  Supports P4.

**S11.** https://arxiv.org/abs/2510.25741 (body text from https://arxiv.org/html/2510.25741v3; v6 has no HTML). Ouro paper.

- > "Steps 5-8 represent extrapolation, as the model was trained with a maximum of 4 steps."

  Table 10 row for step 4, then step 8: "4 60.92 83.96 75.43 74.29 67.45 72.30" … "8 58.19 82.07 73.55 71.60 64.49 69.30".

  Supports P8 and Tried and failed (no extrapolation).
- > "Our initial experiments with 8 recurrent steps in Stage 1a (Stable Training I) led to loss spikes and gradient oscillations."

  Supports Tried and failed.
- > "Attempting to reuse KV caches during prefilling leads to performance degradation (>10 points on GSM8K)."

  > "Reusing only the first step’s cache results in a catastrophic performance collapse (e.g., 18.73 on GSM8K, down from 78.92), indicating that the initial representations are insufficient for subsequent decoding steps."

  > "In contrast, both the last-step and averaged reuse strategies achieve nearly identical performance (within 0.3 points on GSM8K) to the full cache baseline, while successfully reducing memory requirements by 4×."

  Supports P1 (prefer last), P8 (memory), and Tried and failed.

**S12.** https://arxiv.org/abs/2608.18171 (body text from https://arxiv.org/html/2608.18171v1). Looped Language Models Improve Compositional Tool Calling.

- > "In controlled experiments, recurrent computation generally benefits compositional and dependency-aware tool use, while providing smaller and more model-dependent gains on isolated API invocation."

  Supports P4 and P8.
- Table 1 rows, verbatim:
  > "Ouro-2.6B Base 80.5 75.5 2.0 1.0 47.9 SFT 92.3 88.0 83.0 76.5 86.4"

  > "Qwen3-4B Base 72.0 57.5 1.0 0.5 40.6 SFT 94.3 87.0 2.5 5.5 56.7 Instruct 93.0 92.5 87.5 88.5 90.9"

  > "Llama-3.2-1B SFT 29.8 28.5 14.0 5.0 21.4 Looped SFT 43.5 40.5 31.0 6.0 32.9"

  > "OLMo-2-1B SFT 59.2 50.0 14.5 12.5 39.1 Looped SFT 55.0 58.0 26.5 14.5 41.8"

  Supports P4 and P8.
- > "On BFCL, adaptive stopping matches or slightly exceeds the best fixed-depth operating point while executing fewer recurrent iterations on average."

  Supports P3.
- > "In contrast to Ouro, the retrofitted model does not learn an adaptive halting policy."

  > "Finally, all three benchmarks are static, single-turn evaluations."

  Supports P4 (limits) and the open questions.
- > "The experiments were run on an NVIDIA A100 80GB GPU."

  Supports the cost context.

**S13.** https://arxiv.org/abs/2511.07384 (body text from https://arxiv.org/html/2511.07384v1). Retrofitted recurrence.

- > "In our experiments, on mathematics, we observe that converting pretrained models to recurrent ones results in better performance at a given compute budget than simply post-training the original non-recurrent language model."

  Supports the training-path context.
- > "We take early layers to form the prelude and later layers to form the recurrent block and coda , removing the layers in between."

  Supports P6 (which layers to keep).
- > "Note, the AdamW line ends early as the loss spikes and becomes NaN ."

  > "We see that under single phase training, when we directly train on the mix of all three datasets, the final recurrent model is worse than the non-recurrent model."

  Supports Tried and failed.

**S14.** https://arxiv.org/abs/2607.20519. Adaptive Depth in Looped Transformers.
> "We find that fixed-prior depth supervision, which shapes the trajectory without an input-dependent halting policy, produces difficulty-aware trajectories whose intermediate states expose useful stopping signals, and that simple post-hoc confidence readouts often match or outperform learned linear and MLP gates."

Supports P3 and Tried and failed (learned gates).

**S15.** https://arxiv.org/abs/2607.08775. HALO.
> "Internal analysis further shows that HALO reaches nearly the same token-accuracy level as fixed-2 while using fewer average applied refine steps than fixed-1 and far fewer than fixed-2."

Supports P3.

**S16.** https://arxiv.org/abs/2502.17416. Reasoning with Latent Thoughts.
> "Firstly, we show that for many synthetic reasoning problems like addition, $p$-hop induction, and math problems, a $k$-layer transformer looped $L$ times nearly matches the performance of a $kL$-layer non-looped model, and is significantly better than a $k$-layer model."

Supports P5.

**S17.** https://huggingface.co/ByteDance/Ouro-1.4B. Model card.

- > "This model is licensed under Apache-2.0. See the LICENSE file for details."
- > "Please use `transformers<4.56.0` to avoid compatibility issues."
- The card credits a fix that "resolved a critical compatibility issue with transformers>=4.56.0."
- > "vLLM does not currently support the adaptive exit feature due to its inference optimization characteristics."

Supports P8 (licence and blocker).

**S18.** https://huggingface.co/ByteDance/Ouro-2.6B. Model card.
> "This model is licensed under Apache-2.0. See the LICENSE file for details."

Supports P8.

**S19.** https://arxiv.org/abs/2607.16051. Loopie.
> "Looped Transformers have long faced a challenge: given an N-fold pre-training compute, increasing the parameter count by a factor of N usually outperforms looping N times."

Supports Tried and failed.

**S20.** https://arxiv.org/abs/2604.12946. Parcae.
> "While promising, existing recipes for training looped architectures can be unstable, suffering from residual explosion and loss spikes."

Supports Tried and failed and P5 (stability work for the micro-bench).

**S21.** https://arxiv.org/abs/2604.07822. Loop, Think, & Generalize.
> "We further study how training strategies affect extrapolation, providing guidance on training recurrent-depth transformers, and identify a key limitation, overthinking, where excessive recurrence degrades predictions and limits generalization to very deep compositions."

Supports Tried and failed.

**S22.** https://arxiv.org/abs/2608.13987. Nanbeige4.2-3B on Apple Silicon.

- > "Furthermore, we show that fixing these bugs is still not sufficient for agentic tasks, due to the LT's layer-reuse strategy (which effectively doubles peak attention memory) used to achieve parameter efficiency."
- > "On a subset of MCPMark, the debugged model completes up to 30\% of real agentic tasks (up from the original's 0\%), while, on BFCL, it is near-perfect at single tool calls (yet fails the majority of multi-tool tests)."

Supports Tried and failed and P8 (memory risk).

**S23.** https://arxiv.org/abs/2609.16665. Right Direction, Wrong Step.
> "A fixed quarter step produces positive gains in reference utility for 72.2--83.2% of selected failures across four settings."

Supports P1 (why damping works).

**S24.** https://arxiv.org/abs/2404.16710. LayerSkip.
> "First, during training we apply layer dropout, with low dropout rates for earlier layers and higher dropout rates for later layers, and an early exit loss where all transformer layers share the same exit."

Supports the decision not to propose trained early exit. It needs training the donor end to end, which exceeds 8 GB [inference, from the spec's Approach 2].

**S25.** https://arxiv.org/abs/2410.06916. SWIFT.
> "SWIFT does not require auxiliary models or additional training, making it a plug-and-play solution for accelerating LLM inference across diverse input data streams."

Supports P7 (training-free layer skipping is viable).

**S26.** https://arxiv.org/abs/2603.08391. Adaptive Loops and Memory.
> "We find that looping primarily benefits mathematical reasoning, while memory banks help recover performance on commonsense tasks compared to parameter and FLOP matched models."

Supports Tried and failed (looping does not add knowledge) and P2.

**S27.** https://arxiv.org/abs/2410.20672. Relaxed Recursive Transformers.
> "We further improve performance by introducing Relaxed Recursive Transformers that add flexibility to the layer tying constraint via depth-wise low-rank adaptation (LoRA) modules, yet still preserve the compactness of the overall model."

Supports the context for P4. The "extensive uptraining" these need is described in S10.

**S28.** https://arxiv.org/abs/2207.07061. CALM.
> "Early exit decoding involves several challenges that we address here, such as: (1) what confidence measure to use; (2) connecting sequence-level constraints to local per-token exit decisions; and (3) attending back to missing hidden representations due to early exits in previous tokens."

Supports P3 and P6 (the KV problem for skipped tokens is known).

---

## 3. Tried and failed

**Training-free looping of a frozen model**

- **Naive re-application.** Repeating a frozen window without damping hurts almost everywhere.
  - Gemma2-2B: every naive configuration was below baseline on WinoGrande, some near chance (S4).
  - Qwen3-8B: undamped repetition of seven layers dropped MATH-500 from 76.3% to 54.0% (S10).
  - Chen et al.: "naive block reapplication usually degrades performance" (S3).
- **Wrong place or too wide.**
  - Windows that start early destroy Qwen3-8B (S10).
  - Widening past about 4 layers degrades monotonically, and looping the whole network twice collapses (S3).
- **Fancier integrators.** RK4, Heun and midpoint lose to damped Euler. Anderson acceleration lost 18 points. Iterating single layers more than twice is out of distribution (S3).
- **Cache mishandling.**
  - Writing no KV for the loop region collapses generation: MBPP −23.4 points (S3).
  - In Ouro, reusing the first step's cache drops GSM8K from 78.92 to 18.73. Sharing caches during prefill costs more than 10 points (S11).
- **Small, distilled checkpoints.** Below 1.7B for Qwen3 and below 3B for Llama, the mid-layer redundancy is missing, and knowledge multiple-choice tasks go negative (S3).
- **Overfitting the window search.** Two windows that won on a 16-task screen lost 1.0 to 1.4 points on held-out MMLU (S3). This is the most direct warning for the lab's dev split.
- **Cost against majority voting.** On a released Qwen3-8B, looping and majority voting at equal time did not differ significantly on AIME and thinking-mode GSM8K. On MATH-500, majority voting added four to five points where looping added under one (S10).
- **Inconsistent results.** Gains at 1.7B and 14B were small and mostly not significant. 32B gained 0.4 to 1.7 points at 2.9× the evaluation time (S10). Note also the internal inconsistency in S10 about whether the Qwen3-8B training-free gain on GSM8K is significant.

**Training a loop into a pretrained model**

- **Post-training loops at 4B and 9B** did not beat an identically trained twin, across three recipes (S10).
- **Anchored recurrent depth** lowered accuracy by nine points after post-training (S10).
- **Light conversion of a training-free loop** shrank its gain to within one point of the twin (S10).
- **Cost.** Successful conversions spend tens of billions of tokens (S10). Retrofitting used about 50B tokens on multi-node MI300A (S13). At about 1,500 tokens/s **(unverified)**, 50B tokens would be about 9,000 GPU-hours [inference]. That is out of budget by roughly 40×.
- **Retrofitting pitfalls.** AdamW diverged to NaN; Muon fixed it. Single-phase training left the recurrent model worse than the non-recurrent one until a healing phase was added (S13).

**Learned loops from scratch and at scale**

- **At equal training FLOPs**, a 113M looped model reached higher loss than a dense model. Input-injected recurrence was worst (S10).
- **Loopie** states that N× parameters usually beats N× looping at equal pretraining compute (S19). (They claim to fix this with MoE; I did not verify their fix.)
- **Instability.** Training is unstable without care: Ouro hit loss spikes at 8 steps and fell back to 4 (S11), and Parcae documents residual explosion (S20).
- **No extrapolation.** Ouro degrades past its trained depth (S11). Recurrent-depth models "overthink" (S21).

**Halting and gating**

- **Learned gates.** Jointly trained halting gates distort the trajectory. Post-hoc confidence readouts often match them (S14). This argues against spending training on a learned gate before trying entropy.

**Agent use**

- **A shipped looped agent model**, Nanbeige4.2-3B, doubled peak attention memory, needed five bug fixes to run in transformers, and failed most multi-tool BFCL tests (S22).
- **Static benchmarks only.** The one controlled tool-calling study is static and single-turn (S12). There is no published multi-turn agent result for looping that I could find.

---

## 4. Top pick and its weakest point

**Top pick: P1, a damped training-free loop of a mid-depth window, with cache=last for tool calls.**

It is the cheapest test that touches the lab's goal metric directly. It needs no weights and no data, so it raises no licence questions. It runs in minutes per configuration. It produces a method ("loop the contracting window at 0.43 to 0.71 of depth, damped, cache=last") that anyone can re-run on their own model. It also gates P2, P3, P4 and P7. Run P6 alongside it for 1 GPU-hour, so the window screen has an independent check.

**Weakest point.** The evidence that training-free looping moves *generated* answers, as opposed to multiple-choice log-likelihoods, is thin, and on agent tasks it is almost absent.

- Chen et al.'s headline gains are on knowledge multiple-choice scored in prefill (S3).
- Their one structured-generation result is MBPP at +0.8 points.
- The only controlled study of released models found the gains unreliable across sizes and no better than majority voting at equal time (S10).
- The expected effect, 1 to 3 points, is below what the 300-item dev screen can resolve (±3.6 points), and window searches are known to overfit small suites (S3).

The most likely outcome is therefore a tie with D-base and a loss to D-time. The plan should treat that as an informative null for the loop-versus-bits curve (P2), not as a failure to rescue with more search.

The keystone assumption is that the chosen donor has the mid-layer redundancy that 4B Qwen3 has. A distilled small donor would break it (S3).

---

## 5. Open questions for the orchestrator

1. **Search on the dev split.** Each window search is selection on the dev split. Should P1 hold out a third "select" slice, separate from dev and held-out, so the window choice is not tuned on the split used to report dev numbers? S3 shows search overfitting on 100-to-300-item subsets.
2. **D-time accounting.** D-time compares at equal wall-clock time. On an 8 GB card at 8k context, parallel majority voting costs KV memory and looping does not. Should D-time also be reported at equal peak VRAM, sequential voting only? S10 says looping pays only when memory binds.
3. **Programmatic data for P5.** Is a corpus generated by a deterministic Python script (arithmetic, p-hop chains) acceptable training data under the owner's rule? The rule names "openly licensed or generated locally by open-weight models" and does not mention programmatic generation.
4. **Micro-bench loss.** Should the micro-bench trainer gain an answer-only val_loss for P5? Byte-level loss over the whole file dilutes the answer bytes where looping should help. That is a builder change, not mine.
5. **Ouro and transformers 5.23.** Ouro asks for transformers<4.56, and the lab pins 5.23. Is a second environment for P8 acceptable, or is P8 dropped if Ouro does not load on 5.23? Ouro-2.6B is also worth passing to the donor scout as a natively looped candidate under Apache-2.0 (S18). Its tool-calling strength after SFT is 86.4 BFCL against 90.9 for Qwen3-4B-Instruct (S12).
6. **Licences I did not check.**
   - The Hermes function-calling data used in S12: licence **unverified**. The evals-and-data scout should check it before P4.
   - The retrofitted-recurrence checkpoints (S13): the collection page shows no licence; **unverified**. Do not use them as donors until it is confirmed.
   - Nanbeige4.2-3B: licence **unverified**.
7. **Which layer indices to loop.** Every layer index here assumes a Qwen3-4B-like 36-layer donor. Once the donor is chosen, P1's search range should be recomputed from depth fractions. Only the Qwen3-4B layer count was verified this session; the chosen donor's layer count is **unverified**.
8. **Throughput.** All GPU-hour estimates rest on **unverified** throughput guesses: about 2,000 tokens/s prefill, 15 tokens/s decode and 1,500 tokens/s QLoRA for a 4B model at 4-bit. Please rescale after Task 11 Step 3. If `farabi eval` does not batch generation, the eval share of every estimate is the dominant cost and is worth fixing first.
9. **QLoRA fit for P4.** Whether QLoRA on the donor with a looped window fits in 8 GB under gradient checkpointing is **unverified**.

---

## Source check (independent)

Checked 2026-11-15 by a separate checker who did not write this report. This is a sample: 5 of the 28 sources were checked, chosen because the top pick (P1), the bottom line, and the table numbers behind P1, P2, P4 and P8 rest on them most. The other 23 sources were not checked. Each paper's arXiv HTML page was fetched and the quoted text was searched for in the stripped page text.

| Source | What it backs | Verdict | Note |
|---|---|---|---|
| S3. Training-Free Looped Transformers (arXiv 2605.23872v1) | P1 effect size, window depth, cache strategy; P2, P3, P6 | quote_found | Found: the "naive block reapplication" sentence, "+2.64 pp on MMLU-Pro", "0.43–0.71, mode ≈ 0.50", the cache=first/last sentence, the Table 20 row "MBPP 3-shot pass@1 [ 3 ] +0.20 +0.80 -23.40", the Table 15 row "first_n , N = 64 203 +4.6% full 236 +21.6%", "Qwen3-4B (36)", and the sub-1.7B redundancy sentence. The Table 15 row on the page includes "N = 64", which the report's copy leaves out. |
| S10. There Is No Free Loop (arXiv 2610.42030v1) | Bottom line, P1 D-time kill, P2, P4, P5 | quote_found | Found: the 0.8B / 4B / 9B sentences, the "first seven layers" sentence, both "only useful" sentences, the self-consistency sentence, "What the loop added...", the BFCL sentence, both GSM8K sentences the report flags as conflicting, and the Table 6 values 3.250 / 3.289 / 3.308. Table 11 has rows for both Qwen3-1.7B and Qwen3-8B, which supports P1's "Qwen3-1.7B and 8B" kill criterion. |
| S12. Looped LMs Improve Compositional Tool Calling (arXiv 2608.18171v1) | P8 (86.4 vs 90.9), P4, P3 | quote_found | All four Table 1 rows quoted in the report match the page digit for digit (Ouro-2.6B, Qwen3-4B, Llama-3.2-1B, OLMo-2-1B). The page says Tables 1, 2 and 3 are BFCL, NESTful and API-Bank, so Table 1 is BFCL. The abstract and adaptive-stopping sentences were also found. |
| S4. Inner loop inference (arXiv 2602.14759v2) | P1 window depth (40 to 60%), "Tried and failed" | quote_found | All three quoted sentences were found. The naive-looping sentence is about Gemma2-2B on WinoGrande with loop count 3, as the report says. |
| S11. Ouro paper (arXiv 2510.25741v3) | P8 memory and extrapolation, P1 cache preference, "Tried and failed" | quote_found | Found: the extrapolation sentence, the Table 10 rows for step 4 and step 8 (Ouro 1.4B base), the KV-reuse sentences (>10 points, 18.73 vs 78.92, within 0.3 points and 4×), and the 8-step loss-spike sentence. |

Result: 5 of 5 sampled sources quote_found. No claims in the body needed an "unverified" mark from this check.
