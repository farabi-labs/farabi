# Scout report: Axis C, probability readout

Scout: Opus 5.5, Task 10. Date: 2026-11-15. No GPU used, no code written.

## How to read this report

Each load-bearing statement carries one of three labels:

- **[verified]**: I opened the source in this session. The quoted text is in the Sources section under the number given, e.g. [S7].
- **[prior]**: my background knowledge. Not checked this session.
- **[inference]**: my own reasoning or estimate.

A claim I could not find a quotable sentence for is marked **unverified**.

One caveat on the quotes. I read every page through a fetch tool that returns
excerpts, and it caps a single quote at about 125 characters. The quotes below are
the exact strings that tool returned, so several are sentence fragments rather than
full sentences. Where a number comes from a table rather than from a sentence, I say
so. When the orchestrator spot-checks three sources, the table-derived numbers
(S9, S15, S18) are the ones most worth opening.

### The one-paragraph answer

Constrained decoding for tool calls is the change on this axis most likely to move
the agentic score. It is also the cheapest and has the best evidence. Its effect
depends heavily on *where* the constraint applies, and the gain is mostly parse
repair. The lead hypothesis, that output entropy can gate loop depth, has weak direct
evidence on frozen models. The one training-free test of exactly that idea (EGLR,
2026) found mixed single-sample results, and its stopping rule did not work. Trained
gates do work, and so does one gate on a model built for recurrence (Huginn, using KL
between successive steps). The best measured labelling signal for "this token needs
another pass" was top-1 error, not entropy. So before Axis B spends money on gated
loops, Farabi should run a one-to-two GPU-hour measurement: how well does each
candidate signal on the donor predict tokens and steps that go wrong?

### Planning numbers used in every estimate (all [inference])

The donor is not yet chosen, so I assume a 3B to 4B model. Its throughput on this GPU
is measured in Task 11; the numbers below are placeholders to be replaced then.

- Weights: roughly 2.5 GB at 4-bit, 4.5 GB at 8-bit, 6 to 8 GB at BF16 ([prior] rule of thumb: about 0.5, 1 and 2 bytes per parameter plus overhead).
- Decode speed through the lab's `HFGenerator` (batch 1, `model.generate`, bitsandbytes): **20 tokens/s**. The smoke run in `README.md` printed 47 tokens/s for a 0.5B model at BF16. A 3B to 4B model at 4-bit through bitsandbytes will be slower.
- Prefill (teacher-forced, forward only) speed: **2,000 tokens/s**.
- Dev-split sizes (not yet fixed by the slate): toolcall 300 items × 120 new tokens = 36k tokens (0.5 h at 20 tok/s). Reasoning 200 items × 400 tokens = 80k tokens (1.1 h). Sandbox 50 tasks × 5 turns × 150 tokens = 37.5k tokens per seed (0.5 h).

The lab already has the hooks several proposals need [verified by reading the repo]:
`HFGenerator` has `decoding="greedy"|"sample"`, and `parse_tool_calls` returns a
`malformed` flag (`src/farabi/models/hf.py`, `src/farabi/eval/types.py`). This means
schema failures and wrong-but-valid calls can be counted separately without new
scoring code.

---

## 1. Ranked proposals

### C1. Late, span-only grammar-constrained tool calls

- **Hypothesis.** Applying a JSON-schema grammar only inside the `<tool_call>` span raises the donor's correct-call rate, with no loss on reasoning. Free text before the call stays unconstrained. The comparison arms are unconstrained decoding and a hard schema imposed from the first token.
- **Rung:** probe.
- **Metric.** The toolcall suite mean, decomposed into three counts: malformed rate (from `GenResult.malformed`), correct-call rate, and the **wrong-but-valid** rate. Sandbox task success. A reasoning spot-check on the same items, so a free-text regression would show.
- **Evidence.**
  - [verified] XGrammar-2 reports that constrained decoding "substantially improves BFCL function-calling outcomes for most models". Its Table 6 has Llama-3.2-3B going from a 33.12% to a 77.75% correct-call rate. The schema-correct rate went from 40.70% to 100% [S9]. Most of that gain is repaired formatting, because the unconstrained 3B produced a valid schema only 40.7% of the time ([inference] from the same table).
  - [verified] At 0.6B to 4B, constrained decoding "eliminates all structural failures across all models", but multi-step function-calling errors "remain CD-resistant" [S10].
  - [verified] The counter-evidence is strong and comes from the same size class. On a calendar tool-call task, Qwen2.5-1.5B fell from 91.5% executable accuracy with prompt-only JSON to 48.0% under a hard schema, and "The error is semantic, not structural" [S11]. The paper recommends applying the schema late [S11].
  - [verified] A third study finds the gain on tool-call abstention is "readable output, not judgment" [S12].
- **GPU-hours: about 6.** Three arms × (toolcall dev 0.5 h + sandbox dev, one seed, 0.5 h) = 3 h at one precision. Repeating at a second precision brings the total to 6 h, run as two 3 h jobs. Grammar masking adds a CPU-side cost per token. I have not measured it in HF `generate` (see U7).
- **Why it fits in 8 GB.** No weights are added. The grammar matcher runs on the CPU and only masks logits.
- **What kills it.** The late-constrained arm fails to beat unconstrained on correct-call rate (the paired-bootstrap 95% interval includes zero). Or wrong-but-valid rises by more than malformed falls. Or reasoning drops more than 2 points.
- **Implementation note** (unverified, U1). XGrammar's README lists CPU, NVIDIA GPU and Linux support and an Apache-2.0 licence [S13]. I could not confirm from an opened page that its transformers logits-processor integration works with transformers 5.23. A builder must check that first. Outlines is the fallback.

### C2. Gate-signal audit: which readout signal predicts tokens and steps that go wrong

- **Hypothesis.** On the donor, at least one cheap readout signal predicts the tokens whose greedy top-1 is wrong, and the agent steps that fail, well enough to gate extra compute (AUROC ≥ 0.70). Candidate signals: final-layer entropy, max-probability, top-1/top-2 margin, logit-lens layer agreement (the earliest layer whose argmax matches the final one), and KL between the last two layers' lens distributions.
- **Rung:** measure.
- **Metric.** AUROC and expected calibration error (ECE) of each signal at two levels:
  - token level: does greedy top-1 differ from the reference next token, teacher-forced on dev reasoning and toolcall references;
  - step level: does a sandbox turn end in a failed or malformed call.
  It is reported at every precision that fits (BF16, 8-bit, 4-bit). This yields a calibration-versus-precision curve, which is the kind of transferable result the owner asked for.
- **Evidence.**
  - [verified] Think-at-Hard (TaH), on Qwen3 0.6B to 4B, compared ways to label "hard" tokens. Entropy labelling averaged 26.9 against 35.9 for top-1-mismatch labelling (Table 15, 0.6B), and the authors write that the Top-1 Mismatch policy "achieves superior performance across all benchmarks" [S15].
  - [verified] Its learned decider reads hidden states, not entropy: "concatenated hidden states from shallow, middle, and final layers" [S15].
  - [verified] On calibration in small models, verbal confidence sits "substantially above both its accuracy" and token-probability confidence [S22]. Token-probability ECE also moves by "a mean absolute 0.149" depending on how it is computed [S22]. So the audit must fix one ECE definition in advance and state it.
  - [verified] Larger models "are well-calibrated on diverse multiple choice and true/false questions" in the right format [S20]. Whether that holds at 3B is what this audit measures.
  - [verified] For function calling specifically, multi-sample semantic entropy "offer[s] no clear advantage over simple single-sample UQ methods" [S23]. Single-sample logit signals are therefore the right first candidates.
- **GPU-hours: about 4.**
  - Teacher-forced pass: 500k tokens / 2,000 tok/s ≈ 250 s.
  - Applying the unembedding at every layer costs about 2 × vocab × d × layers FLOPs per token. That is about 2 × 151k × 2,560 × 36 ≈ 28 GFLOP, or about 14 PFLOP over 500k tokens. At an assumed 30 TFLOP/s effective, that is about 8 minutes.
  - Generating fresh greedy dev outputs for step labels: about 1.1 h.
  - Per precision ≈ 1.3 h; × 3 precisions ≈ 4 h.
- **Why it fits in 8 GB.** Forward only. Per-layer logits are reduced to scalars chunk by chunk: 512 tokens × 151k vocab × 2 bytes ≈ 155 MB per layer at a time. At BF16, a 4B donor may leave little room. If so, BF16 is run on a 1.5B to 3B donor or dropped from the curve, and the report says which.
- **What kills it.** Every output-side signal scores token-level AUROC below 0.65 and step-level AUROC below 0.60. That outcome would mean "uncertainty-gated depth" cannot use the output distribution, and Axis B's gate must be a learned probe on hidden states (TaH-style), which is a training job, not a probe. That is a useful kill, and cheap.

### C3. Entropy-gated recursion of the top layers (EGLR replication on tool calls), with a random-gate control

- **Hypothesis.** Re-applying the donor's top L layers only at high-entropy tokens beats a random gate at the same trigger rate on toolcall and reasoning dev accuracy. The threshold is the 95th percentile of greedy-run entropy, as in EGLR. Single sample, frozen weights.
- **Rung:** probe. This proposal overlaps Axis B, and the orchestrator should give it one card, not two.
- **Metric.** Toolcall correct-call rate and reasoning accuracy against greedy and against random gating at a matched rate. Also extra forward-layer-passes per token, as the compute cost.
- **Evidence.**
  - [verified] EGLR re-applies the top layers "at high-uncertainty tokens" with no training [S17].
  - [verified] Its single-sample results are thin (Table 1, read through the fetch tool). For Qwen2.5-3B on MATH-500, greedy scored 64.6% and the best L scored 65.0%. That best L was picked per cell, so the figure is optimistic.
  - [verified] The paper also reports a failure: "A single L without aggregation sometimes degrades accuracy (e.g., Qwen2.5-3B / MATH-500 at L=10: 61.6% vs. greedy 64.6%)", and its stopping rule failed: "mean recursion depth is close to K_max on most cells" [S18].
  - [verified] The paper's reliable gain comes from using the loop axis as a source of diversity for voting, "EGLR-SC" [S18].
  - [inference] No one has tested this on tool calls, and no one has run a random-gate control. The random gate is the control that separates "the entropy gate picks the right tokens" from "any extra compute anywhere helps".
- **GPU-hours: about 7.** Arms: L ∈ {4, 8} × gate ∈ {entropy, random} = 4 runs. Greedy already exists from the donor baseline. Each run is reasoning dev 1.1 h + toolcall dev 0.5 h = 1.6 h. Overhead: 5% of tokens × K_max 4 × (8/36 of the layers) ≈ +4.4% compute. 4 × 1.6 × 1.05 ≈ 6.7 h, run as two jobs of about 3.4 h.
- **Why it fits in 8 GB.** No added weights. The re-applied layers process only the current token. The loop's extra KV entries are discarded rather than stored [inference: this is a design choice the builder must make, and EGLR's choice is not confirmed here].
- **What kills it.** The entropy gate fails to beat the random gate at a matched trigger rate on either suite. Or it beats greedy by less than the bootstrap interval. Either result says entropy is not the signal that should spend Axis B's loops on a frozen donor. A second kill: if it is positive on reasoning but negative on toolcall, it does not serve the agentic goal.

### C4. AST-normalised voting over tool calls, confidence-weighted, with adaptive stopping

- **Hypothesis.** Sampling up to 8 tool calls per item and voting on the parsed call (name plus canonicalised arguments) beats greedy on correct-call rate. The vote is weighted by mean token probability over the call span, as in CISC. Stopping as soon as agreement is clear, as in Adaptive-Consistency, gets most of the gain at a fraction of the samples.
- **Rung:** probe. This is also the machinery D-time needs, so building it serves the baseline too.
- **Metric.** Correct-call rate against k (1 to 8), and the mean number of samples drawn per item under adaptive stopping.
- **Evidence.**
  - [verified] Self-consistency was introduced to "replace the naive greedy decoding" [S6].
  - [verified] CISC "performs a weighted majority vote based on confidence scores obtained directly from the model" and cuts "the required number of reasoning paths by over 40% on average" [S7].
  - [verified] CISC also found that "the most calibrated confidence method proved to be the least effective for CISC" [S7]. So calibration (C2) and usefulness for voting must be measured separately.
  - [verified] Adaptive-Consistency "reduces sample budget by up to 7.9 times" with "an average accuracy drop of less than 0.1%" [S8].
  - [verified] For function calls, clustering samples "based on their abstract syntax tree parsing" helps multi-sample uncertainty methods [S23].
  - Unverified (U3): that majority voting gives small open-model *agents* large gains. The search snippet attributed this to Aviary, but the abstract I opened does not mention voting [S24].
- **GPU-hours: about 1.5.** 300 items × 8 samples × 120 tokens = 288k tokens. These are sampled as one batch of 8 per prompt (`num_return_sequences=8`), at an assumed effective 80 tok/s, which gives 3,600 s ≈ 1 h. Every k, every weighting and every stopping rule is then computed offline by subsampling the same 8 draws. Add 0.5 h of margin.
- **Why it fits in 8 GB.** The KV cache for 8 sequences of about 2k tokens on a 3B to 4B model with grouped-query attention is a few hundred MB [prior, about 36 layers × 2 × 8 KV heads × 128 dims × 2 bytes ≈ 150 KB per token, × 16k tokens ≈ 2.4 GB in the worst case]. If that is too much, drop to batch 4.
- **What kills it.** k = 8 voting does not beat greedy combined with C1's late constraint, by the bootstrap interval. Voting cancels random error, not shared bias ([inference]), so if the donor's errors are systematic, this dies.

### C5. Step-level confidence escalation in the agent loop

- **Hypothesis.** In the sandbox, a policy that decodes each turn greedily beats always-greedy at a fraction of always-vote's cost. When the tool-call span's mean max-probability falls below a threshold τ, the policy escalates that step to C4's k = 5 vote. The threshold τ is set on dev from C2. The policy also beats random escalation at the same rate.
- **Rung:** probe.
- **Metric.** Sandbox task success against tokens generated per task, for four arms: always-greedy, always-vote, confidence-escalate, random-escalate at a matched rate.
- **Evidence.**
  - Unverified (U5): DEER gates reasoning length on the confidence of a trial answer, measured as token max-probability [S25]. I saw this only in search snippets, not on the opened page. If it holds, it is the nearest published case of a per-step confidence gate.
  - [verified] DeepConf "leverages model-internal confidence signals to dynamically filter out low-quality reasoning traces" and "reduces generated tokens by up to 84.7%" [S26].
  - [verified] The caution: in multi-turn agents, existing uncertainty proxies "miss these trajectory-level breakdown signals", "even when local generation appears confident" [S27]. That is the direct threat to this proposal.
- **GPU-hours: about 4.5.**
  - Sandbox dev 50 tasks × 3 seeds × 5 turns × 150 tokens = 112k tokens, or 1.6 h at 20 tok/s.
  - Escalation on an assumed 25% of turns × 5 batched samples adds about 0.4 h.
  - The always-vote arm costs about 2 h. Random-escalate adds about 0.4 h on top of a greedy base, which is reused.
  - Total ≈ 4.5 h, run as two jobs.
- **Why it fits in 8 GB.** Same as C4.
- **What kills it.** Confidence-escalate fails to beat random-escalate at a matched rate. That would mean step-level output confidence carries no information for agent steps on this donor, the same result [S27] predicts.

### C6. Tuned lens for the donor, to make layer-wise readout signals trustworthy

- **Hypothesis.** A per-layer affine "tuned lens" trained on the frozen donor gives intermediate-layer distributions reliable enough that layer agreement, and KL across layers, become usable gate signals. They might then beat final-layer entropy in C2's AUROC table.
- **Rung:** measure. It trains small probes on a frozen model; no donor weights change.
- **Metric.** Per-layer KL to the final distribution, against the logit lens, and the AUROC gain of the lens-based signals in C2.
- **Evidence.**
  - [verified] The tuned lens "is a refinement of the earlier 'logit lens' technique" [S2]. The logit lens is unreliable on some models: it is "failing to elicit plausible predictions for models like BLOOM" and "systematically puts more probability mass on certain vocabulary items than the final layer does" [S3].
  - [verified] The authors could "train a full set of probes in under an hour on a single" 8×A40 node, and later found SGD-trained lenses "severely undertrained" [S3].
  - [verified] A related finding: correct and false demonstrations diverge "sharply at some 'critical layer'" [S19]. Layer-wise readout therefore carries information that the final layer alone does not show.
- **GPU-hours: about 3.**
  - Full-rank translators for d = 2,560 and 36 layers are 36 × 2,560² ≈ 236M parameters. In fp32 with Adam (16 bytes per parameter) that is about 3.8 GB, too much beside the donor. So the layers are trained in two halves of 18, about 1.9 GB each.
  - Data: 10M tokens of the openly licensed micro-bench corpus per half. At 2,000 tok/s that is 5,000 s ≈ 1.4 h per half, so ≈ 2.8 h in total.
  - A rank-256 variant is cheaper still.
- **Why it fits in 8 GB.** The donor at 4-bit (about 2.5 GB) plus half the translators with optimizer state (about 1.9 GB) plus activations.
- **What kills it.** The lens-based signals add less than 0.03 AUROC over final-layer max-probability in C2. In that case they are not worth the extra machinery, and the logit lens is kept only as an analysis tool.

### C7. Micro-bench: entropy gate against a learned router against fixed loops, at equal compute

- **Hypothesis.** In 20M to 50M weight-shared looped micro models, gating each token's loop count with the first pass's output entropy matches a learned router (Mixture-of-Recursions style) at the same average loops. Both beat a fixed loop count.
- **Rung:** micro (Track 2).
- **Metric.** Validation loss at a matched average of loops per token, and the fraction of tokens that receive extra loops.
- **Evidence.**
  - [verified] In Mixture-of-Recursions, "lightweight routers enable adaptive token-level thinking" at 135M to 1.7B, and the approach "significantly lowers validation perplexity" at equal training FLOPs [S28].
  - [verified] AdaPonderLM's learned gates "allocate more computation to high-NLL (hard) tokens" [S16].
  - [verified] Ouro uses "an entropy-regularized objective for learned depth allocation" [S14]. Note that the entropy there regularises the exit distribution; it is not a gate read from the output.
  - [inference] None of these compare an entropy-read gate against a learned router directly. The micro-bench can, cheaply.
- **GPU-hours: about 3.** 3 arms × 2 seeds × 30 min = 3 h. This needs builder work: `farabi micro` has `--loops` but no gate.
- **Why it fits in 8 GB.** At 50M parameters the whole training state is under 1 GB [prior].
- **What kills it.** The entropy-gated arm is no better than fixed loops at equal average compute. The result is evidence about tiny models only. Whether it transfers to the donor is a separate question, and the card must say so.

### C8. DoLa (contrasting layers) for tool-argument fidelity

- **Hypothesis.** DoLa with the upper half of layers as the premature layers reduces hallucinated argument values in tool calls on a 3B to 4B donor.
- **Rung:** probe. It is ranked last because the prior evidence is against it at this size.
- **Metric.** Correct-call rate (argument match specifically) and reasoning accuracy.
- **Evidence.**
  - [verified] DoLa compares later and earlier layers' predictions [S1]. On LLaMA, "DoLa boosts accuracy by 1-4%" on StrategyQA [S4].
  - [verified] On a small model, "DoLa cannot help GPT2 to be more factual on the multiple choices tasks" [S4].
  - [verified] The maintained implementation says it "is not recommended for smaller models such as GPT-2, as the improvement may be negligible" [S5].
  - [verified] Across 36 models from 1.5B to 70B, steering methods including DoLa showed "a large number of models showing no improvement and at times degradation" [S21].
  - [verified] DoLa has moved out of transformers core into a Hub `custom_generate` repository [S5].
  - Unverified (U2): that it runs on transformers 5.23.
- **GPU-hours: about 3.2.** 2 settings ("high", "low") × (reasoning dev 1.1 h + toolcall dev 0.5 h) = 3.2 h.
- **Why it fits in 8 GB.** No added weights. One extra unembedding of a premature layer per step.
- **What kills it.** No gain beyond the bootstrap interval on argument match. I expect this result [inference from S4, S5, S21].

### Totals

C1 to C8 sum to about 32 GPU-hours. Axis B or Track 2 would own about 10 of those hours: C3, plus C7 from Track 2's share. This fits comfortably in one month's 120 to 240 GPU-hours. The cheapest decisive pair is C2 (4 h) followed by C3 (7 h). Together they settle whether the lead hypothesis can use the output distribution at all, for about 11 GPU-hours.

---

## 2. Sources

Quotes are the exact strings the fetch tool returned from each page this session (see the caveat at the top).

1. https://arxiv.org/abs/2309.03883 (DoLa). "Despite their impressive capabilities, large language models (LLMs) are prone to hallucinations." Supports C8 (what DoLa targets).
2. https://arxiv.org/abs/2303.08112 (Tuned Lens, abstract). "Our method, the tuned lens, is a refinement of the earlier "logit lens" technique". Supports C6.
3. https://arxiv.org/html/2303.08112v6 (Tuned Lens, full text). "failing to elicit plausible predictions for models like BLOOM"; "systematically puts more probability mass on certain vocabulary items than the final layer does"; "our code can train a full set of probes in under an hour on a single" [8×A40 node]; lenses trained with SGD were "severely undertrained". Supports C6 (why not the plain logit lens, cost).
4. https://arxiv.org/html/2309.03883v2 (DoLa, full text). "As shown in Table 17, DoLa cannot help GPT2 to be more factual on the multiple choices tasks."; "DoLa boosts accuracy by 1-4% for four models, while CD mostly worsens it." Supports C8 and Tried-and-failed.
5. https://huggingface.co/manueldeprada/dola/blob/main/README.md and https://huggingface.co/transformers-community/dola. "DoLa is not recommended for smaller models such as GPT-2, as the improvement may be negligible."; "This implementation matches the DoLa functionality present in transformers<4.53.0."; `custom_generate="transformers-community/dola",`. Supports C8 (small-model caution, availability).
6. https://arxiv.org/abs/2203.11171 (Self-Consistency). "a new decoding strategy, self-consistency, to replace the naive greedy decoding". Supports C4.
7. https://arxiv.org/abs/2502.06233 (CISC). "CISC performs a weighted majority vote based on confidence scores obtained directly from the model"; "the required number of reasoning paths by over 40% on average"; "the most calibrated confidence method proved to be the least effective for CISC." Supports C4, C2.
8. https://arxiv.org/abs/2305.11860 (Adaptive-Consistency). "reduces sample budget by up to 7.9 times"; "an average accuracy drop of less than 0.1%". Supports C4.
9. https://arxiv.org/html/2601.04426v4 (XGrammar-2, Appendix I, Table 6). "grammar-constrained decoding (XGrammar-2) substantially improves BFCL function-calling outcomes for most models"; "XGrammar-2 enables Llama-3.2-3B to outperform an unconstrained Llama-3.1-70B baseline on BFCL." Table 6 values (table, not sentence): Llama-3.2-3B correct call 33.12% → 77.75%, correct schema 40.70% → 100.00%; Llama-3.2-1B 6.07% → 32.84%. Supports C1. The abstract page (https://arxiv.org/abs/2601.04426) adds: "incurs near-zero end-to-end overhead in modern LLM serving systems." That claim is for serving systems, not HF generate (see U7).
10. https://arxiv.org/abs/2609.23742 (Constrained Decoding … Scale-Dependent Semantic Gap, Sept 2026). "We benchmark five models from three families across 14 structured-output tasks."; "eliminates all structural failures across all models"; multi-step function calling errors "remain CD-resistant". Supports C1.
11. https://arxiv.org/abs/2605.26128 (The Constraint Tax, May 2026). "hard answer-only schema decoding raises schema validity from 61.5% to 100.0%"; "The error is semantic, not structural." The fetch tool also returned these numbers from the abstract: answer accuracy 19.7% → 11.0%; Qwen2.5-1.5B tool-call executable accuracy 91.5% (prompt-only JSON) → 48.0% (hard schema). Supports C1 (the risk), Tried-and-failed.
12. https://arxiv.org/abs/2608.13959 (Repair, Not Improvement, Aug 2026). "What the restriction gives back is readable output, not judgment."; "The two-condition contrast is negative on abstention accuracy in four of six cells."; "On items that do need a tool the contrast is positive throughout". Supports C1, Tried-and-failed.
13. https://github.com/mlc-ai/xgrammar. "Hardware: CPU, NVIDIA GPU, AMD GPU, Apple Silicon, TPU, etc."; "Apache-2.0 license"; "XGrammar-2 has been released!" (news, 2026/5). Supports C1 (portability, licence).
14. https://arxiv.org/abs/2510.25741 (Ouro). "an entropy-regularized objective for learned depth allocation". Supports C7.
15. https://arxiv.org/html/2511.08577v2 (Think-at-Hard). "it processes concatenated hidden states from shallow, middle, and final layers of the backbone LLM to predict a continuation probability"; "Entropy (TaH-Entropy): Labels a token as hard if the reference model's prediction entropy exceeds a threshold."; "the Top-1 Mismatch policy (TaH) achieves superior performance across all benchmarks"; "excessive iterations revise correct answers into wrong ones". Table 15 (table, 0.6B): entropy 26.9, cross-entropy 29.7, top-1 mismatch 35.9. Abstract (https://arxiv.org/abs/2511.08577): "outperforms always-iterate baselines by 3.8-4.4%"; "skipping iterations on 93% of tokens". Backbones: "Qwen3-{0.6B,1.7B,4B}-Base". Supports C2, C3, Tried-and-failed.
16. https://arxiv.org/abs/2603.01914 (AdaPonderLM). "learned gates allocate more computation to high-NLL (hard) tokens"; "reduces inference compute at about 10%". Supports C7.
17. https://arxiv.org/abs/2606.16620 (EGLR, abstract). The layer span is "recursively re-applied at high-uncertainty tokens"; "complementary to temperature". Supports C3.
18. https://arxiv.org/html/2606.16620v1 (EGLR, full text). "τH is set automatically as the 95th-percentile per-token entropy of a greedy baseline run, capped at 2.5 nats"; "A single L without aggregation sometimes degrades accuracy (e.g., Qwen2.5-3B / MATH-500 at L=10: 61.6% vs. greedy 64.6%)."; "mean recursion depth is close to K_max on most cells, indicating the need for a better early stoppage criterion."; "The reliable gain comes from aggregating over the L-axis pool via EGLR-SC."; "Individual configurations show mixed gains." Table 1 (table): Qwen2.5-3B greedy 64.6 vs best-L 65.0. Supports C3, Tried-and-failed.
19. https://arxiv.org/abs/2307.09476 (Overthinking the Truth). "the behavior diverges sharply at some 'critical layer'". Supports C6.
20. https://arxiv.org/abs/2207.05221 (Language Models (Mostly) Know What They Know). "We first show that larger models are well-calibrated on diverse multiple choice and true/false questions". Supports C2 (calibration is size- and format-dependent).
21. https://arxiv.org/abs/2504.04635 (Steering off Course). "we test up to 36 models belonging to 14 families with sizes ranging from 1.5B to 70B parameters"; "with a large number of models showing no improvement and at times degradation in steering performance." Supports C8, Tried-and-failed.
22. https://arxiv.org/abs/2605.02038 (Multi-Variant Reliability Audit, May 2026). "changes per-cell calibration by a mean absolute 0.149"; "reliability conclusions for small language models depend not only on the model being evaluated"; "every primary model verbally reports confidence substantially above both its accuracy". Supports C2.
23. https://arxiv.org/abs/2604.22985 (Uncertainty Quantification for LLM Function-Calling, TMLR 2026). "offer no clear advantage over simple single-sample UQ methods"; "multi-sample UQ methods benefit from clustering FC outputs based on their abstract syntax tree parsing"; "restricting the logit-based score to semantically meaningful tokens leaves discrimination essentially unchanged". Supports C2, C4.
24. https://arxiv.org/abs/2412.21154 (Aviary). "language agents backed by open-source, non-frontier LLMs can match and exceed both frontier LLM agents and human experts". Supports C4 only weakly. The voting claim is U3.
25. https://arxiv.org/abs/2504.15895 (DEER). I opened only the search result for this paper, not the page, so the method description in C5 (confidence = mean token max-probability of a trial answer) is **unverified** (counted as U5 below). Supports C5.
26. https://arxiv.org/abs/2508.15260 (DeepConf). "leverages model-internal confidence signals to dynamically filter out low-quality reasoning traces during or after generation"; "reduces generated tokens by up to 84.7% compared to full parallel thinking". Supports C5.
27. https://arxiv.org/abs/2602.11409 (TRACER). "Existing uncertainty proxies focus on single-shot text generation and therefore miss these trajectory-level breakdown signals."; "...even when local generation appears confident." Supports C5 (the threat to it).
28. https://arxiv.org/abs/2507.10524 (Mixture-of-Recursions). "lightweight routers enable adaptive token-level thinking"; "significantly lowers validation perplexity and improves few-shot accuracy". Supports C7.
29. https://arxiv.org/html/2502.05171v2 (Huginn, Section 6.1). "choose a simple exit criterion to evaluate convergence, the KL-divergence between two successive steps"; "If this divergence falls below 5×10−4, we stop iterating, sample the output token, and move to generate the next token."; "the number of steps required to exit differs notably between categories"; "verify on MTBench that this adaptivity does not significantly impact performance". Table 6 (table): MT-Bench 5.63 standard vs 5.56 with KL exit, differences not significant. Supports the gating answer below.
30. https://arxiv.org/abs/2207.07061 (CALM). "a framework for dynamically allocating different amounts of compute per input and generation timestep". Supports the gating answer below.
31. https://arxiv.org/abs/2404.16710 (LayerSkip). "during training we apply layer dropout, with low dropout rates for earlier layers and higher dropout rates for later layers"; "an early exit loss where all transformer layers share the same exit". Supports the gating answer (early exit needs training).
32. https://arxiv.org/abs/2408.02442 (Let Me Speak Freely?). "we observe a significant decline in LLMs reasoning abilities under format restrictions"; "stricter format constraints generally lead to greater performance degradation in reasoning tasks". Supports Tried-and-failed.
33. https://blog.dottxt.ai/say-what-you-mean.html. "For those needing a quick answer as to whether or not structured generation hurts performance: the answer is a clear no."; "The prompts used for unstructured (NL) generation are markedly different than the ones used for structured generation". Their table (table): GSM8K 0.77 unstructured vs 0.78 structured. Supports Tried-and-failed (the counter-claim).
34. https://arxiv.org/abs/2305.14975 (Just Ask for Calibration). "some studies have suggested that RLHF-LMs produce conditional probabilities that are very poorly calibrated"; "verbalized confidences emitted as output tokens are typically better-calibrated than the model's conditional probabilities". Supports C2, with source 22 contradicting it for small models.
35. https://arxiv.org/abs/2506.01939 (High-Entropy Minority Tokens). "only a small fraction of tokens exhibit high entropy"; these tokens "act as critical forks that steer the model toward diverse reasoning pathways". Supports the gating answer: entropy marks forks, which is not the same as errors.

### Unverified claims (counted)

- **U1.** XGrammar or Outlines works as a logits processor with transformers 5.23. Not on any page I opened.
- **U2.** The Hub DoLa `custom_generate` runs on transformers 5.23. The README says it "requires transformers>=4.56.0" but says nothing about 5.x.
- **U3.** Majority voting gives small open-model agents about 20 points (seen only in a search snippet attributed to Aviary).
- **U4.** The Constraint Tax reports a remaining direct-schema penalty "at around 3B". The fetch tool said the abstract mentions it but gave no quotable sentence.
- **U5.** DEER's confidence definition (mean max-probability over trial-answer tokens). Seen only in search snippets.
- **U6.** Token-level calibration is "significantly degraded" after RLHF (EMNLP 2024, main 1007). The PDF would not decode; only S34's weaker "some studies have suggested" form is verified.
- **U7.** Grammar masking costs little inside HF `generate` at batch 1. XGrammar's "near-zero" claim is for serving systems.

---

## 3. Tried and failed

- **Hard schema from the first token can make small models worse.** Qwen2.5-1.5B fell from 91.5% to 48.0% executable accuracy on a tool-call task under a hard schema, both modes being 100% valid [S11]. Wrong-but-valid outputs rose from 49.5% to 88.9% in the same paper, as returned by the fetch tool from the abstract. This failure is the reason C1 constrains only the call span.
- **Constraint gains are mostly repair, not judgment.** The abstention contrast was negative in four of six cells, and the gain was "readable output, not judgment" [S12]. Multi-step function-calling errors are "CD-resistant" [S10].
- **Format restrictions and reasoning: a disputed failure.** Tam et al. report "a significant decline in LLMs reasoning abilities under format restrictions" [S32]. dottxt re-ran the study with matched prompts and got GSM8K 0.77 against 0.78, calling the original prompts "markedly different" [S33]. My reading [inference]: the decline is real when the constraint forces the answer before the reasoning, and mostly a prompt confound otherwise. C1 is designed around that line.
- **DoLa on small models.** "DoLa cannot help GPT2 to be more factual" [S4]. Across 36 models from 1.5B to 70B, many showed "no improvement and at times degradation" [S21]. Contrastive decoding (expert against amateur model) "mostly worsens" StrategyQA in DoLa's own comparison [S4].
- **The logit lens on some model families.** It is "failing to elicit plausible predictions for models like BLOOM" [S3]. Using raw logit-lens agreement as a gate on an unknown donor is unsafe until C6 or C2 shows the lens is faithful on it.
- **Training-free entropy-gated recursion (EGLR).** Single configurations "show mixed gains". L = 10 dropped Qwen2.5-3B from 64.6% to 61.6%. The convergence stop failed ("mean recursion depth is close to K_max") [S18]. The positive result needed voting over the loop axis, not a single sample.
- **Always iterating hurts (latent overthinking).** "excessive iterations revise correct answers into wrong ones" [S15]. Any gate that over-triggers risks losing accuracy, not only time.
- **Entropy as the "needs another pass" label.** Entropy labelling scored 26.9 against 35.9 for top-1 mismatch in TaH's 0.6B ablation [S15]. High-entropy tokens are "forks" [S35]: places where several continuations are reasonable, which is not the same as places where the model is wrong [inference].
- **Calibrated confidence is not the best voting weight.** "the most calibrated confidence method proved to be the least effective for CISC" [S7].
- **Multi-sample semantic entropy for function calls** offers "no clear advantage over simple single-sample UQ methods" [S23].
- **Verbal confidence in small models** is "substantially above both its accuracy" [S22]. Asking the model how sure it is should not be the gate.
- **Token-level confidence in agents** misses "trajectory-level breakdown signals ... even when local generation appears confident" [S27].

---

## 4. The question asked directly: which signals could gate Axis B's loop count, and does gating work?

**Short answer.** A gate driven by output entropy alone has weak evidence on frozen models and should be tested against a random gate before anything is built on it. The gates with good evidence are learned: from hidden states (TaH), routers (MoR, AdaPonderLM), or trained exits (CALM, LayerSkip). The one training-free gate with a clean result is convergence (KL between successive loop steps), on a model pretrained to recur (Huginn).

Candidate signals, per token, ranked by evidence:

1. **Convergence between successive loops (KL or argmax stability).** Huginn stops when KL between steps falls "below 5×10−4", and finds that exit depth "differs notably between categories" with no significant MT-Bench loss [S29]. That model was trained for recurrence [verified, S29 abstract]. On a frozen donor looped without training, EGLR's convergence stop did not stop early: mean depth sat at K_max [S18]. **Evidence: works on recurrence-trained models; failed on a frozen donor.**
2. **A learned probe on hidden states from shallow, middle and final layers.** TaH's decider, trained on top-1-mismatch labels, skips "93% of tokens" and still beats always-iterate by 3.8 to 4.4% [S15]. MoR and AdaPonderLM learn routers jointly with the model [S28, S16]. **Evidence: works, but needs training (adapter rung or micro).**
3. **Final-layer entropy or max-probability.** EGLR uses the 95th-percentile entropy threshold [S18], and the single-sample gain there is within noise. CALM uses confidence measures for early exit with a trained model [S30]. **Evidence: weak on frozen models. Untested against a random-gate control anywhere I found.** C2 and C3 test exactly this.
4. **Layer-wise readout (logit or tuned lens agreement, cross-layer KL).** It is plausible ([inference] from S19's "critical layer") but untested as a loop gate in anything I opened. It needs C6 to be trustworthy.

Per step (agent turn), the candidate is mean confidence over the tool-call span, used to decide between greedy and voting (C5). The evidence is indirect: DEER and DeepConf on reasoning traces [S25, S26]. It comes with a specific warning for agents [S27].

---

## 5. Top pick and its weakest point

**Top pick: C1, late span-only constrained tool calls.** It is the change most likely to move Farabi's agentic number. It costs about 6 GPU-hours, needs no training, and is a method anyone can re-run on any model and hardware, since the grammar runs on the CPU. The donor's malformed rate is unknown. If it resembles the 40.7% schema-valid rate seen for an unconstrained 3B on BFCL [S9], the headroom is large.

**Its weakest point is attribution, not effect.** Constrained decoding is a readout policy that any baseline can use. If Farabi-0 has it and D-tuned does not, a win could be pure parse repair, which is exactly what [S12] warns about. That would trip the anti-goal "a result claimed without a donor baseline measured on the same harness" in spirit. My recommendation: run C1 as its own card, and if it wins, make it part of the harness for *every* baseline (D-base, D-tuned, D-time). Then architecture changes must beat a constrained donor. The second weakness is the Constraint Tax result at 1.5B [S11]. If the chosen donor reasons inside its tool-call arguments, even a span-only constraint may cost semantic accuracy. The wrong-but-valid count in C1's metric is there to catch that.

**For the lead hypothesis, run C2 before C3.** C2 is the keystone for uncertainty-gated depth, and its weak point is the label. "Greedy top-1 differs from the reference" marks tokens that are wrong. It does not mark tokens that *another loop would fix*, and TaH shows extra loops also break correct tokens [S15]. C3's random-gate control is what closes that gap.

---

## 6. Open questions for the orchestrator

1. **Does constrained decoding count as a Farabi-0 change, or become part of the harness for all baselines?** I recommend the harness (see section 5). This changes what D-base means, so it should be decided before the donor baseline is frozen in Task 11.
2. **Does C3 belong to Axis C or Axis B?** It is one experiment and needs one card. The Axis B scout may propose the same EGLR-style probe.
3. **Dev-split sizes.** Every GPU-hour figure above assumes toolcall dev 300, reasoning dev 200 and sandbox dev 50 tasks, plus my throughput guesses (20 tok/s decode, 2,000 tok/s prefill). Re-scale them once Task 11 measures the donor.
4. **Which ECE definition is fixed for C2?** [S22] shows the choice moves ECE by about 0.15. It should be written on the card before the run.
5. **Does the precision curve for calibration (C2 at BF16, 8-bit and 4-bit) fit the 60/40 split?** It is a Track 2 measurement that informs a Track 1 decision.
6. **Will a builder check U1 and U2 before slating C1 and C8?** U1 is whether XGrammar or Outlines integrates with transformers 5.23; U2 is the DoLa Hub repository on 5.x. Both are install-and-import checks, which this scout was not allowed to do.
7. **Does D-time's sampling budget use C4's AST-vote?** If it does, C4 should be built once and shared, so Farabi-0 and D-time vote the same way.

---

## Source check (independent)

Checked 2026-11-15 by a separate source checker who did not write this report. This is a sample: five of the 35 sources, chosen because the top pick (C1) and the recommended C2-before-C3 sequence depend on them most, with table-derived numbers preferred. The other 30 sources were not checked. Pages were read through a web-fetch tool; the two Table 6 values marked below were also confirmed by a second route (raw page text search).

| Source | Claim it supports | Verdict | Note |
|---|---|---|---|
| S9, XGrammar-2 Table 6 (https://arxiv.org/html/2601.04426v4) | C1 evidence and top pick: Llama-3.2-3B correct call 33.12% → 77.75%, correct schema 40.70% → 100% | quote_found | Table values match (also confirmed in raw page text); both quoted sentences present. Llama-3.2-1B 6.07% → 32.84% also matches. |
| S11, The Constraint Tax (https://arxiv.org/abs/2605.26128) | C1 risk and Tried-and-failed: Qwen2.5-1.5B 91.5% → 48.0%; "The error is semantic, not structural"; schema applied late | quote_found | All numbers in the abstract, including 61.5% → 100.0%, 19.7% → 11.0% and 49.5% → 88.9%. "Apply late" matches "reason free, constrain late". The abstract also mentions "the 3B boundary still pays a direct-schema tax", which bears on U4. |
| S10, Scale-Dependent Semantic Gap (https://arxiv.org/abs/2609.23742) | C1: "eliminates all structural failures across all models"; multi-step function calling "remain CD-resistant"; 0.6B to 4B | quote_found | Near-verbatim. "Multi-step function calling" is given as an example of instruction-semantic failures. |
| S15, Think-at-Hard (https://arxiv.org/html/2511.08577v2) | C2 and section 5: Table 15 entropy 26.9 vs cross-entropy 29.7 vs top-1 mismatch 35.9; hidden-state decider; "excessive iterations" | quote_found | Table 15 averages and all four quoted sentences match. |
| S18, EGLR full text (https://arxiv.org/html/2606.16620v1) | C3 and Tried-and-failed: Table 1 Qwen2.5-3B MATH-500 greedy 64.6 vs best-L 65.0; failed stopping rule; gain from EGLR-SC | quote_found | All five quoted sentences present; Table 1 values match. |

Result: 5 of 5 quote_found. No claims in the body were marked unverified as a result of this check.
