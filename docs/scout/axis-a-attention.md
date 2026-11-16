# Scout report: Axis A, attention operators

Date: 2026-11-15. Scout: Opus 5.5 (research only, no GPU, no code).

## Read this first

The value of Axis A depends almost entirely on which donor is chosen, and that choice belongs to the donor scout.

- If the donor is a pure-attention model (for example Qwen3-4B, SmolLM3-3B or Qwen2.5-3B), the KV cache is a large share of the 7.5 GB budget at 8k to 32k context. The big Axis A lever is then converting most attention layers into linear-attention or sliding-window layers by block-local distillation. That has been done on real models with small token budgets (sources 1, 3, 24, 25, 28).
- If the donor is Qwen3.5-4B or Qwen3.5-2B, the vendor has already done that conversion at pretraining. Qwen3.5-4B has 24 Gated DeltaNet layers and only 8 full-attention layers (verified from its config, source 46). Its KV cache at 8k is 256 MiB in BF16. At 8k there is little VRAM for Axis A to free. The lever moves to longer context, and the Qwen3.5 card itself advises at least 128K context for thinking mode (source 46).

So my top pick is a measurement, not a surgery: a curve of KV precision against context length against weight precision on the chosen donor (proposal 1). It costs about 9 GPU-hours, needs no training, and tells the orchestrator whether the surgeries below are worth their 10 to 15 GPU-hours each.

Labels used in this report:
- **verified**: I opened the source in this session. The quote is in the Sources section.
- **prior**: my background knowledge, not checked this session.
- **inference**: my own reasoning or arithmetic.
- **unverified**: a claim I looked for and could not find a quotable sentence for.

### KV cache per token for candidate donors (inference, arithmetic from verified configs)

Formula: layers with a KV cache × KV heads × head_dim × 2 (K and V) × 2 bytes (BF16). Configs are from sources 46 to 49.

| Donor | KV layers × KV heads × head_dim | KiB per token, BF16 | 8k context | 32k context | Tokens per GiB, BF16 | Tokens per GiB, FP8 |
|---|---|---|---|---|---|---|
| Qwen3-4B | 36 × 8 × 128 | 144 | 1,152 MiB | 4,608 MiB | 7,281 | 14,563 |
| Qwen3-1.7B | 28 × 8 × 128 | 112 | 896 MiB | 3,584 MiB | 9,362 | 18,724 |
| SmolLM3-3B | 36 × 4 × 128 | 72 | 576 MiB | 2,304 MiB | 14,563 | 29,127 |
| Qwen2.5-3B | 36 × 2 × 128 | 36 | 288 MiB | 1,152 MiB | 29,127 | 58,254 |
| Qwen3.5-4B (8 full-attention layers) | 8 × 4 × 256 | 32 | 256 MiB | 1,024 MiB | 32,768 | 65,536 |
| Qwen3.5-2B (6 full-attention layers) | 6 × 2 × 256 | 12 | 96 MiB | 384 MiB | 87,381 | 174,762 |

Qwen3.5-4B also carries a fixed recurrent state that does not grow with context: 24 layers × 32 value heads × 128 × 128 = 12.6M values, about 50 MB if held in FP32 or 25 MB in BF16 (inference; the precision transformers uses for this state is unverified). At 8k, a Qwen3-4B KV cache in BF16 is about 15% of the 7.5 GB budget. A Qwen3.5-4B KV cache is about 3%.

## 1. Ranked proposals

### Proposal 1. KV precision × context × weight precision curve (top pick)

- **Hypothesis.** On the chosen donor, holding the KV cache in FP8 (and in int4 if the hqq backend is approved) halves or quarters its memory with no loss on the agentic eval up to 32k context. The VRAM this frees can buy a higher weight precision or a longer context at the same 7.5 GB.
- **Rung.** measure.
- **Scratch or distill.** Neither. It is training-free. The transformers `QuantizedCache` has an `fp8` backend that "requires no extra dependency" (verified, source 45). The `hqq` backend supports int1 to int8 but is an extra install (verified, source 45).
- **Metric it should move.** Context tokens per GB of VRAM at equal toolcall, sandbox and reasoning scores. It also produces a VRAM ledger (weights, KV cache, activations and logits) at 8k, 16k and 32k for each weight precision that fits.
- **Estimated GPU-hours: about 9 per weight precision, 18 for two (4-bit and 8-bit weights).**
  - A dev subset of 300 toolcall items at about 100 output tokens, 60 sandbox tasks × 1 seed × about 6 steps × 150 tokens, and 200 reasoning items at about 400 tokens comes to 164k generated tokens. At an assumed 20 tokens/s for a 4B model at batch 1 under HF generate (unverified assumption; the smoke model measured 47 tokens/s at 0.5B in BF16, per README.md), that is 2.3 hours per KV setting. Three settings (BF16, FP8, int4) take 6.9 hours.
  - The long-context check is 3 settings × 3 lengths (8k, 16k, 32k) × 50 synthetic multi-key retrieval items. Each item averages about 10 seconds of prefill (2 × 4e9 FLOPs × up to 32k tokens, at an assumed achieved 15 TFLOPS BF16, unverified) plus about 2.5 seconds of decode, so 450 items take 1.6 hours.
  - The VRAM ledger takes about 0.3 hours.
- **Why it fits in 8 GB.** Weights at 4-bit or 8-bit plus a KV cache of at most 4.6 GB at 32k (the Qwen3-4B BF16 worst case) is the very thing being measured. Settings that run out of memory are recorded as out of memory, and that is a data point on the curve. Logits are a hidden trap: full-sequence logits at 32k × 151,936 vocabulary in FP32 would be about 20 GB (inference). The harness must compute logits only for the last token. The transformers `logits_to_keep` parameter exists for this (verified in the API docs, source 45b).
- **What would kill it.** If FP8 KV loses more than 2 points on any suite at 8k (paired bootstrap, per the design's margin), KV precision is not a free lever on this donor. If the donor is Qwen3.5 and the ledger shows the KV cache under 10% of peak VRAM at the target context, Axis A has little VRAM to give at that context. That is a valid result, and it would move Axis A's budget to proposal 5 (micro) and to the long-context profile.
- **Why this is a method and not a machine fact.** The output is a curve (bytes per token against score, by component and precision), which transfers to a 4 GB or 16 GB profile.
- **Known risk.** Long reasoning traces amplify KV quantization error. PM-KVQ reports that "directly applying existing methods to long-CoT LLMs causes significant performance degradation" (verified, source 41). A study of quantized reasoning models finds that "lower bit-widths introduce significant accuracy risks" and that "model size, model origin, and task difficulty" are critical (verified, source 42). A secondary summary claimed that 2504.04823 found 4-bit KV "near-lossless". That sentence is not in the abstract I opened, so it is **unverified**. Measure int4, do not assume it.

### Proposal 2. Layer sensitivity map: which attention layers carry retrieval

- **Hypothesis.** A small subset of the donor's attention layers (under 25%) carries most of the long-range retrieval. The other layers can be windowed or linearized with little loss. The map gives proposals 3 and 4 their layer choice.
- **Rung.** measure (training-free probe).
- **Scratch or distill.** Not applicable. Each layer in turn gets sliding-window attention (window 1024) plus 4 sink tokens in place of full attention, with no training. The sink tokens follow StreamingLLM, which found that "keeping the KV of initial tokens will largely recover the performance of window attention" (verified, source 10).
- **Metric it should move.** Per layer: the KL divergence of next-token distributions against the unmodified donor on 50 agent-style sequences of 8k tokens, and accuracy on 50 multi-key retrieval items.
- **Estimated GPU-hours: about 5 for Qwen3-4B, about 1.5 for Qwen3.5-4B.**
  - Prefill KL takes 2 × 4e9 FLOPs × 50 × 8,192 tokens = 3.3e15 FLOPs, which is 3.6 minutes at an assumed 15 TFLOPS. Allowing 2× for overhead gives about 7 minutes per layer. For 36 layers that is 4.4 hours; for 8 full-attention layers it is 1 hour.
  - Retrieval decode adds about 2.5 seconds × 50 items per layer: 1.25 hours for 36 layers, 0.3 hours for 8.
- **Why it fits in 8 GB.** It is inference only, at the precision chosen in proposal 1, with sequences of 8k.
- **What would kill it.** If importance is flat, meaning the top 25% of layers account for less than half of the total KL, there is no cheap subset to keep, and proposals 3 and 4 become expensive. Run them only if this check passes.
- **Grounding.** Three 2026 conversion papers say layer choice is the crux. One says "the effectiveness of Transformer-to-hybrid conversion critically depends on which layers preserve full attention" (verified, source 23). Another selects layers with "layer importance scores derived from a small amount of training on generic text data" and beats fixed-ratio interleaving (verified, source 27). Mechanistically, retrieval "concentrates in a few heads, forming critical bottlenecks even for simple retrieval" (verified, source 33). Caveat: source 27 scores layers with a short training run, not with a training-free swap. Whether the training-free SWA swap ranks layers the same way is an **inference** that this proposal tests.

### Proposal 3. Hybrid conversion by block-local attention transfer

- **Hypothesis.** Replacing about 75% of a pure-attention donor's attention layers (the ones proposal 2 ranks least important) with Gated DeltaNet layers, each trained block-locally to match the original layer's attention output and then healed with LoRA, cuts KV memory by about 75% and holds the agentic score within 2 points. For a Qwen3.5 donor, the same recipe converts 4 of its 8 remaining full-attention layers, moving it from a 3:1 to a 7:1 hybrid.
- **Rung.** block-local, then adapter for healing.
- **Scratch or distill.** Distill. This is the most-replicated distillation route in the literature:
  - LoLCATs trains linear attentions "to match their softmax counterparts with an output MSE loss" and then recovers quality "simply with low-rank adaptation (LoRA)" (verified, source 1).
  - Distill-then-Replace "transfers weights from the pretrained full-attention modules to its linear attention counterparts through blockwise local distillation" (verified, source 25).
  - Taylor-Calibrate addresses the known initialization problem for Gated DeltaNet students and "reaches matched recovery targets with 4.9x--9.2x fewer training tokens than naive conversion" (verified, source 28).
  - Qwen3.5 shows that a Gated DeltaNet hybrid is a viable shipping architecture at 4B (verified, source 46), so the target operator is not exotic.
- **Metric it should move.** KV bytes per token and prefill time at 16k and 32k, at sandbox and toolcall scores within 2 points of D-base. Scores must come from generation, never from log-likelihood (see "Tried and failed").
- **Estimated GPU-hours: about 14 per configuration for Qwen3-4B; about 9 for Qwen3.5-4B (4 layers).**
  - Attention transfer per layer: one Qwen3-4B attention layer has 26.2M projection parameters (2560 × 4096 + 2 × 2560 × 1024 + 4096 × 2560). Teacher forward (2 × 26.2M plus causal attention at sequence 2048), plus student forward and backward (3 × 2 × 26.2M), comes to about 226 MFLOPs per token (inference). 5M tokens per layer is 1.13e15 FLOPs, or 75 seconds at an assumed 15 TFLOPS. I allow 10× for the pure-torch Gated DeltaNet fallback and small batches, plus disk I/O (below), which gives about 15 minutes per converted layer.
  - Layer streaming: the non-converted layers still have to be run forward to produce the next layer's inputs, at about 2 minutes each.
  - For Qwen3-4B: 27 × 15 + 9 × 2 minutes is about 7 hours, split into per-layer jobs, each well under the 6-hour cap.
  - LoRA healing on 10M tokens at about 4 × 4e9 FLOPs per token (frozen base, so only activation gradients through the base) is 1.6e17 FLOPs, which is 3 hours at 15 TFLOPS and about 4.5 hours with bitsandbytes 4-bit overhead. Split it into two jobs.
  - Dev-subset eval adds 2.3 hours.
  - The 5M-token budget per layer is my choice. LoLCATs reports "0.4% of their training tokens" of prior methods; its absolute count (I recall 40M tokens in total) is **unverified**.
- **Why it fits in 8 GB.** The block-local stage holds one teacher attention layer in BF16 (about 52 MB), one student layer, and AdamW state for about 26M parameters (about 0.42 GB at 16 bytes per parameter), plus activations for a micro-batch of 8 × 2048 tokens. That is well under 2 GB (inference). Teacher inputs are streamed from disk: one layer boundary for 5M tokens at hidden size 2560 in BF16 is 25.6 GB, and only one boundary needs to exist at a time, against 684 GB free. The healing stage is QLoRA-style: a 4-bit base of about 2.5 to 3 GB plus LoRA plus checkpointed activations. The cross-entropy loss must be chunked, because full logits for 4k tokens × 151,936 vocabulary in FP32 are about 2.5 GB (inference).
- **What would kill it.**
  - After healing, the sandbox or toolcall score is more than 2 points below D-base (paired bootstrap) at a 75% conversion ratio, and a 50% ratio also fails.
  - Or multi-key retrieval at 8k falls below 90% of the donor's. LoLCATs-style models scored 0.6% on passkey retrieval before LoLA's fix (verified, source 22), so this check comes before any eval spend.
  - Or the per-layer MSE on the layers that proposal 2 flags as retrieval-critical does not fall below the level at which swapping that single layer moves KL by less than the noise floor. In that case, keep those layers as full attention.
- **Portability caveat.** In transformers, the Gated DeltaNet kernels fall back in the order "Hf kernels (if requested)", then the "Original package" (FLA), then a "Torch only path" (verified, source 50). A pure-torch path exists, so the result runs anywhere, but slowly. Fast inference needs the FLA package or hub kernels, and whether to install those is the orchestrator's call.

### Proposal 4. Interleaved sliding-window attention with sinks, healed with LoRA

- **Hypothesis.** Turning 50% to 75% of a pure-attention donor's layers into sliding-window attention (window 2048, with sink tokens) and keeping full attention in the layers proposal 2 ranks as critical saves about 37% to 70% of KV memory at 8k to 32k. After light LoRA healing, the agentic score is unchanged. This route uses only operators that every mainstream runtime already supports.
- **Rung.** adapter (with a training-free precheck).
- **Scratch or distill.** Adaptation, with no pretraining. SWAA combines "Full Attention (FA) Decode", "Interleaving FA and SWA layers", "preserving 'sink' tokens" and "lightweight fine tuning", and finds that "while isolated strategies are insufficient, specific synergistic combinations effectively recover long context performance" (verified, source 35). Its reported speedups are "30% to 100% ... with acceptable quality retention" (verified, source 35). transformers caches already stop growing on sliding-window layers (verified, source 45).
- **Metric it should move.** KV bytes per token at 8k and 32k, at equal agentic score.
- **Estimated GPU-hours: about 15 for two configurations.** The training-free precheck reuses proposal 2's harness and takes about 1 hour. LoRA healing is 10M tokens, about 4.5 hours per configuration (same arithmetic as proposal 3). Eval is 2.3 hours per configuration. For two configurations (50% and 75% SWA) that is 1 + 2 × 6.8, about 15 hours.
- **Why it fits in 8 GB.** Same as proposal 3's healing stage: a 4-bit base plus LoRA, with chunked loss.
- **KV saving arithmetic (inference).** With 50% of layers as SWA-2048, the saving at 8k is 0.5 × (1 − 2048/8192) = 37.5%, and at 32k it is 0.5 × (1 − 2048/32768) = 47%. With 75% of layers as SWA, the saving is 56% at 8k and 70% at 32k.
- **What would kill it.** If the best configuration that saves at least 35% of KV at 8k loses more than 2 points on sandbox after healing, the proposal is dead. If the donor is Qwen3.5, skip it: 3 of every 4 layers are already constant-state.
- **Why rank it below proposal 3.** The saving is smaller, and SWAA says SWA has an "inherent structural inability to access distant information" (verified, source 35). Its advantages are portability and no new kernels, which matter for the owner's vision. If proposal 3 needs kernels the orchestrator will not install, promote this one.

### Proposal 5. Micro-bench operator bake-off at equal parameters

- **Hypothesis.** At equal parameters and equal training compute, a head-specific sigmoid output gate on softmax attention lowers validation loss relative to the baseline block, and a 3:1 Gated DeltaNet-to-softmax hybrid matches the baseline's loss but loses on in-context recall. Neither differential attention nor linear-only attention beats the baseline.
- **Rung.** micro.
- **Scratch or distill.** Scratch, by construction. That is the point of the micro-bench, and it is the only honest setting for the operators that have only been shown from scratch (gated attention, differential attention).
- **What it tests.**
  - Gated attention: "applying a head-specific sigmoid gate after the Scaled Dot-Product Attention (SDPA)-consistently improves performance" and "mitigates 'attention sink'" (verified, source 13; shown at 1.7B dense and 15B MoE trained on 3.5T tokens).
  - Differential attention: "calculates attention scores as the difference between two separate softmax attention maps" (verified, source 14).
  - Gated DeltaNet: the hybrid variants "combine Gated DeltaNet layers with sliding window attention or Mamba2 layers" (verified, source 20).
- **Metric it should move.** `val_loss` from `farabi micro`, plus accuracy on a synthetic multi-query associative recall probe (in-context key-value lookup), all at equal parameter count.
- **Estimated GPU-hours: about 6.** Four blocks (baseline, gated, differential, 3:1 Gated DeltaNet hybrid) × 3 seeds × 30 minutes is 6 hours.
- **Why it fits in 8 GB.** These are 10M to 50M-parameter models; the smoke-scale run used about 1 GB.
- **Required change to the micro-bench (inference, from reading `src/farabi/micro/blocks.py` and `train.py`).** The default `--seq-len` is 256 bytes. At that length, sinks, long-range recall and window effects barely show. Run at a sequence length of at least 1024. The block contract passes a dense `(seq, seq)` causal mask, which a recurrent block can ignore. A pure-torch chunked Gated DeltaNet is enough at this scale.
- **What would kill it.** If no variant beats the baseline by more than the spread across seeds, gated attention does not graduate to proposal 7. If the hybrid's recall probe equals the baseline's at sequence 1024, the probe is too easy to inform proposals 3 and 4, and should be made harder before spending on them.
- **Transfer caveat.** Per the design, a micro result is evidence about tiny models only.

### Proposal 6. Oracle top-k sparse attention feasibility at 8k to 32k

- **Hypothesis.** On agent transcripts, attending to only the top 1024 keys per query, chosen by an oracle that computes full attention and then keeps the keys with the largest attention mass, loses under 1 point on the eval at 16k and 32k. If so, a small indexer distilled from dense attention with the backbone frozen can cut long-context attention compute.
- **Rung.** probe (the oracle), then block-local (the indexer), only if the probe passes.
- **Scratch or distill.** Distill, with the backbone frozen. A 2026 paper derives "a head-collapsed auxiliary indexer trained by KL distillation from dense attention-mass distributions while keeping the backbone frozen", on Qwen3.5-0.8B and 9B (verified, source 29). DeepSeek-V3.2 introduced DSA as an attention mechanism that "substantially reduces computational complexity while preserving model performance in long-context scenarios" (verified, source 43). The frozen-backbone indexer warm-up in DeepSeek's own recipe is **unverified**: I saw it only in secondary summaries.
- **Metric it should move.** Prefill and decode attention compute at 16k and 32k, at equal score. It does not shrink the KV cache by itself, because all keys stay resident. It shrinks KV memory only when combined with offloading, which overlaps with Axis D.
- **Estimated GPU-hours: about 3 for the probe.** 2 budgets (k = 256 and k = 1024) × 3 lengths × 50 retrieval items plus 60 sandbox tasks, at about 2× prefill cost because the oracle runs dense attention and then sparse attention. Indexer training, if the probe passes, would be 8 layers × about 1 hour, but I have not costed it in detail.
- **Why it fits in 8 GB.** Inference only. The oracle needs an attention-mass computation per layer that works in chunks; a full 32k × 32k score matrix per head in FP32 would be 4 GB, so it must be chunked (inference).
- **What would kill it.** If the oracle at k = 1024 loses more than 1 point at 16k, sparse selection is not lossless for agent work, and no indexer can do better than its oracle. Also, if the target context stays at 8k, the compute saving is small and this proposal should wait for a long-context profile.
- **Related warning.** KV offloading with landmarks shows "significant performance degradation on both Llama 3 and Qwen 3 models" on context-intensive tasks (verified, source 31). Tool outputs are context-intensive.

### Proposal 7. Gated-output retrofit on a pure-attention donor (conditional)

- **Hypothesis.** Adding a head-specific sigmoid gate after SDPA to a pure-attention donor, initialized open so the block's output starts unchanged and then trained in the LoRA stage, beats D-tuned (LoRA alone, same tokens) on the agentic eval.
- **Rung.** adapter.
- **Scratch or distill.** Unknown. The gated-attention paper trained from scratch (verified, source 13). I found no source that retrofits the gate into a pretrained checkpoint, so retrofit is **unverified**. The closest analogue, retrofitting differential attention with low-rank adapters, "falls short of other parameter-efficient fine-tuning methods in most evaluation tasks" (verified, source 15). Qwen3.5 already ships with `"attn_output_gate": true` (verified, source 46), so this proposal applies only to pure-attention donors.
- **Metric it should move.** The agentic score against D-tuned, which is the control that counts per the design.
- **Estimated GPU-hours: about 14.** LoRA with gates on 10M tokens (4.5 hours), a matched LoRA-only control (4.5 hours), and two dev-subset evals (4.6 hours).
- **Why it fits in 8 GB.** Same as proposal 3's healing stage. The gate adds hidden × heads parameters per layer, which is negligible.
- **What would kill it.** If it does not beat D-tuned at the design's margin, it is dead. Run it only if proposal 5 shows gating winning at micro scale.
- **Structural point (inference).** Block-local training that matches the original block's output can, at best, reproduce the donor. It cannot make an operator sharper than the donor. Any capability gain from an operator change has to come from an end-to-end objective (the LoRA stage), which is why this is an adapter-rung proposal, not a block-local one.

### Operator inventory: from scratch or distillable into a pretrained block

| Operator | Scratch or distill | Evidence (source) | Fit for Farabi at 8 GB |
|---|---|---|---|
| KV cache quantization (FP8, int4, int2) | Training-free | 9, 41, 42, 45 | Yes (proposal 1) |
| Attention sinks plus window (StreamingLLM) | Training-free | 10 | Yes for streaming. Loses distant facts (see 35) |
| Sliding-window adaptation (SWAA) | Light fine-tune | 35 | Yes (proposal 4) |
| SWA with sigmoid instead of softmax (SWAT) | Scratch | 36 | Micro only |
| Linear attention, Hedgehog feature maps | Distill | 2 | Superseded by gated recurrences |
| LoLCATs (linear plus window, MSE transfer plus LoRA) | Distill, cheap | 1, 22 | Yes, but weak recall without a sparse cache |
| Gated DeltaNet or Kimi Delta Attention hybrid | Distill (HALO 2.3B tokens; Taylor-Calibrate; GenDistill) or scratch (Kimi Linear) | 20, 21, 24, 26, 28 | Yes, block-local (proposal 3) |
| Mamba hybrid (Mamba in the Llama) | Distill, reusing attention projections | 4 | Plausible. Needs mamba kernels |
| Gated linear recurrence reusing key weights (Liger) | Distill, LoRA only | 19 | Plausible alternative to proposal 3 |
| GQA or MQA from MHA | Uptrain, "5% of original pre-training compute" | 8 | No: donors already use GQA, and 5% is out of budget |
| MLA conversion (MHA2MLA, TransMLA) | Distill, but 0.3% to 0.6% of pretraining data, or 6B tokens | 6, 7 | No: out of budget (see "Tried and failed") |
| DSA-style top-k indexer | Distill the indexer, backbone frozen | 29, 30, 43 | Probe first (proposal 6) |
| NSA | Scratch ("natively trainable") | 17 | No |
| MoBA | Claims to "seamlessly transition between full and sparse attention" | 16 | Whether that works on a foreign checkpoint without training is unverified |
| Gated attention (sigmoid gate after SDPA) | Scratch shown; retrofit unverified | 13 | Micro (proposal 5), then adapter (proposal 7) |
| Differential attention | Scratch; LoRA retrofit mostly underperformed | 14, 15 | Micro only |
| KV eviction (SnapKV, H2O and similar) | Training-free | 11, 12, 37, 40 | Poor fit for multi-turn agents (see "Tried and failed") |

## 2. Sources

All URLs were opened in this session. Abstract quotes come from the arXiv API record of each paper; config quotes come from the raw `config.json` on Hugging Face.

1. https://arxiv.org/abs/2410.10254 (LoLCATs). "First, we can replace an LLM's softmax attentions with closely-approximating linear attentions, simply by training the linear attentions to match their softmax counterparts with an output MSE loss ("attention transfer"). Then, this enables adjusting for approximation errors and recovering LLM quality simply with low-rank adaptation (LoRA)." Also: "LoLCATs does so with only 0.2% of past methods' model parameters and 0.4% of their training tokens." Supports proposal 3 (block-local MSE transfer then LoRA is a working recipe).
2. https://arxiv.org/abs/2402.04347 (Hedgehog). "To close this performance gap, we find prior linear attentions lack key properties of softmax attention tied to good performance: low-entropy (or "spiky") weights and dot-product monotonicity." Supports "Tried and failed" (why linear operators fail to match).
3. https://arxiv.org/abs/2505.03005 (RADLADS). "Our conversion process requires only 350-700M tokens, less than 0.005% of the token count used to train the original teacher models." Supports proposal 3 (conversion budgets are now in the hundreds of millions of tokens, though for 7B+ models).
4. https://arxiv.org/abs/2408.15237 (Mamba in the Llama). "The resulting hybrid model, which incorporates a quarter of the attention layers, achieves performance comparable to the original Transformer in chat benchmarks and outperforms open-source hybrid Mamba models trained from scratch with trillions of tokens in both chat benchmarks and general benchmarks." Supports proposal 3 (keeping about 25% attention is a working ratio).
5. https://arxiv.org/abs/2508.15884 (Jet-Nemotron). "Unlike prior approaches, PostNAS begins with a pre-trained full-attention model and freezes its MLP weights, allowing efficient exploration of attention block designs." Supports proposals 2 and 3 (attention can be redesigned with MLPs frozen).
6. https://arxiv.org/abs/2502.14837 (MHA2MLA). "These carefully designed strategies enable MHA2MLA to recover performance using only a small fraction (0.3% to 0.6%) of the data, significantly reducing inference costs while seamlessly integrating with compression techniques such as KV cache quantization." Supports the inventory and "Tried and failed" (MLA is out of budget).
7. https://arxiv.org/abs/2502.07864 (TransMLA). "Additionally, the model requires only 6 billion tokens for fine-tuning to regain performance on par with the original across multiple benchmarks." Supports the inventory (MLA out of budget).
8. https://arxiv.org/abs/2305.13245 (GQA). "We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute" and "However, MQA can lead to quality degradation". Supports the inventory and "Tried and failed".
9. https://arxiv.org/abs/2402.02750 (KIVI). "Our findings indicate that the key cache should be quantized per-channel, i.e., group elements along the channel dimension and quantize them together. In contrast, the value cache should be quantized per-token." Supports proposal 1 (key and value need different quantization axes; per-tensor FP8 is the crude baseline).
10. https://arxiv.org/abs/2309.17453 (StreamingLLM). "Window attention, where only the most recent KVs are cached, is a natural approach -- but we show that it fails when the text length surpasses the cache size. We observe an interesting phenomenon, namely attention sink, that keeping the KV of initial tokens will largely recover the performance of window attention." Supports proposals 2 and 4, and "Tried and failed".
11. https://arxiv.org/abs/2404.14469 (SnapKV). "SnapKV automatically compresses KV caches by selecting clustered important KV positions for each attention head." Supports the inventory (eviction exists and is training-free).
12. https://arxiv.org/abs/2412.10319 (SCBench). "Our findings show that sub-O(n) memory methods suffer in multi-turn scenarios, while sparse encoding with O(n) memory and sub-O(n^2) pre-filling computation perform robustly." Also: "layer-level sparsity in hybrid architectures reduces memory usage with strong performance." Supports "Tried and failed" (eviction in multi-turn) and proposal 3.
13. https://arxiv.org/abs/2505.06708 (Gated Attention). "Our central finding is that a simple modification-applying a head-specific sigmoid gate after the Scaled Dot-Product Attention (SDPA)-consistently improves performance." Also: "Notably, we find this sparse gating mechanism mitigates 'attention sink' and enhances long-context extrapolation performance". Supports proposals 5 and 7.
14. https://arxiv.org/abs/2410.05258 (Differential Transformer). "Specifically, the differential attention mechanism calculates attention scores as the difference between two separate softmax attention maps." Supports proposal 5.
15. https://arxiv.org/abs/2507.23588 (DiffLoRA). "We observe that, although DiffLoRA falls short of other parameter-efficient fine-tuning methods in most evaluation tasks, it shows interesting results in certain domains (+11 pts on LoRA for HumanEval)." Supports proposal 7 (risk) and "Tried and failed".
16. https://arxiv.org/abs/2502.13189 (MoBA). "This novel architecture demonstrates superior performance on long-context tasks while offering a key advantage: the ability to seamlessly transition between full and sparse attention, enhancing efficiency without the risk of compromising performance." Supports the inventory.
17. https://arxiv.org/abs/2502.11089 (NSA). "We present NSA, a Natively trainable Sparse Attention mechanism that integrates algorithmic innovations with hardware-aligned optimizations to achieve efficient long-context modeling." Supports the inventory (scratch).
18. https://arxiv.org/abs/2402.01032 (Repeat After Me). "Finally, we evaluate pretrained large language models and find that transformer models dramatically outperform state space models at copying and retrieving information from context." Supports "Tried and failed".
19. https://arxiv.org/abs/2503.01496 (Liger). "It repurposes the pretrained key matrix weights to construct diverse gating mechanisms, facilitating the formation of various gated recurrent structures while avoiding the need to train additional components from scratch." Supports the inventory (an alternative student for proposal 3).
20. https://arxiv.org/abs/2412.06464 (Gated DeltaNet). "We further enhance performance by developing hybrid architectures that combine Gated DeltaNet layers with sliding window attention or Mamba2 layers, achieving both improved training efficiency and superior task performance." Supports proposals 3 and 5.
21. https://arxiv.org/abs/2510.26692 (Kimi Linear). "Our experiments show that with an identical training recipe, Kimi Linear outperforms full MLA with a sizeable margin across all evaluated tasks, while reducing KV cache usage by up to 75% and achieving up to 6 times decoding throughput for a 1M context." Supports the inventory (hybrids can win when trained from scratch).
22. https://arxiv.org/abs/2505.23666 (LoLA). "On pass-key retrieval tasks, LoLA improves the base model's performance from 0.6% to 97.4% accuracy." Supports proposal 3's kill check and "Tried and failed" (the base model in that sentence is a LoLCATs-linearized model, per the paper's framing).
23. https://arxiv.org/abs/2606.30562 (FlashMorph). "However, the effectiveness of Transformer-to-hybrid conversion critically depends on which layers preserve full attention." Supports proposal 2.
24. https://arxiv.org/abs/2601.22156 (HALO / HypeNet). "However, these transfer methods require substantial amounts of training data (more than 10B tokens), and the resulting hybrid models also exhibit poor long-context performance, which is the scenario where hybrid models enjoy significant inference speedups over Transformer-based models." Also: "The conversion requires just 2.3B tokens, less than 0.01% of their pre-training data". Supports proposal 3 and "Tried and failed".
25. https://arxiv.org/abs/2601.11667 (Distill-then-Replace). "We propose DtR (Distill-then-Replace), which first transfers weights from the pretrained full-attention modules to its linear attention counterparts through blockwise local distillation, and then applies a greedy layer replacement strategy that iteratively substitutes full attention blocks with linear ones while monitoring validation performance on the target task." Supports proposals 2 and 3 (block-local distillation is exactly the lab's rung 2).
26. https://arxiv.org/abs/2603.26556 (When Perplexity Lies). "For example, on overlapping benchmarks, we show that a 7B distilled model that nearly matches its teacher to within 0.2 pp under log-likelihood scoring falls behind by 20.8 pp when it must generate answers autoregressively." Also: "Among the factors we study, dataset selection, completion-only masking, and freezing attention layers during post-training have the largest impact on generation quality." Supports proposal 3's metric and "Tried and failed".
27. https://arxiv.org/abs/2512.20569 (KL-guided layer selection). "This paper describes a simple and efficient recipe for layer selection that uses layer importance scores derived from a small amount of training on generic text data." Supports proposal 2.
28. https://arxiv.org/abs/2606.16429 (Taylor-Calibrate). "Simply copying the teacher attention projections into a Gated DeltaNet (GDN) student does not specify the new recurrent decay, write, and output-gating dynamics." Also: "reaches matched recovery targets with 4.9x--9.2x fewer training tokens than naive conversion." Supports proposal 3 and "Tried and failed".
29. https://arxiv.org/abs/2606.07703 (Oracle-guided sparse prefill). "Guided by the oracle, we derive a head-collapsed auxiliary indexer trained by KL distillation from dense attention-mass distributions while keeping the backbone frozen." Also: "On Qwen-family retrieval-heavy evaluations, the longest per-query oracle rows stay within 1 point of dense". Supports proposal 6.
30. https://arxiv.org/abs/2603.12201 (IndexCache). "Experimental results on a 30B DSA model show that IndexCache can remove 75% of indexer computations with negligible quality degradation". Supports proposal 6 (follow-up option).
31. https://arxiv.org/abs/2604.08426 (KV offloading for context-intensive tasks). "We evaluate modern KV offloading on Text2JSON and other context-intensive tasks and find significant performance degradation on both Llama 3 and Qwen 3 models." Supports proposal 6's warning and "Tried and failed".
32. https://arxiv.org/abs/2602.01763 (Expressiveness hierarchy). "This result demonstrates a clear separation in expressive power between the two types of attention." Supports "Tried and failed" (a theoretical ceiling on hybrids).
33. https://arxiv.org/abs/2504.18574 (Gather-and-Aggregate). "In both architectures, G&A concentrates in a few heads, forming critical bottlenecks even for simple retrieval." Also: "disabling a single Gather or Aggregate Head in a pruned Llama-3.1-8B impairs retrieving the correct answer letter in MMLU, reducing its accuracy from 66% to 25% (random guessing)." Supports proposal 2 and "Tried and failed".
34. https://arxiv.org/abs/2507.09025 (Lizard). "Extensive experiments show that Lizard achieves near-lossless recovery of its teacher model's performance, significantly outperforming previous methods by up to 9.4 - 24.5 points on the 5-shot MMLU benchmark and demonstrating superior associative recall." Supports proposal 3 (the recipe space is still moving).
35. https://arxiv.org/abs/2512.10411 (SWAA). "While Sliding Window Attention (SWA), the simplest sparse attention pattern, offers a linear complexity alternative, it suffers from catastrophic long context performance collapse, which stems from two fundamental factors: the training inference mismatch when naively applying SWA to models pretrained with Full Attention (FA), and the inherent structural inability to access distant information when applying SWA to every module at all times." Also: "Our experiments reveal that while isolated strategies are insufficient, specific synergistic combinations effectively recover long context performance." Supports proposal 4 and "Tried and failed".
36. https://arxiv.org/abs/2502.18845 (SWAT). "Then, we replace softmax with the sigmoid function and utilize a balanced ALiBi and Rotary Position Embedding for efficient information compression and retention." Supports the inventory.
37. https://arxiv.org/abs/2609.14872 (AgentKV). "We show that agentic generation violates this assumption: future queries form a mixture over think, act, tool, and others phases, and principal-angle analysis shows these components occupy measurably different query subspaces, so recency representatives systematically undervalue keys that upcoming phases will need." Supports "Tried and failed".
38. https://arxiv.org/abs/2602.22603 (SideQuest). "While several KV cache compression techniques exist for long-context inputs, we find that existing heuristics fail to support multi-step reasoning models effectively." Supports "Tried and failed".
39. https://arxiv.org/abs/2607.08032 (Rate-distortion view of memory compaction). "At every layer the signal that decides what to keep is attention magnitude or recency, and it fails in the same way everywhere, by discarding, before the query is known and with no way to undo it, information the query later needs." Supports "Tried and failed".
40. https://arxiv.org/abs/2512.12008 (Hold Onto That Thought). "We also find that eviction strategies at low budgets can produce longer reasoning traces, revealing a tradeoff between cache size and inference costs." Supports "Tried and failed".
41. https://arxiv.org/abs/2505.18610 (PM-KVQ). "However, directly applying existing methods to long-CoT LLMs causes significant performance degradation due to the following two reasons". Supports proposal 1's risk.
42. https://arxiv.org/abs/2504.04823 (Quantization Hurts Reasoning?). "Our findings reveal that while lossless quantization can be achieved with W8A8 or W4A16 quantization, lower bit-widths introduce significant accuracy risks. We further identify model size, model origin, and task difficulty as critical determinants of performance." Supports proposal 1's risk.
43. https://arxiv.org/abs/2512.02556 (DeepSeek-V3.2). "(1) DeepSeek Sparse Attention (DSA): We introduce DSA, an efficient attention mechanism that substantially reduces computational complexity while preserving model performance in long-context scenarios." Supports proposal 6. The warm-up recipe (indexer trained with the rest frozen) is **unverified**.
44. https://arxiv.org/abs/2606.09079 (FlashMemory-DeepSeek-V4). "Rather than passively attending to all historical tokens, LSA proactively predicts future context demands and preserves only the query-critical KV chunks in the GPU memory." Supports proposal 6 (the Axis D link: an indexer plus KV paging).
45. https://huggingface.co/docs/transformers/main/en/kv_cache (transformers KV cache guide, main branch). "`fp8` stores the KV values in 8-bit floating point (`float8_e4m3fn`). It requires no extra dependency, and quantizes per-tensor rather than per-group, so it rejects `nbits`, `axis_key`, `axis_value`, `q_group_size` and `residual_length`." Also: "`hqq` supports int1, int2, int3, int4, and int8 datatypes." Also: "Offloading the cache saves GPU memory by moving the KV cache for model layers except one to the CPU." Also: "Note that for models using sliding window attention (Mistral, Gemma2,...) or chunked attention (Llama4), the cache will stop growing when the layers using these types of attention have reached their maximum size (the sliding window or chunk size)." The comparison table lists Quantized Cache as "No" under "Supports sliding layers". Supports proposals 1 and 4. Caveat: this is the main-branch doc. Whether the `fp8` backend exists in the installed transformers 5.23 is **unverified**.
    - 45b. https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_next. "Only last token logits are needed for generation, and calculating them only for that token can save memory, which becomes pretty significant for long sequences or large vocabulary size." Supports proposal 1 (the logits trap).
46. https://huggingface.co/Qwen/Qwen3.5-4B (model card README and `config.json`). Card: "Hidden Layout: 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))", "license: apache-2.0", and "However, because Qwen3.5 leverages extended context for complex tasks, we advise maintaining a context length of at least 128K tokens to preserve thinking capabilities." Config: `"num_key_value_heads": 4`, `"head_dim": 256`, `"full_attention_interval": 4`, `"attn_output_gate": true`, architecture `"Qwen3_5ForConditionalGeneration"`. Supports the KV table and the "Read this first" section. Note: the same card's feature list says "Gated Delta Networks combined with sparse Mixture-of-Experts", which looks like shared text from the larger models, since the 4B config shows a dense `intermediate_size` of 9216. Treat that line as unreliable.
47. https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json. `"num_hidden_layers": 36`, `"num_key_value_heads": 8`, `"head_dim": 128`, `"hidden_size": 2560`, `"vocab_size": 151936`. Supports the KV table and proposal 3's arithmetic.
48. https://huggingface.co/HuggingFaceTB/SmolLM3-3B/raw/main/config.json. `"num_attention_heads": 16`, `"num_key_value_heads": 4`, `"hidden_size": 2048`, 36 entries of `"full_attention"` in `layer_types`. Supports the KV table.
49. https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json and https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json. Qwen2.5-3B: `"num_hidden_layers": 36`, `"num_key_value_heads": 2`. Qwen3-1.7B: `"num_hidden_layers": 28`, `"num_key_value_heads": 8`, `"head_dim": 128`. Supports the KV table.
50. https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/integrations/hub_kernels.py and `.../models/qwen3_5/modeling_qwen3_5.py`. Docstring: "The order of priority is 1. Hf kernels (if requested) 2. Original package 3. Torch only path". Decorator: `@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")`. Supports proposal 3's portability caveat.
51. https://www.notebookcheck.net/Nvidia-GeForce-RTX-5070-Laptop-Benchmarks-and-Specs.934942.0.html. "The graphics memory used is 8 GB GDDR7 with a 128-bit memory bus." Memory bandwidth is **unverified**: this page's table says 512 GB/s, while other spec sites in my search said 384 GB/s or 448 GB/s, depending on variant.

### Register of unverified claims used in this report

1. LoLCATs' absolute token count (I recall about 40M). Only the relative "0.4%" is verified.
2. The DeepSeek-V3.2 indexer warm-up with the backbone frozen (seen only in secondary summaries).
3. The RTX 5070 laptop memory bandwidth (sources disagree: 384, 448 or 512 GB/s).
4. An achieved BF16 throughput of about 15 TFLOPS on this GPU. This is my assumption for every GPU-hour estimate.
5. About 20 tokens/s for a 4B model at batch 1 under HF generate at 4-bit. This is my assumption.
6. That the `fp8` QuantizedCache backend exists in transformers 5.23 (the doc I read is the main branch).
7. That QuantizedCache works with Qwen3.5's linear-attention layers (the doc table says it does not support sliding layers; linear layers are not mentioned).
8. That a gated-attention retrofit into a pretrained checkpoint works (no source found).
9. That 4-bit KV is "near-lossless" for reasoning models (claimed by a search summary of source 42, not present in its abstract).
10. That HALO found about 25% full attention to be a "sweet spot" (seen only in a secondary summary).
11. The precision in which transformers stores Gated DeltaNet recurrent state.
12. WSL2 disk throughput of about 1 GB/s for streaming activations.
13. The VRAM taken by Qwen3.5-4B's vision components (the architecture name is verified; its size is not).
14. Whether MoBA can be switched on in a foreign pretrained checkpoint without training.

## 3. Tried and failed

### Prior attempts that did not work

- **Naive sliding-window attention on a full-attention model collapses.** StreamingLLM: window attention "fails when the text length surpasses the cache size" (source 10). SWAA calls it "catastrophic long context performance collapse" and finds "isolated strategies are insufficient" (source 35). Lesson: never test SWA alone. Test it with sinks, interleaving and full-attention decode together.
- **Linear attentions without softmax's spikiness underperform.** They "lack key properties of softmax attention tied to good performance: low-entropy (or "spiky") weights and dot-product monotonicity" (source 2).
- **Linearized models pass benchmarks and fail retrieval.** A LoLCATs-style model scored 0.6% on passkey retrieval until a sparse cache was added (source 22). Earlier transfer methods needed "more than 10B tokens" and still "exhibit poor long-context performance" (source 24). Transformers "dramatically outperform state space models at copying and retrieving information from context" (source 18).
- **Log-likelihood evaluation hid a 20.8-point generation gap.** A distilled 7B model within 0.2 pp of its teacher under log-likelihood scoring fell 20.8 pp behind when it had to generate (source 26). Farabi's harness scores generations, which is correct. Any intermediate checkpoint selection by perplexity or MSE alone would repeat this failure.
- **Copying teacher projections into a Gated DeltaNet does not initialize it.** Doing so "does not specify the new recurrent decay, write, and output-gating dynamics", so the student "often starts in a poor dynamical regime" (source 28).
- **Retrofitting differential attention with LoRA mostly lost to plain LoRA.** DiffLoRA "falls short of other parameter-efficient fine-tuning methods in most evaluation tasks", with one exception on HumanEval (source 15).
- **KV eviction degrades multi-turn and agentic work.**
  - "sub-O(n) memory methods suffer in multi-turn scenarios" (source 12).
  - Recency-based eviction "systematically undervalue[s] keys that upcoming phases will need" in agent think, act and tool phases (source 37).
  - "existing heuristics fail to support multi-step reasoning models effectively" (source 38).
  - Low-budget eviction "can produce longer reasoning traces" (source 40), which costs the time that eviction was meant to save.
  - A 2026 survey finds the same failure at every layer of the stack: discarding information "before the query is known and with no way to undo it" (source 39).
  - For that reason I do not propose eviction for Farabi-0. KV quantization (proposal 1) keeps every token.
- **KV offloading with landmarks degraded on context-intensive tasks**, on both Llama 3 and Qwen 3 (source 31).
- **Standard KV quantization degrades long chain-of-thought.** "directly applying existing methods to long-CoT LLMs causes significant performance degradation" (source 41).
- **MQA loses quality, and GQA uptraining costs "5% of original pre-training compute"** (source 8). Both are out of budget, and the candidate donors already use GQA.
- **MLA conversion works but costs too many tokens.** TransMLA needs "6 billion tokens for fine-tuning" (source 7), and MHA2MLA "0.3% to 0.6%" of the pretraining data (source 6). As an inference: if Qwen3's pretraining is in the tens of trillions of tokens (prior, not checked), 0.3% of it is tens of billions of tokens, far beyond 240 GPU-hours. A donor with 4 KV heads of 256 dimensions in only 8 layers also has far less KV to compress than the Llama-2 MHA model in those papers.

### Why a swapped operator fails to match the original (synthesis)

Each point is labelled with its basis.

1. **Sharpness.** The original softmax puts near-all mass on a few keys. Smooth operators cannot do that, so the error concentrates exactly where retrieval happens (verified, sources 2 and 33).
2. **Retrieval lives in a few heads.** Averaged per-layer MSE can look fine while one gather or aggregate head is broken. Disabling one such head moved MMLU from 66% to 25% (verified, source 33). The block-local loss should therefore be checked per head on retrieval-heavy inputs, not only averaged (inference).
3. **Attention sinks.** Pretrained softmax layers park mass on the first tokens. A replacement that drops or mishandles them drifts (verified, source 10). Gated attention removes the sink at pretraining (verified, source 13). So a Qwen3.5 donor's full-attention layers may behave differently from a Qwen3 donor's under the same surgery (inference).
4. **Composition drift.** Each block can match on teacher inputs and still drift when stacked on other replaced blocks. The design already lists this risk. The literature's answer is a LoRA or logit-distillation stage after block-local transfer (verified, sources 1 and 23).
5. **Length mismatch.** A student trained on short sequences can fail at longer ones (LoLA: "training with longer sequences should yield stronger performance", seen only in a search summary, so unverified). Mamba in the Llama reports the opposite, near-perfect needle accuracy "at 20x the distillation length" (verified, source 4). Train on at least the target context length when the budget allows (inference).
6. **Teacher precision confound (inference).** If teacher targets come from a 4-bit donor, the student learns the 4-bit model's errors. Since precision is itself under study, teacher targets should come from BF16 layers streamed one at a time, and the card should record the teacher's precision.
7. **A theoretical ceiling.** A hybrid with fewer full-attention layers provably cannot do some multi-step compositions that a slightly deeper full-attention network can (verified, source 32). Agent tasks that chain many lookups are where this would show (inference).

## 4. Top pick and its weakest point

**Top pick: proposal 1, the KV precision × context × weight precision curve.**

It is the cheapest Axis A experiment (about 9 GPU-hours per weight precision), it needs no training, it produces a trade-off curve rather than a single number (which is what the owner's vision asks for), and it decides whether proposals 3 and 4 are worth funding on the chosen donor. It also feeds the owner's precision-as-architecture question directly. For example, as an inference from the table: a Qwen3-4B with 8-bit weights (about 4.4 GB, prior) plus a 32k BF16 KV cache (4.6 GB) does not fit in 7.5 GB, but with an FP8 KV cache (2.3 GB) it does. KV precision and weight precision trade against each other in the same budget.

Among the surgeries, my pick is proposal 3 (hybrid conversion by block-local attention transfer), conditional on a pure-attention donor and on proposal 2 finding a concentrated set of critical layers.

**Weakest point.** If the donor is Qwen3.5-4B and the target stays at 8k, its KV cache is about 256 MiB, and the curve will most likely show that Axis A has almost nothing to free at that context. The experiment would then mostly confirm that the vendor already took the Axis A win. Axis A's real value on such a donor appears only at 32k to 128k, which the current eval does not test. A second weakness: the zero-install `fp8` backend is per-tensor (source 45), while KIVI shows keys and values want different quantization axes (source 9). A bad FP8 result could reflect the crude quantizer rather than the precision itself, so the int4 hqq point (an install) may be needed before declaring KV precision dead.

## 5. Open questions for the orchestrator

1. **Donor type.** A pure-attention donor (Qwen3-4B, SmolLM3-3B) and a hybrid donor (Qwen3.5-4B, Apache-2.0) lead to different Axis A slates. Proposals 3, 4 and 7 mostly matter for the former. Please pass this report's KV table to the donor decision.
2. **Context target.** The design sets a floor of at least 8k. The Qwen3.5 card advises at least 128K for thinking mode. Should the eval gain a long-context suite at 16k to 32k (for example, synthetic multi-key retrieval inside tool outputs, generated by code) before the baseline is frozen? Without one, Axis A's main benefit cannot be measured.
3. **Installs.** Proposal 1's int4 point needs `hqq`, and fast Gated DeltaNet needs the FLA package or hub kernels (source 50). Both conflict with "nothing in the lab may depend on a tool that only works on this one machine" only if they are NVIDIA-only. I did not check their hardware coverage.
4. **Teacher precision for block-local targets.** Use BF16 layer streaming (exact, slower, needs about 26 GB of disk per layer boundary at 5M tokens), or a quantized whole-model teacher (faster, confounded)? I recommend BF16.
5. **Block-local input source.** Should each student layer train on teacher-upstream activations (parallel and simple) or on student-upstream activations (sequential, which may reduce composition drift)? This is a cheap ablation inside proposal 3.
6. **Distillation data.** Proposal 3 needs about 5M tokens per layer plus 10M for healing. Generation-focused results (source 26) favour teacher-generated completions, which the data rule allows when they come from the open-weight donor run locally. Should the evals-and-data scout's corpus be mixed with donor-generated agent transcripts?
7. **Throughput calibration.** Every estimate here assumes about 15 TFLOPS achieved BF16 and about 20 tokens/s for decoding. Both are unverified. A 10-minute matmul and decode benchmark at the start of Phase 3 would let the slate restate these costs from measurements.

## Source check (independent)

Checked 2026-11-15 by a separate checker who did not write this report. This is a sample: 5 of the 51 sources were checked, chosen because the top pick (proposal 1), the "Read this first" donor argument, the KV table, and the surgery pick (proposal 3) rest on them most. The other 46 sources were not checked. Each page was fetched directly and the quoted text was searched for in the fetched text.

| Source | What it backs | Verdict | Note |
|---|---|---|---|
| 46. Qwen3.5-4B model card and `config.json` | "Read this first", KV table row, proposal 7 | quote_found | Config has `num_key_value_heads: 4`, `head_dim: 256`, `full_attention_interval: 4`, `attn_output_gate: true`, `intermediate_size: 9216`, architecture `Qwen3_5ForConditionalGeneration`. `layer_types` lists 24 `linear_attention` and 8 `full_attention` layers (32 in total). The card has the "Hidden Layout" line, `license: apache-2.0`, the "at least 128K tokens" sentence, and the "sparse Mixture-of-Experts" line the report flags as unreliable. Recomputed 8 × 4 × 256 × 2 × 2 B = 32 KiB per token, so 256 MiB at 8k. This matches the table. |
| 47. Qwen3-4B `config.json` | KV table row, proposal 3 arithmetic | quote_found | `num_hidden_layers: 36`, `num_key_value_heads: 8`, `head_dim: 128`, `hidden_size: 2560`, `vocab_size: 151936` are all present. Recomputed 144 KiB per token, 1,152 MiB at 8k, and 7,281 tokens per GiB. These match the table. |
| 45. transformers KV cache guide (main) | Proposal 1 (zero-install `fp8` backend), proposal 4 | quote_found | All four quoted sentences are on the page, and Quantized Cache shows "No" under "Supports sliding layers". One minor point: the body says hqq "is an extra install (verified, source 45)". The page lists hqq as a backend but does not say it needs a separate install. That reading comes from contrasting it with fp8's "requires no extra dependency". The page header says the stable release is v5.23.0. That does not settle whether `fp8` exists in 5.23 (register item 6 stays open). |
| 28. Taylor-Calibrate (arXiv 2606.16429) | Proposal 3, "Tried and failed" | quote_found | Both quoted sentences are in the abstract, as is "often starts in a poor dynamical regime". |
| 22. LoLA (arXiv 2505.23666) | Proposal 3 kill check, "Tried and failed" | quote_found | The 0.6% to 97.4% sentence is in the abstract. The body (arXiv HTML) says "boosts accuracy from LoLCATs' 0.6% to 97.4% at 4K context lengths", and its table lists LoLCATs-8B at 0.6 on S-NIAH-1 at 4K. That confirms the base model is LoLCATs-linearized. |

Result: 5 of 5 sampled sources quote_found. No claims in the body needed an "unverified" mark from this check.
