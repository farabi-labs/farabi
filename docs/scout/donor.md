# Scout report: the donor model

Date: 2026-11-15. Scout: Opus 5.5 (Task 10, donor brief). No GPU was used, nothing was installed, and no weights were downloaded.

How I worked. I read model cards, `config.json` files, chat templates and licence files from the Hugging Face Hub with `curl`. I took parameter counts and file sizes from the Hub API. To split parameters by component (blocks, embeddings, vision tower, MTP head, per-layer embeddings), I read only the JSON header of each `.safetensors` file with an HTTP range request. That is a few hundred kilobytes of tensor names and shapes, not weights. I also read the transformers v5.23.0 source from GitHub, the BFCL leaderboard's own CSV, and this repository's loader and parser. I used a few throwaway parsing one-liners in the session scratchpad. No code was added to the repository.

Labels used in the text:

- **[V]** verified: I opened the source this session. The number points to the Sources list.
- **[P]** prior: my background knowledge, not checked this session.
- **[I]** inference: my own reasoning or arithmetic.
- **unverified**: a claim about the world I could not back with a quotable sentence. The unverified claims are listed in section 4.4.

## The answer first

**Donor: MiniCPM5-2B. Runner-up: Qwen3.5-4B.** The choice is close. I recommend settling it with one head-to-head dev baseline in Task 11 Step 2, run before the baseline is frozen (section 4).

- MiniCPM5-2B is Apache-2.0 [V, S8]. It is a plain `LlamaForCausalLM` [V, S8]. It fits at BF16, 8-bit and 4-bit with 8k context: about 5.4, 3.5 and 2.7 GiB [I]. Two vendors, OpenBMB and Liquid AI, each report it ahead of Qwen3.5-4B on BFCL V4 [V, S8, S10]. No independent leaderboard lists it yet.
- Qwen3.5-4B is the strongest agentic 4B model by its own vendor's numbers (**unverified**, see the source check) [V, S1]. It does not fit at BF16 in 8 GB (about 8.6 GiB estimated [I]). It is a hybrid Gated DeltaNet model, which takes away most of Axis A's lever at 8k (see the Axis A report) and complicates Axis B's cache handling [I].

**A finding that blocks every candidate's baseline.** The lab's parser accepts only JSON `{"name", "arguments"}` inside `<tool_call>` tags [V, S27]. Of the ten ranked candidates, only Qwen3-4B-Instruct-2507 and SmolLM3-3B emit that format [V, S13, S12].

- Qwen3.5, Granite 4.2 and Nemotron 3 Nano emit `<tool_call><function=…><parameter=…>` [V, S3, S11]. The lab would score every one of their calls as malformed [I].
- MiniCPM5 emits `<function name="…">` with no `<tool_call>` tag [V, S9], so the lab would see no call at all [I].
- Gemma 4 emits `<|tool_call>call:…` and Ministral 3 emits `[TOOL_CALLS]` [V, S15, S18].

A per-family parser has to exist before any donor baseline (D-base) means anything. See open question 1.

---

## 1. Ranked candidates

### 1.0 How the VRAM numbers are built (read once, applies to every row)

The only measured point is the lab's own: Qwen2.5-0.5B-Instruct peaks at 996 MiB at BF16, 688 MiB at 8-bit and 514 MiB at 4-bit on short prompts (task brief). Its safetensors header splits into 0.358B block parameters and 0.136B embedding parameters (tied) [V, S5]. One model reproduces all three measurements [I]:

- **BF16:** (0.358 + 0.136) × 2 bytes = 942 MiB. Measured 996, so the overhead is +54 MiB.
- **8-bit (LLM.int8):** blocks at 1 byte plus the embedding kept at BF16: 341 + 260 = 601 MiB. Measured 688, so the overhead is +87 MiB.
- **4-bit (NF4, no double quantization, as `hf.py` configures it [V, S27]):** blocks at 0.5625 bytes (4 bits, plus one FP32 absmax per 64 weights) plus the embedding at BF16: 192 + 260 = 452 MiB. Measured 514, so the overhead is +62 MiB.

If the embedding were quantized too, the 8-bit figure would be about 471 MiB, not 688. **So the measurements say bitsandbytes leaves the embedding (and the tied output head) at BF16** [I, from measurement]. I found no sentence in bitsandbytes or transformers documentation that states this default (unverified U2). One community 4-bit Qwen3.5 card says it kept `lm_head.weight` at BF16 [V, S17]. The point matters a great deal for this choice. Qwen3.5 has a 248,320-token vocabulary and Gemma 4 has 262,144, so their embeddings are 1.2 to 1.3 GiB that do not shrink with precision.

Estimated peak at 8k context, in MiB [I]:

> weights + KV cache at 8,192 tokens (BF16 K and V) + fixed recurrent state + prefill transient + 80 MiB

- **Prefill transient:** 8,192 tokens × MLP intermediate width × 2 bytes × 3 live tensors (gate, up, product). This is a rough allowance. Chunked prefill would shrink it.
- **KV per token:** layers with their own KV × KV heads × head_dim × 2 (K and V) × 2 bytes. Layer counts and head counts come from each `config.json` [V, S2, S5].
- **What the lab meters:** `VramMeter` reports the reserved peak and excludes the CUDA context. Its docstring calls the context "a fixed few hundred MiB per process" [V, S27]. So the usable figure to compare against is about 7,650 to 7,850 MiB of the card's 8,151 MiB [I]. The design's 7.5 GB budget is 7,153 MiB if read as decimal GB and 7,680 MiB if read as GiB (open question 2). Below I treat **7,500 MiB as the line**.

None of the candidate VRAM figures is measured. All are **estimated**. Disk sizes are **verified** (Hub API, S5).

### 1.1 Summary table

KV and peak figures are for 8k context. W means weights. Peak figures are estimates. "Fits" means an estimated peak at or under 7,500 MiB.

| Rank | Model | Licence | Native tool calls (format) | Text params | Disk (BF16 repo) | KV per token | BF16 W / peak | 8-bit W / peak | 4-bit W / peak |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MiniCPM5-2B | Apache-2.0 | yes (`<function name=…>` XML) | 2.52B | 4.69 GiB | 42 KiB | 4,801 / **5,505** | 2,911 / 3,615 | 2,084 / 2,788 |
| 2 | Qwen3.5-4B | Apache-2.0 | yes (`<tool_call><function=…>` XML) | 4.21B text (+0.12B MTP, +0.33B vision, not loaded) | 8.68 GiB | 32 KiB (+48 MiB state) | 8,022 / **8,838, no** | 4,618 / **5,434** | 3,128 / 3,944 |
| 3 | Qwen3.5-2B | Apache-2.0 | yes (same as Qwen3.5-4B) | 1.88B text | 4.24 GiB | 12 KiB (+18 MiB state) | 3,590 / **4,072** | 2,280 / 2,762 | 1,707 / 2,189 |
| 4 | Qwen3-4B-Instruct-2507 | Apache-2.0 | yes (JSON in `<tool_call>`, matches the lab parser) | 4.02B | 7.49 GiB | 144 KiB | 7,673 / 9,361, no | 4,208 / 5,896 | 2,691 / 4,379 |
| 5 | Granite-4.2-3B | Apache-2.0 | yes (`<tool_call><function=…>` XML) | 3.66B | 6.82 GiB | 80 KiB | 6,981 / 8,085, no | 3,981 / 5,085 | 2,668 / 3,772 |
| 6 | SmolLM3-3B | Apache-2.0 | yes (JSON in `<tool_call>`, matches) | 3.08B | 5.73 GiB | 72 KiB | 5,865 / **7,037**, tight | 3,183 / 4,355 | 2,010 / 3,182 |
| 7 | Ministral-3-3B-Instruct-2512 | Apache-2.0 | yes (`[TOOL_CALLS]`) | 3.43B text (+0.42B vision) | 8.70 GiB (repo holds two copies) | 104 KiB | 6,540 / 7,884, no | ships as FP8: 3,654 / 4,998 | 2,392 / 3,736 |
| 8 | Gemma-4-E4B-it | Apache-2.0 | yes (`<\|tool_call>call:…`) | 3.95B blocks + 0.67B embedding + 2.90B per-layer embeddings (+0.48B vision and audio) | 14.89 GiB | 16 KiB (+20 MiB sliding) | 14,339 / no | 10,576 / no | 8,930 / **9,638, no** (with per-layer embeddings on GPU) |
| 9 | Phi-4-mini-instruct | MIT | yes (tools in system prompt between `<\|tool\|>` tags) | 3.84B | 7.15 GiB | 128 KiB | 7,317 / 8,805, no | 4,245 / 5,733 | 2,901 / 4,389 |
| (10) | Qwen3-1.7B | Apache-2.0 | yes (JSON, matches) | 2.03B | 3.78 GiB | 112 KiB | 3,878 / 5,142 | 2,235 / 3,499 | 1,517 / 2,781 |

**Best at each precision tier**, as the brief asks [I]:

- **Fits at BF16: MiniCPM5-2B.** Qwen3.5-2B is the same-family alternative if the Qwen3.5 line is chosen.
- **Fits at 8-bit or FP8: Qwen3.5-4B.** Ministral-3-3B is the one candidate that ships native FP8 weights [V, S18], which makes it the natural subject for the slated raw-FP8 loader experiment. It publishes no tool-calling score.
- **Fits only at 4-bit:** no model in the 1.5B to 4B range needs 4-bit. Everything that fits at 4-bit also fits at 8-bit, except Gemma-4-E4B, which fits at neither with its per-layer embeddings on the GPU. The 4-bit-only tier is the 8B to 9B class. The best there is **Qwen3.5-9B** (Apache-2.0 [V, S26]; BFCL-V4 66.1 and TAU2-Bench 79.1 on Qwen's own table [V, S1]).
  - Arithmetic [I]: 6.92B block parameters × 0.5625 = 3,712 MiB, plus a 2.03B untied embedding and output head at BF16 = 3,880 MiB. That is 7,592 MiB of weights alone, so it does **not** fit under the lab's current bitsandbytes defaults.
  - It fits only if the output head is quantized too (about 6,200 MiB of weights) or the input embedding stays in system RAM. That second option is itself an Axis D move.
  - It is above the design's donor ceiling of about 4B, so I offer it only as the 4-bit point on a same-family precision curve, not as a donor.

### 1.2 Per-candidate notes

**1. MiniCPM5-2B (openbmb, released 2026-09-06 [V, S5])**

- **Licence.** "This repository and MiniCPM model weights are released under the [Apache-2.0] License." [V, S8]
- **Structure.** "Standard `LlamaForCausalLM`", 42 layers, "16 for Q and 2 for KV", hidden size 2048, MLP 6144, head_dim 128, untied embeddings, vocabulary 130,560, context 131,072 [V, S8, S5]. The card says mainstream engines load it with "no custom kernels, no model-code fork" [V, S8]. Nothing unusual for surgery: no MoE, no sliding window, no μP multipliers in the config [V, S5]. At 42 layers × 2048 wide it is deep and thin, which gives Axis B more layers to window over [I].
- **Tool calling.** The template is native. The output is `<function name="…">…</function>`, with no `<tool_call>` wrapper [V, S9]. The card recommends SGLang's `minicpm5` parser [V, S8]. The lab parser does not read this format [I, from S27].
- **Scores (all vendor-reported).**
  - OpenBMB's table: BFCL v4 66.6 against Qwen3.5-4B 56.8, Qwen3.5-2B 43.6 and Granite-4.2-3B 52.2 [V, S8; table-derived].
  - Liquid AI's LFM3 card, a competitor's measurement: MiniCPM5-2B 62.65 against Qwen3.5-4B 55.12 on BFCL V4, and 69.44 against 65.98 on τ³-bench [V, S10; table-derived].
  - OpenBMB says scores marked † "come from the official Artificial Analysis release; all others are reproduced internally" [V, S8]. MiniCPM5-2B's BFCL figure is unmarked, so it is internal.
- **Thinking.** 400B tokens of "deep-thinking SFT" [V, S8]. The template injects nothing when `enable_thinking` is undefined [V, S9], so what it does by default is unverified (U1). The card's example passes `enable_thinking=True` [V, S8].
- **Data transparency.** The SFT and agent SFT sets are public ("released as UltraData-SFT-2605", "UltraData-SFT-Agent-2609") [V, S8]. This means the evals scout's BFCL decontamination check can actually be run against the donor's own tuning data [I]. For every other candidate it cannot.

**2. Qwen3.5-4B (Qwen, released 2026-02-27 [V, S5])**

- **Licence.** "license: apache-2.0"; the LICENSE file is the Apache License 2.0 [V, S1].
- **Structure.** 32 layers in the layout "8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))" [V, S1]. Hidden 2560, MLP 9216. The full-attention layers use 16 Q heads, 4 KV heads and head_dim 256 [V, S2]. The Gated DeltaNet layers use 32 V heads and 16 QK heads with head_dim 128, and the recurrent state is held in `"mamba_ssm_dtype": "float32"` [V, S2]. Rotary embedding is partial (factor 0.25), there is a multi-token-prediction head, and the checkpoint is a vision-language model: "Causal Language Model with Vision Encoder" [V, S1, S2].
  - transformers 5.23 maps `qwen3_5` to `Qwen3_5ForCausalLM` "# VLM compatibility". That class ignores `^mtp.*` and `^model.visual.*` on load [V, S6, S7]. So the lab's `AutoModelForCausalLM` loads text only.
  - The Gated DeltaNet kernels fall back to pure torch when the `fla` and `causal_conv1d` packages are absent [V, S7]. The speed of that fallback on this GPU is unverified (U5).
- **Tool calling.** Native, as XML parameters inside `<tool_call>` [V, S3]. "Qwen3.5 models operate in thinking mode by default" [V, S1], and the 4B template opens `<think>` unless `enable_thinking` is false [V, S3].
- **Scores.** BFCL-V4 50.3 and TAU2-Bench 79.9 on Qwen's table [V, S1; table-derived]. Artificial Analysis's τ²-Bench Telecom: 92.1, as quoted with † in OpenBMB's table [V, S8].
- **VRAM.** BF16 does not fit (above). At 8-bit, about 5.3 GiB (5,434 MiB) leaves about 2 GiB of headroom [I].

**3. Qwen3.5-2B.** Same architecture as Qwen3.5-4B: 24 layers, "6 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))", 2 KV heads [V, S4, S5]. It is the best BF16 fit (about 4.0 GiB). "Qwen3.5-2B operates in non-thinking mode by default" [V, S4]. Scores: BFCL-V4 43.6 and TAU2-Bench 48.8 in thinking mode on Qwen's table [V, S4; table-derived]; Artificial Analysis τ²-Telecom 69.0† [V, S8]. Its value is as the BF16 point of a single-family curve: 2B at BF16, 4B at 8-bit, 9B at 4-bit [I].

**4. Qwen3-4B-Instruct-2507.**

- **Licence.** "license: apache-2.0" [V, S13].
- **Structure.** The most surgery-friendly 4B candidate: pure attention, 36 layers, 8 KV heads, head_dim 128 [V, S5]. This is the donor the Axis B report uses as its worked example.
- **Mode and format.** "This model supports only non-thinking mode" [V, S13], so evaluations stay cheap. Its JSON-in-`<tool_call>` format already matches the lab parser [V, S13, S27].
- **Scores.** It is the only candidate with an **independent** BFCL V4 entry: rank 54, 35.68% overall, 87.88% non-live AST, 76.39% live, 22.12% multi-turn (leaderboard last updated 2026-04-12) [V, S14]. On its own card, BFCL-v3 61.9 [V, S13].
- **Against it.** It does not fit at BF16. Its 1,152 MiB KV at 8k is the largest here. On Qwen's own later table it scores below Qwen3.5-2B (BFCL-V4 39.9 against 43.6) [V, S4].

**5. Granite-4.2-3B (IBM, released August 25, 2026 [V, S11]).**

- **Licence.** "| **License** | [Apache 2.0](…) |" [V, S11].
- **Structure.** Dense, 40 layers, "Grouped Query Attention (GQA) with 40 attention heads and 8 KV heads", so head_dim is 64. Untied embeddings. `attention_multiplier` 0.015625 replaces the usual 1/√d scale [V, S11, S5]. That is a small trap for anyone swapping in a new attention operator [I].
- **Mode and format.** Thinking is on by default (`enable_thinking … else True`), and the tool format is XML parameters [V, S11].
- **Scores.** τ³-bench average 45.78 and BFCL v4 52.41 [V, S11; table-derived].
- **VRAM.** Misses BF16 at 8k by about 600 MiB [I].

**6. SmolLM3-3B.**

- **Licence.** "license: apache-2.0" [V, S12].
- **Structure.** "GQA and NoPE (with 3:1 ratio)". 36 layers with 4 KV heads; 27 of the 36 layers use rotary embedding [V, S12, S5].
- **Tool calling.** JSON `<tool_call>`, which matches the lab parser [V, S12]. The card says "SmolLM3 supports tool calling!" and reports BFCL 92.3 [V, S12]. It does not say which BFCL version or subset, so that number cannot be compared (unverified U10).
- **VRAM.** Fits at BF16 with about 460 MiB margin [I]. It is older (July 2025) and weaker on the reasoning rows of its own table than Qwen3-4B [V, S12].

**7. Ministral-3-3B-Instruct-2512.** "This model is licensed under the [Apache 2.0 License]" [V, S18].

- It ships as FP8, and the card says it is "capable of fitting in 8GB of VRAM in FP8" [V, S18]. Its 26 layers have 8 KV heads [V, S5].
- It is a `Mistral3ForConditionalGeneration` with a vision tower [V, S5]. I found no `mistral3` entry in transformers 5.23's causal-LM auto-mapping [V, S6], so the lab's loader may not load it as is (unverified U7). Whether transformers runs these FP8 weights natively on this GPU is unverified (U6).
- The card has no tool-calling score.
- It is the right model for the slated raw-FP8 experiment, not for the donor.

**8. Gemma-4-E4B-it.**

- **Licence.** Card "license: apache-2.0"; the linked licence page is the Apache License 2.0 text [V, S15].
- **Structure.** "4.5B effective (8B with embeddings)" [V, S15]. It has 42 layers, 35 of them sliding-window layers with a 512-token window. The last 18 layers reuse earlier layers' KV (`num_kv_shared_layers`), and the full-attention layers use head_dim 512 [V, S5]. The 2.90B parameters of per-layer embeddings "are only used for quick lookups" [V, S15], but under the lab's loader they sit on the GPU at BF16 (5.4 GiB) [I].
- **Cross-check.** A community 4-bit upload of it is 10.2 GiB on disk [V, S16]. That supports the estimate that it does not fit even at 4-bit unless the per-layer embeddings are moved to CPU (whether transformers supports that: unverified U8).
- **Scores.** Tau2 average 42.2% [V, S15]; BFCL V4 48.25 on Liquid's table [V, S10].
- It is an interesting Axis D object and a poor Farabi-0 donor.

**9. Phi-4-mini-instruct.** "The model is licensed under the [MIT license]" [V, S19].

- 32 layers, partial rotary embedding (0.75), tied 200k-token vocabulary [V, S5]. The repository also carries its own modeling code in `auto_map` [V, S5].
- The card warns that "with function calling scenarios, the model could sometimes hallucinate function names or URL's" [V, S19]. The card gives no BFCL number (U13).
- It does not fit at BF16.

**Considered and set aside** (each for a reason found this session):

- **Llama-3.2-3B-Instruct.** "a custom, commercial license agreement" [V, S20], and the repository is gated.
- **LFM3-1.7B and LFM2-2.6B (Liquid AI).** Licence `lfm1.0` with a commercial "Threshold … of 10 million United States dollars" [V, S21]. LFM3 does report the highest BFCL V4 here, 71.39 [V, S10].
- **NVIDIA Nemotron-3-Nano-4B** (`nvidia-nemotron-open-model-license`), **Nemotron-Labs-Dory1.0-4B** and **Nemotron-3.5-Bolt-E4B** (`openmdw-1.1`) [V, S22]. These are not Apache or MIT. Dory is a looped model (`n_recurrent_loops` 2) with no transformers 5.23 mapping [V, S5, S6].
- **Nanbeige4.2-3B.** Apache-2.0 and the strongest agentic claims of all, but its card says "Install the required version with `pip install transformers==4.45.1`" [V, S23]. A paper reports it "fails the majority of multi-tool tests" on BFCL [V, S23b].
- **Ouro-2.6B.** "Please use `transformers<4.56.0`" [V, S24]. The base model's template has no tools [V, S5].
- **SmallThinker-4BA0.6B.** "`transformers==4.53.3` is required" [V, S25].
- **FrogNano-4B-2609 (Microsoft).** A Qwen3.5-4B post-train for software-engineering agents [V, S5]. It inherits the runner-up's traits.

---

## 2. Sources

Configuration and API sources are quoted as the exact JSON or template text. Where a number comes from a benchmark table rather than a sentence, I say "table-derived".

1. **S1.** https://huggingface.co/Qwen/Qwen3.5-4B (README.md and LICENSE).
   - "license: apache-2.0"
   - "- Type: Causal Language Model with Vision Encoder"
   - "- Hidden Layout: 8 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))"
   - "Qwen3.5 models operate in thinking mode by default"
   - "However, because Qwen3.5 leverages extended context for complex tasks, we advise maintaining a context length of at least 128K tokens to preserve thinking capabilities."
   - "you can adjust the `presence_penalty` parameter between 0 and 2 to reduce endless repetitions."
   - LICENSE: "Apache License / Version 2.0, January 2004".
   - Table-derived: "BFCL-V4 | … | 66.1 | 50.3" and "TAU2-Bench | … | 79.1 | 79.9" (columns Qwen3.5-9B, Qwen3.5-4B).
   - Supports: licence, structure, thinking default, tool scores for 4B and 9B, and the repetition caveat.
2. **S2.** https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/config.json.
   - `"full_attention_interval": 4,` `"head_dim": 256,` `"num_hidden_layers": 32,` `"num_key_value_heads": 4,` `"linear_num_value_heads": 32,` `"vocab_size": 248320,` `"mamba_ssm_dtype": "float32",`
   - Supports: the KV and state arithmetic.
3. **S3.** https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/chat_template.jinja.
   - "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>"
   - "{%- if enable_thinking is defined and enable_thinking is false %}" (otherwise it emits "<think>\n").
   - Supports: the tool format and the thinking default.
4. **S4.** https://huggingface.co/Qwen/Qwen3.5-2B (README.md).
   - "license: apache-2.0"
   - "- Hidden Layout: 6 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))"
   - "**Qwen3.5-2B operates in non-thinking mode by default**."
   - Table-derived, from the "General Agent (Thinking)" block: "BFCL-V4 | 39.9 | -- | 43.6 | 25.3" and "TAU2-Bench | 43.2 | -- | 48.8 | 11.6" (columns Qwen3-4B-2507, Qwen3-1.7B, Qwen3.5-2B, Qwen3.5-0.8B).
   - Supports: candidate 3, and the comparison with Qwen3-4B-2507.
5. **S5.** Hub API and raw files for every candidate, for example `https://huggingface.co/api/models/<id>?blobs=true&expand[]=safetensors`, plus each `config.json` and each `.safetensors` header read by range request.
   - Examples: Qwen3.5-4B `"total": 4659865088` (header split: blocks 3.570B, embedding 0.636B, MTP 0.121B, vision 0.334B); MiniCPM5-2B `"total": 2516756480`, `"architectures": ["LlamaForCausalLM"]`, `"num_hidden_layers": 42`, `"num_key_value_heads": 2`, `"tie_word_embeddings": false`; Qwen2.5-0.5B-Instruct header split: blocks 0.358B, embedding 0.136B; Gemma-4-E4B-it `"num_kv_shared_layers": 18`, `"sliding_window": 512`, `"global_head_dim": 512`, per-layer-embedding tensors totalling 2.901B; Granite-4.2-3B `"attention_multiplier": 0.015625`; Ministral-3-3B `"F8_E4M3": 3026190336`; Dory `"n_recurrent_loops": 2`.
   - Weight-file sizes are as given in the table.
   - Supports: every parameter count, disk size, KV figure and structure note.
6. **S6.** https://raw.githubusercontent.com/huggingface/transformers/v5.23.0/src/transformers/models/auto/modeling_auto.py.
   - `("qwen3_5", "Qwen3_5ForCausalLM"),  # VLM compatibility`
   - `("gemma4", "Gemma4ForConditionalGeneration"),` in the causal-LM mapping.
   - I found no `dory` entry and no `mistral3` entry in the causal-LM mapping.
   - Supports: what the lab's `AutoModelForCausalLM` loads.
7. **S7.** https://raw.githubusercontent.com/huggingface/transformers/v5.23.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py.
   - `_keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]`
   - `@use_kernel_func_from_hub_with_fallback("chunk_gated_delta_rule", "fla")`
   - Supports: text-only loading, and that a torch fallback exists.
8. **S8.** https://huggingface.co/openbmb/MiniCPM5-2B (README.md).
   - "This repository and MiniCPM model weights are released under the [Apache-2.0](https://github.com/OpenBMB/MiniCPM/blob/main/LICENSE) License."
   - "- **Architecture**: Standard `LlamaForCausalLM`"
   - "- **Number of Attention Heads (GQA)**: 16 for Q and 2 for KV"
   - "MiniCPM5-2B uses the **standard `LlamaForCausalLM` architecture**, so mainstream inference engines can load it directly: **no custom kernels, no model-code fork**."
   - "MiniCPM5-2B emits XML-style tool calls and SGLang's built-in `minicpm5` parser converts them to OpenAI-compatible `tool_calls` natively"
   - "We first use **400B tokens of deep-thinking SFT** to establish deep-thinking and general chat abilities; the SFT data is released as [UltraData-SFT-2605]… and the Agent SFT data is released as [UltraData-SFT-Agent-2609]"
   - "Scores marked &dagger; come from the official Artificial Analysis release; all others are reproduced internally."
   - Table-derived: "BFCL v4 | 66.6 | 61.1 | 43.6 | 36.6 | 56.8 | 52.2 | 43.7 | 47.0 | 49.2" and "τ²-Bench Telecom | 97.1 | 90.4 | 69.0† | 20.8† | 92.1† | …" (columns MiniCPM5-2B, LFM2.5-2.6B, Qwen3.5-2B, Gemma-4-E2B-it, Qwen3.5-4B, granite-4.2-3B, Nemotron-3-Nano-4B, Gemma-4-E4B-it, LFM2.5-8B-A1B).
   - Supports: the recommendation.
9. **S9.** https://huggingface.co/openbmb/MiniCPM5-2B/resolve/main/chat_template.jinja.
   - `{{- '<function name="' ~ tool_call.name ~ '">' }}`
   - `{%- if enable_thinking is defined %}`
   - Supports: the tool format, and that the template sets no thinking default.
10. **S10.** https://huggingface.co/LiquidAI/LFM3-1.7B (README.md).
    - Table-derived: "BFCL V4 | 71.39 | 55.89 | 62.65 | 48.25 | 55.12 | 62.83" and "τ³-bench (4 domains), average | 68.01 | 56.77 | 69.44 | 33.53 | 65.98 | 67.11" (columns LFM3-1.7B, LFM2.5-2.6B, MiniCPM5-2B, Gemma 4 E4B, Qwen3.5-4B, Qwen3.5-9B).
    - "BFCL V4: greedy decoding, up to 32,768 output tokens."
    - Supports: the second-vendor comparison.
11. **S11.** https://huggingface.co/ibm-granite/granite-4.2-3b (README.md and chat_template.jinja).
    - "| **License** | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |"
    - "| **Release Date** | August 25, 2026 |"
    - "* **Attention:** Grouped Query Attention (GQA) with 40 attention heads and 8 KV heads"
    - Template: "{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}" and the same `<function=…><parameter=…>` instruction as S3.
    - Table-derived: "τ³-bench (AVG) 45.78" and "BFCL (v4) 52.41" (3B Dense column).
    - Supports: candidate 5.
12. **S12.** https://huggingface.co/HuggingFaceTB/SmolLM3-3B (README.md and chat_template.jinja).
    - "license: apache-2.0"
    - "SmolLM3 supports tool calling!"
    - "The model is a decoder-only transformer using GQA and NoPE (with 3:1 ratio)"
    - "| Tool Calling | BFCL| <u>92.3</u> |"
    - Template: "return a json object with function name and arguments within <tool_call></tool_call> XML tags".
    - Supports: candidate 6.
13. **S13.** https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 (README.md and tokenizer_config.json).
    - "license: apache-2.0"
    - "**NOTE: This model supports only non-thinking mode and does not generate ``<think></think>`` blocks in its output."
    - "| BFCL-v3 | 53.0 | 58.6 | 57.6 | **61.9** |" (last column Qwen3-4B-Instruct-2507)
    - Template: "return a json object with function name and arguments within <tool_call></tool_call> XML tags".
    - Supports: candidate 4.
14. **S14.** https://gorilla.cs.berkeley.edu/leaderboard.html ("Last Updated: 2026-04-12", "Berkeley Function Calling Leaderboard (BFCL) V4") and its data file https://gorilla.cs.berkeley.edu/data_overall.csv.
    - Rows: "54,35.68%,Qwen3-4B-Instruct-2507 (FC),…"; "71,28.41%,Qwen3-1.7B (FC),…"; "98,21.95%,Llama-3.2-3B-Instruct (FC),…"; "42,41.22%,xLAM-2-3b-fc-r (FC),…".
    - No Qwen3.5, Gemma 4, Granite 4.2, MiniCPM5 or SmolLM3 rows.
    - Supports: the only independent scores, and their absence for the newest models.
15. **S15.** https://huggingface.co/google/gemma-4-E4B-it (README.md and chat_template.jinja) and https://ai.google.dev/gemma/docs/gemma_4_license.
    - "license: apache-2.0"
    - "| **Total Parameters** | 2.3B effective <br> (5.1B with embeddings) | 4.5B effective <br> (8B with embeddings) |"
    - "These embedding tables are large but are only used for quick lookups, which is why the effective parameter count is much smaller than the total."
    - "| Tau2 (average over 3) | 76.9% | 68.2% | 69.0% | 42.2% | 24.5% | 16.2% |" (fourth column E4B)
    - Template: `'<|tool_call>call:' + function['name'] + '{'`
    - The licence page is the text headed "Apache License Version 2.0, January 2004".
    - Supports: candidate 8.
16. **S16.** https://huggingface.co/api/models/unsloth/gemma-4-E4B-it-unsloth-bnb-4bit?blobs=true. The safetensors files total 10.20 GiB. Supports the Gemma 4-bit cross-check.
17. **S17.** https://huggingface.co/techwithsergiu/Qwen3.5-text-4B-bnb-4bit (README.md).
    - "BNB text-only models are roughly 34% of the original f16 size (4B example: 9.32 GB → 3.12 GB)."
    - "- `lm_head.weight` kept at **bf16** for output quality / stability"
    - Supports: an independent cross-check of the 4-bit weight estimate for Qwen3.5-4B. Mine is 3,128 MiB, about 3.28 GB.
18. **S18.** https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512 (README.md).
    - "This model is licensed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0.txt)."
    - "Ministral 3 3B can even be deployed locally, capable of fitting in 8GB of VRAM in FP8, and less if further quantized."
    - "- **Agentic**: Offers best-in-class agentic capabilities with native function calling and JSON outputting."
    - Supports: candidate 7.
19. **S19.** https://huggingface.co/microsoft/Phi-4-mini-instruct (README.md).
    - "The model is licensed under the [MIT license](./LICENSE)."
    - "Another insight was that with function calling scenarios, the model could sometimes hallucinate function names or URL's."
    - Supports: candidate 9.
20. **S20.** https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct (README.md).
    - "**License:** Use of Llama 3.2 is governed by the [Llama 3.2 Community License](…) (a custom, commercial license agreement)."
    - Table-derived: "| Tool Use |  | BFCL V2 | 0 | acc | 25.7 | 14.3 | 15.9 | 23.7 | 67.0 | 53.4 | 60.1 | 63.5 | 67.1 |" (3B bf16 67.0; 3B "Vanilla PTQ" 53.4).
    - Supports: exclusion, and "Tried and failed" (quantization hurts tool calling).
21. **S21.** https://huggingface.co/LiquidAI/LFM3-1.7B/resolve/main/LICENSE. "\"Threshold\" shall mean annual revenue of 10 million United States dollars ($10,000,000) or more." Supports: exclusion.
22. **S22.** https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 (README.md) and https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (README.md). "license_name: nvidia-nemotron-open-model-license" and "license_name: openmdw-1.1". Supports: exclusion.
23. **S23.** https://huggingface.co/Nanbeige/Nanbeige4.2-3B (README.md).
    - "Its Looped Transformer architecture reuses the transformer layers to increase model capacity without adding parameters."
    - "Install the required version with `pip install transformers==4.45.1`."
    - **S23b.** https://arxiv.org/abs/2608.13987: "on BFCL, it is near-perfect at single tool calls (yet fails the majority of multi-tool tests)"; "prevent the released checkpoint from running via Hugging Face transformers out of the box"; "layer-reuse strategy (which effectively doubles peak attention memory)".
    - Supports: exclusion, and "Tried and failed".
24. **S24.** https://huggingface.co/ByteDance/Ouro-2.6B (README.md). "**⚠️ IMPORTANT**: Please use `transformers<4.56.0` to avoid compatibility issues." Supports: exclusion.
25. **S25.** https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct (README.md). "`transformers==4.53.3` is required, we are actively working to support the latest version." Supports: exclusion (Axis D's open question 2).
26. **S26.** https://huggingface.co/api/models/Qwen/Qwen3.5-9B. `"license": "apache-2.0"` in cardData, and `"total": 9653104368`. Header split: blocks 6.920B, embedding plus untied head 2.034B. Supports: the 4-bit tier.
27. **S27.** This repository.
    - `src/farabi/eval/types.py`: "A call is well formed when its body is a JSON object with a string \"name\" and a dict \"arguments\"."
    - `src/farabi/models/hf.py`: `TAG_PAIRS = [("<tool_call>", "</tool_call>"), ("<|tool_call_start|>", "<|tool_call_end|>")]` and `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)`.
    - `src/farabi/gpu/meter.py`: "Neither includes the CUDA context itself, a fixed few hundred MiB per process that nvidia-smi shows and PyTorch cannot see."
    - Supports: the parser finding and the VRAM method.

---

## 3. Tried and failed

- **Quantization costs tool calling more than it costs general scores.** Meta's own table shows Llama-3.2-3B dropping from 67.0 to 53.4 on BFCL V2 under "Vanilla PTQ". The quantization-aware variants recover most of the loss (60.1 and 63.5) [V, S20; table-derived]. This is the one published, same-model measurement I found of the precision-against-tool-use trade. It argues that the 4-bit and 8-bit donor baselines should be measured on the tool suite, not inferred from perplexity [I].
- **8-bit LLM.int8 is slow on this machine.** It ran about five times slower than BF16 on the smoke model (task brief, measured). For Qwen3.5-4B, which cannot run at BF16, every 8-bit run pays that cost. MiniCPM5-2B can run its main loop at BF16 [I].
- **Looped small agent models break the tooling.** Nanbeige4.2-3B needed fixes for "a silently-zeroed RoPE buffer and calls to removed transformers cache APIs". It "effectively doubles peak attention memory", and it "fails the majority of multi-tool tests" on BFCL [V, S23b]. Ouro and SmallThinker pin old transformers versions [V, S24, S25].
- **Tool formats differ from family to family, and parsers drop calls silently.** As the summary shows, six of the ten ranked candidates use a format the lab cannot parse [V, S3, S9, S11, S15, S18, S27]. A web search turned up community reports of JSON-expecting parsers dropping Qwen3.5's XML calls. I did not open those pages, so I do not rely on them.
- **Vision-language wrappers carry dead weight.** Qwen3.5 checkpoints include a 0.33B vision tower and a 0.12B MTP head [V, S5]. transformers skips both when loading as a causal LM [V, S7]. Gemma 4 maps to the multimodal class even under `AutoModelForCausalLM`, so its vision and audio towers load too [V, S6].
- **Repetition.** Qwen3.5's card advises `presence_penalty` "to reduce endless repetitions" [V, S1]. The lab decodes greedily, which makes loops more likely [P]. A max-new-tokens cap and a repetition counter belong in the harness [I].
- **Gated DeltaNet under 4-bit.** Only anecdotal evidence turned up (unverified U12). Note the measured fact that its state is held in FP32 [V, S2]. If bitsandbytes quantizes the recurrent gates' projections, error could accumulate across the sequence [I]. The Axis D precision map (D5) should include these layers explicitly.

## 4. Recommendation, runner-up, and the weakest point

### 4.1 Recommendation: MiniCPM5-2B, most likely

Measured against the design's four criteria:

- **Permissive licence:** Apache-2.0 [V, S8].
- **1.5B to 4B:** 2.52B [V, S5].
- **Native tool calling:** yes, though in a format the lab must add a parser for [V, S8, S9].
- **Standard, well-documented structure:** it is literally `LlamaForCausalLM` [V, S8]. That is the single most portable structure for the owner's goal that people can "transform it to their own infra". Every runtime and quantizer supports it [P].

It also serves the other scouts' needs better than the runner-up [I]:

- **Axis A** needs a pure-attention donor for proposals 3, 4 and 7. MiniCPM5 is pure attention, with a modest 42 KiB per token of KV, so there is something to compress at 16k to 32k.
- **Axis B** needs many layers and a correct cache. MiniCPM5 has 42 plain layers and no recurrent state to duplicate across loops.
- **Axis D** wants a precision sensitivity map. MiniCPM5 can be held at BF16 as the exact reference, with about 2 GiB to spare.
- **The design** wants "donor baselines at every precision that fits". All three fit.
- **The evals scout** needs a decontamination check. The donor's SFT data is public [V, S8].

### 4.2 Runner-up: Qwen3.5-4B

It is the strongest agentic model under 5B on its vendor's numbers (**unverified**, see the source check) (TAU2-Bench 79.9 [V, S1]), and Artificial Analysis independently gives it 92.1 on τ²-Telecom [V, S8]. It has Apache-2.0 [V, S1], native transformers support with a torch fallback [V, S6, S7], and a same-architecture family (2B, 4B, 9B) that makes the size-against-precision curve unusually clean [I]. Its costs: it has no BF16 arm, the hybrid structure narrows Axis A at 8k, the recurrent state complicates Axis B's looping, it thinks by default, and it needs an XML parser.

I prefer it to Qwen3-4B-Instruct-2507, the pure-attention, parser-ready option. Qwen's own later table puts the older model below even Qwen3.5-2B [V, S4], and it does not fit at BF16 either.

### 4.3 The weakest point, and what would change my mind

**Weakest point.** The case for MiniCPM5-2B over Qwen3.5-4B rests on BFCL V4 figures reported by two vendors: OpenBMB itself, and Liquid AI, a competitor whose own model tops that table [V, S8, S10]. No independent leaderboard lists MiniCPM5-2B. BFCL's leaderboard was last updated 2026-04-12, before its release [V, S14]. The model is about ten weeks old.

Three things are unknown:

- whether its tool calls hold up without thinking (U1);
- whether its heavy distillation-style post-training ("OPD merges the capabilities of 16 expert models" [V, S8]) removed the mid-layer redundancy that Axis B's looping relies on (U9; the Axis B report notes that distilled small donors lack it);
- whether thinking traces will multiply evaluation cost.

**What would change my mind:**

1. **The head-to-head result.** Task 11 Step 2 could baseline both models on the same dev slice: MiniCPM5-2B at BF16 (5,505 MiB estimated) and Qwen3.5-4B at 8-bit (5,434 MiB estimated), which is nearly equal VRAM. If Qwen3.5-4B wins on toolcall dev and sandbox dev by more than the noise band (about ±3.6 points at 300 items, per the Axis B report), I would switch. The same run is also the lab's first precision-against-size data point, so it is not wasted work. It costs about two to four GPU-hours at the throughput the other scouts assumed [I].
2. **Thinking mode.** If MiniCPM5-2B's malformed-call rate in non-thinking mode is high, and thinking mode exceeds the evaluation budget, I would switch.
3. **RAM-resident weights.** If the owner allows weights in system RAM (Axis D's open question 1), the 4-bit tier opens to Qwen3.5-9B with its embedding in RAM, and the donor question changes.
4. **Absolute capability.** If the owner weighs absolute capability above structural portability, the runner-up should be the donor.

### 4.4 Register of unverified claims (15)

- **U1.** MiniCPM5-2B's default thinking behaviour when `enable_thinking` is unset.
- **U2.** That bitsandbytes leaves `nn.Embedding` and the output head at BF16 by default. This is inferred from the lab's measurements, but I found no documentation sentence.
- **U3.** The size of the prefill transient at 8k. My allowance is rough.
- **U4.** That transformers `generate` computes only the last position's logits during prefill. If not, add vocabulary × 8,192 × 4 bytes. For Qwen3.5 that is 7.6 GiB, which would dominate; the lab should check.
- **U5.** Decode speed of the torch Gated DeltaNet fallback on this GPU.
- **U6.** Native FP8 matmul for Ministral's weights in transformers 5.23 on this GPU.
- **U7.** That `AutoModelForCausalLM` can load Ministral-3-3B.
- **U8.** Keeping Gemma 4's per-layer embeddings on CPU in transformers.
- **U9.** Mid-layer redundancy in MiniCPM5-2B and in Qwen3.5.
- **U10.** The BFCL version behind SmolLM3's 92.3.
- **U11.** Whether any donor's tuning data was decontaminated against BFCL.
- **U12.** Gated DeltaNet sensitivity to bitsandbytes 4-bit.
- **U13.** Phi-4-mini's BFCL score, which its card does not give.
- **U14.** RTX 5070 laptop FP8 tensor-core support (prior only).
- **U15.** The CUDA context size on this machine. "A few hundred MiB" is the repo's description, not a measurement.

## 5. Open questions for the orchestrator

1. **The tool-call parser must be made per-family before any baseline.** As it stands, MiniCPM5 and Gemma 4 would score zero calls, and Qwen3.5 and Granite 4.2 would score all calls malformed. Should Task 6 gain one adapter per format: XML parameters, `<function name=…>`, `<|tool_call>call:…` and `[TOOL_CALLS]`? Each would be tested on the family's own template output. This also bears on Axis C's constrained decoding: a grammar for an XML format is a different artefact from a JSON-schema grammar.
2. **Units of the budget.** Is "7.5 GB" 7,500 MiB, 7,153 MiB (decimal GB) or 7,680 MiB (GiB), measured as `VramMeter`'s reserved peak, which excludes the CUDA context? SmolLM3-3B at BF16 and Ministral at BF16 sit on that line.
3. **The head-to-head.** May Task 11 Step 2 baseline both the donor and the runner-up on the dev slice before the choice is frozen (MiniCPM5-2B at BF16, 8-bit and 4-bit; Qwen3.5-4B at 8-bit and 4-bit)? That is roughly five baseline runs instead of three.
4. **Thinking on or off.** Every candidate except Qwen3-4B-Instruct-2507 and Qwen3.5-2B thinks by default or may do so. The evals scout raised the same point. This should be fixed per card before the baseline.
5. **Embeddings and output head under bitsandbytes.** Should the lab quantize the output head (or `llm_int8_skip_modules=[]`) as a named precision variant? For large-vocabulary models this is worth 0.6 to 1.9 GiB, and it is the only way Qwen3.5-9B reaches the 4-bit tier.
6. **A same-family precision curve.** If the owner's precision question is to be answered cleanly, should Track 2 run Qwen3.5-2B at BF16, Qwen3.5-4B at 8-bit and Qwen3.5-9B at 4-bit as a measured curve, whichever donor Track 1 uses? It holds the architecture fixed while size and precision trade. The 9B download is about 18 GiB, under the 30 GB rule.
7. **Installs.** The Qwen3.5 path benefits from the `fla` and `causal-conv1d` kernels [V, S7]. Their hardware coverage beyond NVIDIA is unchecked (also raised in the Axis A report). The MiniCPM5 path needs nothing.

## Source check (independent)

Checked 2026-11-15 by a separate checker who did not write this report. This is a sample:
five of the 28 sources (S1 to S27, plus S23b), chosen because the recommendation and the
runner-up rest on them. The other 23 sources were not checked.

| Source | What was checked | Verdict |
|---|---|---|
| S8 (MiniCPM5-2B card) | The Apache-2.0 sentence; "Standard `LlamaForCausalLM`"; "16 for Q and 2 for KV"; "no custom kernels, no model-code fork"; the `minicpm5` parser sentence; "400B tokens of deep-thinking SFT" and the two UltraData release names; the dagger footnote. In the table, the BFCL v4 row reads 66.6 / 61.1 / 43.6 / 36.6 / 56.8 / 52.2 / 43.7 / 47.0 / 49.2, and the τ²-Bench Telecom row has 92.1† for Qwen3.5-4B, both as quoted. | quote_found |
| S9 (MiniCPM5-2B chat template) | `{{- '<function name="' ~ tool_call.name ~ '">' }}` and `{%- if enable_thinking is defined %}` are both present. | quote_found |
| S10 (LFM3-1.7B card) | BFCL V4 row 71.39 / 55.89 / 62.65 / 48.25 / 55.12 / 62.83 and τ³-bench row 68.01 / 56.77 / 69.44 / 33.53 / 65.98 / 67.11, with columns in the stated order; "BFCL V4: greedy decoding, up to 32,768 output tokens." | quote_found |
| S1 (Qwen3.5-4B card) | Every quoted sentence is present: licence, "Causal Language Model with Vision Encoder", the hidden layout, "thinking mode by default", the 128K advice, and the `presence_penalty` caveat. The table's BFCL-V4 and TAU2-Bench rows read 66.1 / 50.3 and 79.1 / 79.9 for Qwen3.5-9B and Qwen3.5-4B. However, that table compares Qwen3.5-4B only with larger models: GPT-OSS-120B and 20B, Qwen3-Next-80B, Qwen3-30B-A3B and Qwen3.5-9B. No other model of about 4B or under 5B appears in it, so the claim that it is "the strongest agentic 4B model" or "under 5B" by its vendor's numbers goes beyond the source. On S8's table it is also below MiniCPM5-2B on BFCL v4. The scores themselves are verified. | quote_found_but_does_not_support_claim |
| S14 (BFCL leaderboard and CSV) | The page shows "Last Updated: 2026-04-12" and the title "Berkeley Function Calling Leaderboard (BFCL) V4". The CSV rows for Qwen3-4B-Instruct-2507 (FC) (rank 54, 35.68%, non-live AST 87.88%, live 76.39%, multi-turn 22.12%), Qwen3-1.7B (FC), Llama-3.2-3B-Instruct (FC) and xLAM-2-3b-fc-r (FC) match. No rows match Qwen3.5, Gemma 4, Granite 4.2, MiniCPM5 or SmolLM3. | quote_found |

The S1 finding changes the runner-up's framing, not the ranking. The two sentences that call
Qwen3.5-4B the strongest agentic model of its size are now marked **unverified** in the
body (the answer-first section and section 4.2).
