# Axis D scout: sparse activation and partial loading

Date: 2026-11-15. Scout: Opus 5.5 (research only; no code, no GPU, nothing installed).

## Bottom line first

The owner's intuition holds for one family of models and not for the family the donor will almost certainly come from.

- In **ReLU-family models**, 1 to 10 percent of FFN neurons are active per token, and whole systems (LLM in a Flash, PowerInfer, SmallThinker) are built on that. Verified: LLM in a Flash reports "The OPT 6.7B model, for instance, exhibits a notable 97% sparsity within its FFN layer." [S9]
- In **current small SwiGLU models** (Qwen2.5, Llama 3.2 and Gemma 3 at 1B to 4B), the training-free picture is different. Their activations have no true zeros. At most about 30 to 60 percent of FFN activations can be zeroed before quality drops more than 1 percent. That means 40 to 70 percent of the FFN still computes, not 1 to 2 percent. Verified [S2]; the table is in proposal D2 below.
- **Paging is viable per task. It is not viable per token unless activation is far sparser than this.** The arithmetic is under proposal D1. Moving the right half of the FFN into VRAM once per agent turn costs well under a second. Moving even 0.5 GB per token over PCIe caps decode at about 14 to 40 tokens per second, depending on a bandwidth that WSL2 makes uncertain and that has to be measured on this machine.
- **Mixture-of-experts with experts held in system RAM is where partial loading already works on 8 GB.** One llama.cpp contributor reports a 35B-total, 3B-active Apache-2.0 MoE decoding at 36 tokens per second on an 8 GB GPU, using a hot-expert cache [S23, S24]. That figure comes from a closed, unmerged PR, and it is not reproduced. It also conflicts with the Farabi-0 goal that the model "runs entirely on the 8 GB GPU". See open question 1.

Recommended first experiment: proposal D2, a sparsity and predictability census on the donor, measured on agentic transcripts. Run it in the same GPU session as D1, a 20-minute transfer-cost profile of this machine. D1 needs no model, and it decides which of D2's numbers matter.

### How statements are labelled

- **(verified)** I opened the source in this session, and the quote appears in the Sources section.
- **(prior)** Background knowledge I did not re-check this session.
- **(inference)** My own reasoning or arithmetic.
- **(unverified)** A claim I could not find a quotable sentence for.

All quotes were taken through a web-fetch tool that extracts text from the page. The orchestrator's spot check in Task 10 should open several of them against the live pages.

---

## 1. Ranked proposals

### D2. Donor sparsity and predictability census on agentic transcripts (top pick)

- **Hypothesis.** The donor's FFN activations on tool-calling transcripts are sparse enough, and stable enough within a task, that a per-task neuron set covers most of what each token uses.
- **Rung.** measure.
- **What it measures.** The census has two parts, done in order.
  1. **Generate transcripts once (the dense reference).** Run the dense donor at its reference precision (BF16 if it fits, otherwise the highest that fits) on about 100 sandbox `dev` tasks and about 200 tool-calling `dev` items. Save the full multi-turn transcripts.
  2. **Teacher-force the transcripts through the donor with forward hooks.** Hook the input of every linear layer and the FFN intermediate vector (the input to `down_proj`). Record the following, separately for the prefill tokens and the generated tokens:
     - **(a) Sparsity tolerance.** Apply a TEAL-style magnitude threshold at 0, 25, 40, 50, 60, 70 and 80 percent [S1], to the FFN intermediate and, separately, to all linear inputs. At each level, record the KL divergence of the next-token distribution from the dense model.
     - **(b) Hot-neuron concentration.** Per layer: the fraction of neurons that carries 90 percent of the activation mass over one task, against the same fraction over all tasks pooled (a PowerInfer-style power law [S8]).
     - **(c) Predictability.** Take the per-token set of neurons kept at the tolerated level. Measure what share of that set (its recall) is covered by each of four predictors:
       - a static global hot set;
       - the set from the task's prompt, GRIFFIN-style [S15];
       - prompt plus global prior, GLASS-style [S16];
       - the previous token's set (the LLM in a Flash "windowing" assumption [S9]).
     - **(d) Generation check.** Run the tool-calling `dev` suite at the two highest tolerated levels, with masking applied during generation. This catches cases where teacher-forced KL looks fine but compounding errors in free generation do not.
  Store only per-layer aggregates (per-neuron counts per task, and running recall). Do not store per-token index sets: 36 layers × 11,008 neurons × 600k tokens is far too much to keep (inference).
- **Metrics it moves.**
  - Per-layer critical sparsity, defined as in [S2]: the highest level with at most a 1 percent drop. Here the drop is measured on tool-call score and on KL.
  - Recall of each predictor at that sparsity.
  - The task-set size divided by the all-tasks-set size.
- **Why it matters.** This is the measurement the design names as Axis D's first experiment. Every other Axis D proposal needs one of its numbers:
  - D3 needs the per-task set size and the prompt-predictor recall.
  - Neuron paging needs the previous-token recall.
  - D5 needs to know whether the FFN is both the sparsest part and the most precision-sensitive part.
- **Evidence it rests on.**
  - Small SwiGLU models tolerate only moderate training-free sparsity (verified [S2]). Instruction-tuned critical sparsity on the FFN intermediate and on all FFN inputs:

    | Model | FFN intermediate | All FFN inputs |
    |---|---|---|
    | Qwen2.5-3B | 59.80 % | 47.47 % |
    | Llama3.2-3B | 58.07 % | 36.62 % |
    | Gemma3-4B | 62.82 % | 47.78 % |

  - Those numbers come from standard benchmarks, not from tool calling. Whether agentic transcripts are more or less sparse is unknown, and that is the gap this census fills (inference).
  - Prompt-level selection keeps quality at 50 percent of FF parameters in 7B to 13B models (verified [S15]). It is unreliable for short prompts and long generations (verified [S16]).
  - Agent tasks have long system prompts and tool schemas, which favours prompt-level selection. They also have many turns of new tool output, which works against it (inference).
- **GPU-hours: about 3, budget 4.** Arithmetic, assuming a 3B donor at BF16 (inference; the throughputs are guesses scaled from the README smoke run, which reached 47 tokens per second for a 0.5B model):

  | Step | Work | Assumed rate | Time |
  |---|---|---|---|
  | Transcript generation | 100 sandbox tasks × about 800 generated tokens, plus 200 tool-call items × about 80 tokens = 96k tokens | about 25 tok/s (HF eager) | about 1.1 h |
  | Teacher-forced passes | corpus of about 400k tokens; 1 census pass plus 7 threshold passes | at least 1,000 tok/s with hooks; about 7 min per pass | about 0.9 h |
  | Generation check | 2 levels × 200 tool-call items × 80 tokens | about 25 tok/s | about 0.4 h |
  | Model loads and slack | | | about 0.5 h |

  This is three queue jobs, each under 2 hours.
- **Why it fits in 8 GB.**
  - A 3B donor at BF16 is about 6.2 GB of weights (3.09B parameters from the Qwen2.5-3B config, verified [S41]; the arithmetic is an inference).
  - Teacher forcing one transcript of at most 8k tokens adds a modest KV cache and activations, and the hooks copy only aggregates to CPU.
  - A 4B donor at BF16 (about 8 GB) does not fit. In that case the reference precision is 8-bit, and the census records that the reference was quantized.
- **What kills it.**
  - The per-task-loading line is dead for this donor if, in the middle third of layers, prompt-plus-prior recall at the critical sparsity is below 80 percent.
  - It is also dead if the tolerated FFN sparsity on tool calling is below 30 percent.
  - The "1 to 2 percent active" framing is dead for the dense donor if no layer reaches 90 percent sparsity with a tool-call drop under 1 point. This is the expected outcome given [S2], and the census should record it plainly rather than treat it as a failure of the lab.

### D1. Paging budget: transfer-cost profile of this machine

- **Hypothesis.** The machine's measured pinned host-to-device bandwidth, its pinnable-memory ceiling under WSL2, and its disk read throughput by chunk size together fix a "bytes per token" budget. That budget decides which paging designs can work at all.
- **Rung.** measure.
- **What it measures.** Each item is a microbenchmark, run on the GPU queue with no model loaded:
  1. **PCIe link.** Generation and width negotiated under load, from `nvidia-smi -q -d PCI` read during a transfer. The laptop RTX 5070's lane count is reported as x8 by one spec site and x16 by others (unverified, see [S43]), and the link that is actually negotiated can be lower still [S34].
  2. **Host-to-device and device-to-host bandwidth.** For pageable and pinned tensors, at sizes 64 KiB, 1 MiB, 16 MiB, 256 MiB and 1 GiB, with `non_blocking=True`. Add one test of overlap with a running matmul on another stream [S31].
  3. **Pinnable ceiling.** Pin in 256 MiB steps until allocation fails. Record the ceiling at the current 15 GB WSL limit and again after the raise to 22 GB [S32, S33].
  4. **Gather cost.** Gather K scattered rows of 12 KiB each (the size of one Qwen2.5-3B FFN neuron at BF16: 3 × 2048 × 2 bytes, an inference) into pinned staging, then copy once. Batching small transfers is what NVIDIA advises [S30]; this measures what it costs.
  5. **Disk to RAM.** Sequential and random reads of 4 KiB, 12 KiB, 32 KiB and 1 MiB, with a cold and a warm page cache. Run it on the WSL ext4 filesystem and on `/mnt/c` [S35], using `fio` if available, otherwise Python `os.pread` with `posix_fadvise(DONTNEED)`. LLM in a Flash found 32 KiB or larger random reads were needed for useful throughput [S9].
  6. **Disk to VRAM end to end.** safetensors `safe_open`, then `.to("cuda")`, for one transformer layer.
- **Metric.** GB/s and microseconds per transfer at each size, plus the maximum pinnable bytes. The derived output is a table of tokens per second against bytes streamed per token.
- **Why it decides paging (inference; arithmetic run this session).** Decode time per token is at least (bytes streamed per token) ÷ (bandwidth):

  | Streamed per token | at 7 GB/s | at 12 GB/s | at 20 GB/s | at 25 GB/s |
  |---|---|---|---|---|
  | 0.5 GB | 14 tok/s | 24 tok/s | 40 tok/s | 50 tok/s |
  | 1.0 GB | 7 tok/s | 12 tok/s | 20 tok/s | 25 tok/s |
  | 2.0 GB | 3.5 tok/s | 6 tok/s | 10 tok/s | 12.5 tok/s |

  The bandwidths in the table come from real measurements:
  - **7 to 8 GB/s:** an RTX 4080 on Ubuntu that negotiated PCIe gen 3 [S34].
  - **About 23 GB/s:** the same card on Windows [S34].
  - **8 to 16 GB/s:** what the Mixtral-offloading paper assumes for PCIe Gen 3 [S19].

  This machine sits somewhere in that range, and WSL2 may push it to the low end [S32, S33]. Prefill amortises weight transfer over many tokens, so it is far less sensitive (inference).
- **GPU-hours: about 0.3.** Ten transfer sizes × 3 modes × 20 repetitions is about 5 minutes. The pin-ceiling probe takes about 2 minutes. Disk tests run mostly on the CPU but are queued so the page cache is not disturbed, about 10 minutes.
- **Why it fits in 8 GB.** The largest buffer is 1 GiB.
- **Transferability.** The output is a hardware profile file, the "profile" the design asks for, and the same script produces another machine's profile. This is the most portable result on Axis D.
- **What kills paging.**
  - **Per-token paging of dense layers or neurons is dead on this machine** if pinned host-to-device bandwidth is below 6 GB/s. At D2's likely sparsity, the streamed bytes per token are then too large for agent-speed decode.
  - **Per-task paging is unaffected** unless the pinnable ceiling is below about 2 GB.
  - **Disk-level neuron paging is dead** if 12 KiB random reads deliver under 1 GB/s. In that case neurons must be clustered into bundles of 32 KiB or more before disk paging is worth trying.

### D5. Component-wise precision sensitivity map (bytes against KL)

- **Hypothesis.** Sensitivity to 4-bit weights differs by more than 3× between component classes and depths. A mixed allocation chosen from the measured map then beats uniform 4-bit on tool calling at the same weight bytes.
- **Rung.** measure. Its follow-up, choosing an allocation, is a probe.
- **What it measures.**
  - **Configurations.** Quantize one class at a time to NF4, everything else at the reference precision. There are 8 classes: q, k, v, o, gate, up, down, and embeddings/lm_head. The 7 matrix classes are taken in three depth thirds and embeddings/lm_head once, which gives 22 configurations. Add the 8 classes at 8-bit with all depths together, for about 30 configurations in total.
  - **Per configuration.** KL divergence from the reference on D2's teacher-forced transcripts (100k tokens), and the exact weight bytes.
  - **Allocations.** Greedily allocate bits by measured KL per byte, in the style of LWQ [S36]. Build three mixed allocations at the byte cost of uniform 4-bit, 4.5-bit equivalent and 6-bit equivalent. Run those, plus uniform NF4, uniform 8-bit and the reference, on the tool-calling `dev` suite.
- **Metric.** KL from the reference per GB saved, for each component. Tool-call `dev` score at equal weight bytes.
- **Prior results that make the outcome uncertain** (verified unless marked):
  - Under FP4 on Qwen2.5 at 0.5B, 7B and 14B, "MLP up- and down-projection layers consistently dominate in terms of sensitivity" [S37].
  - llama.cpp's Q4_K_M mix instead protects `attention.wv` and `feed_forward.w2` (that is, down) [S38].
  - Ordering layers by importance keeps quality close to the original with 25 to 50 percent of layers at lower bits, against 5 to 10 percent with no ordering [S36].
  - On agents, 4-bit loses only 1 to 3 percent on tool use but 10 to 15 percent on real-world application accuracy [S39]. Flat scores can hide amplified tool-calling failures [S40]. So the tool-call score alone is not enough, and the census KL plus the sandbox suite should both be reported (inference).
- **GPU-hours: about 3.**
  - About 30 configurations × (about 1.5 minutes to load and quantize + about 1.5 minutes for a 100k-token KL pass) is about 1.5 hours.
  - 6 configurations × about 15 minutes of tool-call `dev` evaluation is about 1.5 hours.
  - Two jobs.
- **Why it fits in 8 GB.** Each configuration holds at most one copy of the donor at the reference precision. The reference logits are computed once and cached to disk as the top 64 logits per token, so a 4B donor whose BF16 copy does not fit can still be compared against a reference computed in pieces (inference).
- **Precision rule.** It respects the owner's rule that precision is architecture: every configuration names its own precision per component.
- **The two precision tools.**
  - **8-bit and NF4 per module:** bitsandbytes can skip named modules (prior; bitsandbytes option name not re-checked this session, so unverified).
  - **FP8:** belongs to the separate FP8-loader experiment and is not included here.
- **What kills it.** The idea fails if every component's KL-per-byte is within 2× of the mean, so sensitivity is flat and mixed precision buys nothing over uniform. It also fails if the best mixed allocation does not beat uniform NF4 on tool-call `dev` at equal bytes; the decision rule is a paired bootstrap, and the 95% interval must exclude zero.

### D3. Per-task FFN subset: load only the neurons a task needs

- **Hypothesis.** The neuron set is chosen once from the system prompt, the tool schema and the user turn, then re-selected after each tool result. A donor whose FFN is cut to that 50 percent set scores within noise of the dense donor on tool calling, and it frees about 40 percent of weight VRAM.
- **Rung.** probe. It is training-free; if it nearly works, block-local healing is the next rung.
- **How it works.**
  - Gather the selected rows of `gate` and `up` and the columns of `down` into physically smaller matrices. This makes a smaller model, not a masked one, so the VRAM saving is real and measurable.
  - Compare two selection rules: GRIFFIN, prompt only [S15]; and GLASS, prompt plus global prior [S16].
  - Test three keep fractions: 70, 50 and 35 percent of FFN neurons.
  - Test two schedules: select once per task, or re-select at every tool result.
- **Why it is the realistic form of "doesn't load everything".** In a dense Qwen2.5-3B-shaped model, the FFN holds 2.43B of 3.09B parameters, about 79 percent (inference from the verified config [S41]). Keeping half of it saves about 1.2B parameters, which is 2.4 GB at BF16 or 0.6 GB at 4-bit.
- **What the freed VRAM is for.** It can hold a larger donor, a higher precision for sensitive parts (from D5), or a longer KV cache (inference).
- **Re-selection cost per turn.** Gathering about 1.2B parameters (2.4 GB at BF16) from pinned RAM at 12 GB/s takes about 0.2 s (inference, using D1's measured number when available). Agent turns already take seconds, so this cost is noise (inference).
- **Metric.** Tool-call `dev` score and sandbox `dev` success at each keep fraction, against the dense donor at the same precision, plus peak VRAM.
- **Win margin.** A tie or better at 50 percent (paired bootstrap, 95% interval includes or exceeds zero) together with at least 25 percent lower weight VRAM.
- **GPU-hours: about 3.6, budget 4.**
  - Screening: 12 configurations (3 fractions × 2 rules × 2 schedules) on tool-call `dev`, about 11 minutes each, is about 2.2 hours.
  - The best 3 on 50 sandbox `dev` tasks, about 27 minutes each, is about 1.4 hours.
- **Why it fits in 8 GB.** The slimmed model is smaller than the donor. The full FFN for re-selection lives in pinned system RAM: about 4.9 GB at BF16 for a 3B donor, inside both the 15 GB and the 22 GB WSL limits (inference).
- **What kills it.**
  - A drop of more than 2 points on tool-call `dev` at 70 percent kept: even mild cutting breaks tool format.
  - Or a drop that grows steadily with the number of turns. That is the GLASS-named failure, and it shows prompt statistics go stale over a multi-step task.
- **Precondition.** It should run only if D2's prompt-plus-prior recall is at least 80 percent.

### D4. Mixture-of-experts with experts held off the GPU: routing locality and the expert-cache curve

- **Hypothesis.** On agentic transcripts, expert routing in a small open MoE is local enough between adjacent tokens and adjacent layers that a GPU expert cache of 2 to 4 GB gives a hit rate above 70 percent. Decode would then be bounded by hits, not by PCIe.
- **Rung.** measure.
- **What it measures.** The measurement has two stages:
  1. **Trace routing** for an Apache-2.0 MoE on the same transcripts as D2. First choice is OLMoE-1B-7B (Apache-2.0, verified [S27]); at 4-bit it fits entirely in VRAM, so tracing is quick. Record, per layer and token, which experts were chosen. Offline, on the CPU, compute three things:
     - the reuse rate between adjacent tokens, which the Mixtral-offloading paper reports exists [S19];
     - the LRU and heat-map cache hit rate against cache size, which is the policy in the llama.cpp PR [S23];
     - the recall of next-layer experts guessed from the current layer's hidden state [S19].
  2. **Predict decode tokens per second** against expert-cache size, using D1's bandwidth. Then check one or two points on a large MoE with llama.cpp's `--n-cpu-moe` and `--moe-cache-mib` [S22]. The candidate is Qwen3.6-35B-A3B: Apache-2.0, 35B total, 3B active, 256 experts with 8 routed plus 1 shared [S24]. This check needs the orchestrator's approval to install llama.cpp, and the 22 GB WSL limit.
- **Metrics.**
  - The curve of expert-cache hit rate against VRAM spent.
  - Predicted and measured tokens per second against VRAM.
  - Tool-call `dev` score for the large MoE against the dense donor at equal VRAM. This is Track 2 evidence only; see open question 1.
- **Prior evidence.**
  - Mixtral-8x7B with offloading reached 2 to 3 tokens per second and was "bottlenecked by host-to-device bandwidth, limited by the PCIe architecture" (verified [S19]).
  - A much finer-grained modern MoE with a hot-expert cache is reported at 36 tokens per second against 17 for stock llama.cpp, at Q5, with 8 GB of VRAM (verified as the PR author's claim [S23]). The PR is closed, the claim is unreviewed, and the RAM configuration was not stated.
- **GPU-hours: about 2.5.**
  - Routing trace of about 400k tokens: about 0.3 h.
  - Reusing D2's transcripts: no generation cost. Regenerating with the MoE: about 1 h.
  - llama.cpp check at 3 cache sizes × 512 decoded tokens × 3 prompts, plus 2 tool-call `dev` runs: about 1.2 h.
- **Why it fits in 8 GB.** Only the expert cache, attention and shared parts sit in VRAM; the routed experts live in RAM. A Q4 file for 35B parameters is about 20 GB (inference: 35B × about 4.6 bits ÷ 8). That needs the 22 GB WSL limit, and it sits just under the 30 GB download rule.
- **What kills it.** A hit rate below 50 percent at a 3 GB cache on agentic transcripts would kill it. So would a measured decode rate on the large MoE below 8 tokens per second at a 3 GB cache, too slow for a 12-step agent loop (inference about the threshold).

### D6. Dense layer streaming: the floor that sparse paging must beat

- **Hypothesis.** For a dense donor too big for VRAM at its chosen precision, decode speed against the resident fraction follows the D1 bandwidth model within 30 percent. That gives a portable curve of VRAM against tokens per second for dense paging.
- **Rung.** measure.
- **What it measures.**
  - Keep the first N layers resident, with N set so that 100, 80, 60 and 40 percent of the weights stay in VRAM.
  - Stream the remaining layers from pinned RAM with a double-buffered prefetch on a side stream. Accelerate's own offload has "no pre-fetching" and moves weights "just before the forward pass" (verified [S29]), so its numbers would understate what streaming can do. This needs about 100 lines of builder code.
  - Record decode tokens per second and prefill tokens per second at 2k and 8k contexts.
- **Metric.** Tokens per second against the resident fraction, and the error of the bandwidth model.
- **GPU-hours: about 1.** 4 fractions × 2 contexts × 3 prompts × 512 tokens, at no less than 3 tokens per second, comes to about 0.7 h, plus loads.
- **Why it fits in 8 GB.** By construction, VRAM holds the resident part plus two layer buffers.
- **Candidate donor.** An 8B-class dense model at BF16 (about 16 GB) needs the 22 GB WSL limit. The same model at 8-bit (about 8 GB) fits in RAM now (inference).
- **What kills dense paging as a Farabi direction.** Decode below 5 tokens per second at 60 percent resident. Only sparse or MoE paging would remain worth pursuing.

### D7. Sparse-by-design FFN on the micro-bench

- **Hypothesis.** At equal parameters and equal training compute, a 30M-parameter model with a top-k FFN (8 percent of neurons active, Spark-style [S14]) or a ReLU² FFN loses less than 0.03 nats of validation loss against the SwiGLU baseline. Its activations are also several times more predictable from the previous token.
- **Rung.** micro.
- **Why it is here.** It is the only route to the owner's 1 to 2 percent regime that does not need billions of tokens of donor retraining (see Tried and failed). It also tests a claim about trade-offs:
  - "ReLU is more efficient as the activation function than SiLU" (verified [S13]).
  - Spark Transformer: "only 8% of FFN neurons are activated" with "competitive performance" (verified [S14]).
- **Metric.** Validation loss at equal compute, measured activation density, and D2's previous-token recall measured on the micro model.
- **GPU-hours: about 4.5.** 3 variants (SwiGLU baseline, top-k at 8 percent, ReLU²) × 3 seeds × about 30 minutes.
- **Why it fits in 8 GB.** Micro models are 10M to 50M parameters, per the design.
- **What kills it.** A validation-loss penalty above 0.05 nats for top-k at 8 percent across all three seeds. Or no gain in predictability, in which case sparsity bought nothing for paging.
- **Transfer caveat.** This is evidence about tiny models only, as the design requires.

### Ranking rationale

D2 and D1 come first because they are cheap measurements, and every build decision on this axis depends on them.

D5 is third. The owner made precision an architectural question, and it gives a curve of bytes against quality that transfers to other machines.

D3 is the most promising build. It is gated by D2.

D4 is the most direct test of "a model larger than 8 GB on disk and in RAM". It sits lower because it may fall outside Farabi-0's definition (open question 1).

D6 and D7 are supporting evidence.

---

## 2. Sources

Each entry gives the URL, the quoted sentence or sentences, and what they support. All pages were opened on 2026-11-15.

- **S1.** https://arxiv.org/abs/2408.14690 (TEAL), with details from https://arxiv.org/html/2408.14690
  - "TEAL achieves 40-50% model-wide sparsity with minimal performance degradation"
  - "Llama-3 variants show slightly more degradation compared to older Llama-2 and Mistral variants."
  - "Most models degrade significantly at 65% sparsity."
  - "TEAL is compatible with weight quantization, enabling further efficiency gains."
  - Supports: D2's threshold method and its range of levels; the expectation that newer and smaller models tolerate less.
- **S2.** https://arxiv.org/abs/2509.00454 and https://arxiv.org/html/2509.00454 (Universal Properties of Activation Sparsity in Modern LLMs, ICLR 2026)
  - "the potential for effective activation sparsity grows with model size."
  - Critical sparsity is "the highest sparsity level at which the model retains at least 99% of the performance."
  - "input sparsification is the most practical training-free approach to leveraging activation sparsity"
  - "we consider pretrained LLaMA3.1/3.2 and Qwen2.5 models"
  - Table 2 instruction-tuned rows (columns S_inter, S_all_in, S_gate, S_input, S_up): Qwen2.5-3B "59.80, 47.47, 36.90, 44.16, 36.32"; Llama3.2-3B "58.07, 36.62, 28.90, 33.28, 44.72"; Gemma3-4B "62.82, 47.78, 35.99, 42.29, 40.82".
  - Supports: the bottom line (small SwiGLU models sit at 30 to 60 percent, not 98 percent); D2's kill thresholds.
- **S3.** https://arxiv.org/abs/2310.17157 (Deja Vu)
  - "We show that contextual sparsity exists"
  - "a low-cost algorithm to predict contextual sparsity on the fly given inputs to each layer"
  - Supports: contextual sparsity as a concept. Its evidence comes from OPT, a ReLU model (see Tried and failed).
- **S4.** https://arxiv.org/abs/2412.01380 (Dynamic Input Pruning)
  - "However, more recent LLMs use SwiGLU instead of ReLU, which results in little inherent sparsity."
  - "the resulting sparsity patterns are difficult to predict, rendering previous approaches ineffective."
  - "which considers the cache state and activation magnitude to further increase cache hit rate."
  - "DIP achieves a 46% reduction in memory and 40% increase in throughput"
  - Supports: Tried and failed (predictors on SwiGLU); cache-aware selection as a later idea for D3.
- **S5.** https://arxiv.org/abs/2405.09274 (Dynamic Activation Pitfalls in LLaMA Models)
  - "we demonstrate that LLaMA models usually underperform when compared to their ReLU counterparts"
  - "the inherent complexity of dynamically predicting activation heads and neurons"
  - Supports: Tried and failed.
- **S6.** https://arxiv.org/abs/2408.11393 (First Activations Matter)
  - "these techniques often rely on ReLU activation functions"
  - "require additional parameters and training to maintain performance."
  - Supports: Tried and failed.
- **S7.** https://arxiv.org/abs/2404.08763 (CATS)
  - "even at activation sparsity levels of 50%"
  - "results in a ~15% improvement in wall-clock inference latency of token generation"
  - Supports: the modest realised speedup at 50 percent sparsity; Tried and failed (sparsity is not speed).
- **S8.** https://arxiv.org/abs/2312.12456 (PowerInfer)
  - "a small subset of neurons, termed hot neurons, are consistently activated across inputs"
  - "hot-activated neurons are preloaded onto the GPU for fast access, while cold-activated neurons are computed on the CPU"
  - "on a single NVIDIA RTX 4090 GPU"
  - Supports: D2(b), the hot-neuron concentration measure.
- **S9.** https://arxiv.org/abs/2312.11514 and https://arxiv.org/html/2312.11514 (LLM in a Flash)
  - "These methods collectively enable running models up to twice the size of the available DRAM"
  - "The OPT 6.7B model, for instance, exhibits a notable 97% sparsity within its FFN layer."
  - "Our results indicate that throughputs appropriate for sparse LLM inference are achievable on modern hardware using 32KiB or larger random reads"
  - "For smaller blocks, a substantial part of the overall read time is spent waiting for data transfer to begin."
  - "employ a low-rank predictor to identify the elements zeroed by ReLU"
  - Supports: the bottom line (ReLU models are about 97 percent sparse); D1's chunk-size test and its 32 KiB kill threshold; D2(c), the windowing predictor.
- **S10.** https://arxiv.org/abs/2310.04564 (ReLU Strikes Back)
  - "We demonstrate that using the ReLU activation function has a negligible impact on convergence and performance"
  - "we propose practical strategies to substantially reduce LLM inference computation up to three times"
  - Supports: D7.
- **S11.** https://arxiv.org/abs/2402.13516 (ProSparse)
  - "obtain high sparsity of 89.32% for LLaMA2-7B, 88.80% for LLaMA2-13B, and 87.89% for end-size MiniCPM-1B"
  - "comparable performance to their original Swish-activated versions"
  - Supports: Tried and failed (relufication works but needs extensive training).
- **S12.** https://arxiv.org/abs/2406.05955 (TurboSparse)
  - "only 2.5 billion and 4.3 billion parameters are activated per inference iteration, respectively."
  - "Evaluation results demonstrate that this sparsity achieves a 2-5x decoding speedup."
  - Supports: Tried and failed (cost of the relufication route).
- **S13.** https://arxiv.org/abs/2411.02335 (Sparsing Law)
  - "ReLU is more efficient as the activation function than SiLU."
  - "the limit value of activation sparsity varies weakly with the parameter scale."
  - Supports: D7.
- **S14.** https://arxiv.org/abs/2506.06644 (Spark Transformer)
  - "only 8% of FFN neurons are activated, and each token attends to a maximum of 256 tokens."
  - "Our method realizes sparsity via top-k masking for explicit control over sparsity level."
  - "decoding wall-time speedups of up to 1.79x on CPU and 1.40x on GPU."
  - Supports: D7.
- **S15.** https://arxiv.org/abs/2404.01365 (GRIFFIN)
  - "many trained LLMs naturally produce highly structured FF activation patterns within a sequence, which we call flocking."
  - "we show with 50% of the FF parameters, GRIFFIN maintains the original model's performance with little to no degradation."
  - Supports: D2(c) and D3.
- **S16.** https://arxiv.org/abs/2508.14302 (GLASS)
  - "prompt-only signal is often unreliable, especially for short prompts and long-form decoding."
  - "local prompt-specific activations and a global model-intrinsic prior"
  - Supports: D3's second selection rule and its turn-wise kill criterion; Tried and failed.
- **S17.** https://arxiv.org/abs/2503.23798 (FlexiDepth)
  - "Applied to Llama-3-8B, it skips 8 out of 32 layers while maintaining full benchmark performance."
  - "does not yet achieve wall-clock speedup due to varied skipping patterns and I/O overhead."
  - "generating repetitive tokens or fixed phrases requires fewer layers"
  - Supports: Tried and failed; open question 6 (overlap with Axis B).
- **S18.** https://arxiv.org/abs/2403.17887 (The Unreasonable Ineffectiveness of the Deeper Layers)
  - "minimal degradation of performance until after a large fraction (up to half) of the layers are removed."
  - Supports: open question 6 (layer-level partial loading overlaps with Axis B).
- **S19.** https://arxiv.org/abs/2312.17238 and https://arxiv.org/html/2312.17238 (Fast Inference of MoE with Offloading)
  - "some experts are reused between adjacent tokens"
  - "possible to get an accurate guess of next layer’s experts"
  - "host-to-device communication at 8-16GB/s (PCIe Gen.3)"
  - "bottlenecked by host-to-device bandwidth, limited by the PCIe architecture"
  - "run this model interactively at 2-3 tokens per second depending on the hardware"
  - Supports: D4's design; D1's bandwidth range; Tried and failed.
- **S20.** https://arxiv.org/abs/2402.07033 (Fiddler)
  - "they either suffer from the significant overhead of frequently moving data between CPU and GPU"
  - "Fiddler achieves 1.26 times speed up in single batch inference"
  - Supports: D4 (computing experts on the CPU instead of moving them); Tried and failed.
- **S21.** https://arxiv.org/abs/2303.06865 (FlexGen)
  - "Motivated by the emerging demand for latency-insensitive tasks with batched processing,"
  - "reaching a generation throughput of 1 token/s for the first time with an effective batch size of 144"
  - Supports: Tried and failed (throughput-oriented offloading does not serve batch-1 agents).
- **S22.** https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
  - "keep all Mixture of Experts (MoE) weights in the CPU"
  - "keep the Mixture of Experts (MoE) weights of the first N layers in the CPU"
  - "GPU cache size in MiB for the MoE experts kept in the CPU."
  - Supports: D4's validation tooling.
- **S23.** https://github.com/ggml-org/llama.cpp/pull/26563
  - "Measured on Qwen3.6-35B-A3B Q2_M / Q5_K_P with 8 GB VRAM"
  - "tracks a heat map of all expert usage and the hottest experts are cached on GPU"
  - The PR reports 36 tok/s against 17 tok/s for stock at Q5_K_P. This is the fetch tool's reading of the PR's numbers, not a sentence I quoted. The PR is closed.
  - Supports: the bottom line and D4's prior evidence.
- **S24.** https://huggingface.co/Qwen/Qwen3.6-35B-A3B
  - "License: apache-2.0"
  - "Number of Parameters: 35B in total and 3B activated"
  - "Number of Experts: 256"
  - "Number of Activated Experts: 8 Routed + 1 Shared"
  - "Qwen3.6 excels in tool calling capabilities."
  - Supports: D4's candidate model.
- **S25.** https://arxiv.org/abs/2507.20984 (SmallThinker)
  - "a pre-attention router that enables our co-designed inference engine to prefetch expert parameters from storage"
  - "both models exceed 20 tokens/s on ordinary consumer CPUs."
  - Supports: open question 2.
- **S26.** https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct
  - "License: apache-2.0"
  - "Activated Parameters | 0.6B"
  - "Activation Function | ReGLU"
  - "The model is trained mainly on English."
  - Supports: open question 2.
- **S27.** https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct
  - "OLMoE is licensed under the Apache 2.0 license."
  - The same card notes that the fine-tuning data is subject to "Gemma Terms of Use".
  - Supports: D4's tracing model (measurement only, not training data).
- **S28.** https://ai.google.dev/gemma/docs/gemma-3n
  - "This approach allows PLE parameters to be kept out of the model memory space, reducing resource consumption"
  - "With standard execution of the E2B model, over 5 billion parameters are loaded when executing the model."
  - "this model can be operated with an effective memory load of just under 2 billion (1.91B) parameters"
  - Supports: open question 2, the production precedent for keeping parameters out of accelerator memory. Gemma is "licensed for responsible commercial use", not Apache or MIT.
- **S29.** https://huggingface.co/docs/accelerate/concept_guides/big_model_inference (v1.15.0 docs)
  - "for the weights offloaded on the CPU, they are put on a GPU just before the forward pass and cleaned up just after"
  - "When weights are offloaded on the CPU/hard drive, there is no pre-fetching (yet, we will work on this for future versions) which means the weights are put on the GPU when they are needed and not before."
  - "Hard-drive offloading might be very slow if the hardware you run on does not have fast communication between disk and CPU (like NVMes)."
  - Supports: D6 (a custom prefetch is needed); Tried and failed.
- **S30.** https://developer.nvidia.com/blog/how-optimize-data-transfers-cuda-cc/
  - "Higher bandwidth is possible between the host and the device when using page-locked (or "pinned") memory."
  - "preferable to batch many small transfers together into a single transfer"
  - Supports: D1 items 2 and 4.
- **S31.** https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html
  - "Only pinned tensors copies to GPU on a separate stream overlap with another cuda kernel executed on the main stream"
  - "allocating a large number of tensors or sizable tensors in pinned memory can monopolize a substantial portion of RAM."
  - Supports: D1 item 2; the D3 and D6 RAM budgets.
- **S32.** https://docs.nvidia.com/cuda/wsl-user-guide/index.html
  - On pinned system memory: "availability for applications is limited."
  - "Concurrent CPU/GPU access is not supported."
  - "Full Unified Memory features are not available, so applications that rely on them may not work."
  - Supports: D1 item 3; Tried and failed (do not rely on managed memory for paging under WSL2).
- **S33.** https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235/8
  - "The limit is entirely managed by Windows, and a typical limit is 50% of system memory."
  - "the pinning limits on WSL2 are likely to be lower than what you would observe strictly on the windows side."
  - Supports: D1 item 3. This is an NVIDIA forum reply, not documentation.
- **S34.** https://forums.developer.nvidia.com/t/pinned-memory-throughput-significantly-lower-on-ubuntu-than-on-windows/352580
  - RTX 4080: "6.8 GiB/s to 7.5 GiB/s" on Ubuntu against "around 23 GiB/s" on Windows. nvidia-smi showed gen 4 x16 on Windows and gen 3 x16 on Ubuntu.
  - Supports: D1's bandwidth range and the need to read the negotiated link. This is a user report with no confirmed cause.
- **S35.** https://learn.microsoft.com/en-us/windows/wsl/filesystems
  - "For the fastest performance speed, store your files in the WSL file system if you are working in a Linux command line (Ubuntu, OpenSUSE, etc)."
  - Supports: D1 item 5.
- **S36.** https://arxiv.org/abs/2406.17415 (Layer-Wise Quantization)
  - "we quantize the most important layers to higher bit precision and less important layers to lower bits."
  - "LLM performance under variable quantization remains close to the original model until 25-50% of layers"
  - "only until 5-10% if moved using no specific ordering"
  - Supports: D5.
- **S37.** https://arxiv.org/abs/2603.08747 (Diagnosing FP4 inference)
  - "MLP up- and down-projection layers consistently dominate in terms of sensitivity."
  - "three Qwen2.5 model scales (0.5B, 7B, and 14B)"
  - Supports: D5's rival hypothesis.
- **S38.** https://github.com/ggml-org/llama.cpp/pull/1684
  - Q4_K_M "uses `GGML_TYPE_Q6_K` for half of the `attention.wv` and `feed_forward.w2` tensors, else `GGML_TYPE_Q4_K`"
  - Supports: D5's rival heuristic.
- **S39.** https://arxiv.org/abs/2505.19433 (ACBench)
  - "4-bit quantization preserves workflow generation and tool use (1%-3% drop)"
  - "but degrades real-world application accuracy by 10%-15%."
  - Supports: D5's choice of metrics.
- **S40.** https://arxiv.org/abs/2607.27275 (Flat Score, Amplified Failures)
  - "The score stays flat because the benchmark's ten-error budget absorbs the extra failures."
  - "Quantization amplifies the failure the model already exhibits at full precision"
  - Supports: the D5 metrics; the D2 weakest point (closed-loop errors).
- **S41.** https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json
  - Values as returned: hidden_size 2048, intermediate_size 11008, num_hidden_layers 36, num_attention_heads 16, num_key_value_heads 2, vocab_size 151936, tie_word_embeddings true, hidden_act "silu".
  - These are config values, not sentences. The parameter arithmetic from them (FFN 2.43B of 3.09B, 79 percent) is my inference and was computed this session.
  - Supports: D2, D3 and D1's neuron size. Qwen2.5-3B is a stand-in shape; the donor scout picks the real donor.
- **S42.** https://aiimpacts.org/?p=144, quoting Lennie (2003)
  - "the ATP available for the Na/K pump would support an average discharge rate of 0.16 spikes/s/neuron."
  - Supports: background on the owner's brain analogy only. The claim that "at most about 1 percent of cortical neurons are substantially active at once" is from Lennie (2003). I could not open that abstract (PDF unreadable, publisher 403), so it is **unverified** at the sentence level.
- **S43.** The laptop RTX 5070 PCIe lane count (x8 against x16) is **unverified**. Search snippets from third-party spec sites (gpuprix.com says x8; chipversus.com and xbenchmarks say x16) disagree, and I opened none of them. D1 measures it.

---

## 3. Tried and failed

1. **Neuron predictors built for ReLU models do not carry over to SwiGLU models.**
   - Deja Vu's predictor was shown on OPT [S3].
   - Later work found that SwiGLU "results in little inherent sparsity" and that the patterns "are difficult to predict, rendering previous approaches ineffective" [S4].
   - LLaMA models "usually underperform when compared to their ReLU counterparts" under dynamic activation [S5].
   - Router-based methods "often rely on ReLU activation functions" and "require additional parameters and training" [S6].
   - **Lesson for Farabi:** do not train a Deja Vu-style low-rank predictor for a SwiGLU donor before D2 shows that the predictable part is large.
2. **The relufication route works but costs far more than this budget.**
   - ProSparse reaches about 88 to 89 percent sparsity with comparable quality [S11].
   - TurboSparse reaches 2.5B active parameters for Mistral-7B [S12].
   - Both rely on continued training (prior). As I recall, it runs to billions of tokens; I did not open the training-token counts, so that figure is **unverified**. At about 25 tokens per second of training throughput for a 3B model on this GPU (an inference), even 1B tokens is far beyond the 6-hour job limit.
   - **Lesson:** sparse-by-design belongs on the micro-bench (D7) or comes from choosing an already sparse donor (open question 2). It does not come from retraining the donor.
3. **Activation sparsity is not wall-clock speed without custom kernels.**
   - CATS turned 50 percent sparsity into about 15 percent latency gain [S7].
   - FlexiDepth skipped a quarter of the layers but "does not yet achieve wall-clock speedup due to varied skipping patterns and I/O overhead" [S17].
   - **Lesson:** in D2 and D3, measure VRAM and quality, and do not promise speed from masks. D3 slices the matrices physically for exactly this reason.
4. **Prompt-only neuron selection breaks on short prompts and long generation** [S16]. Agent loops are long generations with changing context, which is why D3 tests re-selection per turn and has a kill criterion for drift over turns.
5. **Naive offloading is too slow for interactive use.**
   - Accelerate's CPU and disk offload has no prefetch and moves weights just before each forward pass [S29].
   - FlexGen reaches about 1 token per second only at an effective batch of 144, and is built for "latency-insensitive tasks" [S21].
   - Mixtral offloading reached 2 to 3 tokens per second and was PCIe-bound [S19].
   - Fiddler names "the significant overhead of frequently moving data between CPU and GPU" as the failure of earlier systems [S20].
   - **Lesson:** an agent at batch 1 needs either per-task paging (D3) or an expert cache with a high hit rate (D4). Plain layer streaming (D6) is the baseline that is expected to lose.
6. **Small random reads from flash waste throughput.** "For smaller blocks, a substantial part of the overall read time is spent waiting for data transfer to begin" [S9]. One BF16 FFN neuron of a 3B model is about 12 KiB, under the 32 KiB that LLM in a Flash needed (inference from [S9, S41]). Neuron-granular disk paging for small dense donors therefore starts at a disadvantage.
7. **Unified (managed) memory is not a shortcut under WSL2.** "Full Unified Memory features are not available" and "Concurrent CPU/GPU access is not supported" [S32]. Any paging design has to use explicit copies.
8. **Uniform 4-bit can look free on scores and still damage agents.** Scores stay flat because error budgets absorb failures that quantization amplifies [S40]. Real-world application accuracy drops 10 to 15 percent while tool use drops 1 to 3 percent [S39]. This is not a failure of mixed precision; it is a warning about which metrics D5 must report.

---

## 4. Top pick and its weakest point

**Top pick: D2, the donor sparsity and predictability census on agentic transcripts, run in the same GPU session as D1.** Together they cost about 3.3 GPU-hours. They answer the design's stated first Axis D question with numbers specific to agent work:

- how sparse the donor's activations are;
- how predictable they are.

D1 also turns those numbers into a statement of whether paging is viable on this machine, and on any machine whose profile is measured with the same script.

**Weakest point.** D2 measures on transcripts the dense model generated and then teacher-forces them, so it judges the sparse model on the dense model's own path. In a multi-step agent loop, a sparse model makes slightly different choices early and the errors compound. Teacher-forced KL can therefore look fine while closed-loop task success falls, exactly as flat scores hid amplified failures under quantization [S40].

Step (d) covers only single-turn tool calling, so a good D2 result is necessary but not sufficient. The closed-loop sandbox check happens only in D3. If the orchestrator can spare about 1 more GPU-hour, adding 50 sandbox `dev` tasks at the best D2 level to step (d) would close most of this gap.

A second, smaller weakness: until the evals scout's real datasets are converted, the `dev` splits may be thin, so D2's per-layer numbers could be noisy.

---

## 5. Open questions for the orchestrator

1. **Does "runs entirely on the 8 GB GPU" in the Farabi-0 definition exclude weights held in system RAM?** If it does, D4 and D6 are Track 2 evidence only, and Axis D's Track 1 contribution is D3 (per-task loading, where the working set fits in VRAM) plus D5 (precision). If RAM-resident weights are allowed, a 35B-total, 3B-active Apache-2.0 MoE [S24] with an expert cache [S23] may be the largest capability jump available. That would change the donor question.
2. **Should the donor scout consider an already sparse model?** SmallThinker-4BA0.6B is Apache-2.0, has 4B total and 0.6B active parameters, and uses ReGLU [S26]. It was designed to prefetch experts from storage [S25]. Its card says nothing about tool calling and notes it is "trained mainly on English". OLMoE-1B-7B is Apache-2.0 [S27]. Gemma 3n keeps per-layer embeddings out of accelerator memory [S28], but its licence is not Apache or MIT. A sparse donor would make the owner's intuition testable without retraining.
3. **Approvals for D4's validation step.** It needs llama.cpp installed and a download of about 20 GB, which is under the 30 GB rule. It also needs the 22 GB WSL limit, since a Q4 file of about 20 GB does not fit in 15 GB.
4. **Timing of the WSL memory raise.** D1's pin-ceiling probe should be run both before and after it. D4 and D6 depend on it.
5. **Queue semantics for CPU-heavy jobs.** Should D4 hold the GPU lock? Its expert compute runs on the CPU and saturates the 24 threads, so a concurrent CPU-side job, such as a scout's or builder's tests, would distort its numbers.
6. **Overlap with Axis B.** Token-dependent layer skipping [S17] and layer removal [S18] also count as partial loading, but they belong naturally to Axis B (early exit and adaptive depth). I left them to that scout. If the slate wants one, a "which layers each token needs" census can be added to D2's hooks at almost no extra cost: record the residual-stream change per layer.

---

## Source check (independent)

Checked 2026-11-15 by a separate source checker who did not write this report. This is a sample: five of the 43 sources, chosen because the bottom line, the top pick (D2) and D1's paging arithmetic depend on them most, with table-derived numbers preferred. The other 38 sources were not checked. Pages were read through a web-fetch tool; the S2 Table 2 values were also confirmed by a second route (raw page text search).

| Source | Claim it supports | Verdict | Note |
|---|---|---|---|
| S2, Universal Properties of Activation Sparsity, Table 2 (https://arxiv.org/html/2509.00454) | Bottom line and D2 evidence table: Qwen2.5-3B 59.80 / 47.47, Llama3.2-3B 58.07 / 36.62, Gemma3-4B 62.82 / 47.78 | quote_found | All five columns of the three instruction-tuned rows match (also confirmed in raw page text). The three quoted sentences are present. |
| S9, LLM in a Flash (https://arxiv.org/html/2312.11514) | Bottom line (OPT 6.7B 97% FFN sparsity); D1 32 KiB read threshold; Tried-and-failed 6 | quote_found | All quotes present. The 32 KiB sentence continues "across multiple threads", which the report leaves out. The low-rank predictor wording is near-verbatim ("A small low-rank predictor finds out which intermediate neurons are going to be activated"). |
| S16, GLASS (https://arxiv.org/abs/2508.14302) | D2(c), D3 selection rule and kill criterion: prompt-only signal unreliable for short prompts and long decoding | quote_found | Both quotes are in the abstract. |
| S23, llama.cpp PR 26563 (https://github.com/ggml-org/llama.cpp/pull/26563) | Bottom line and D4: 36 vs 17 tok/s at Q5_K_P on 8 GB VRAM, hot-expert cache, PR closed | quote_found | The PR table gives 35.93 vs 17.34 tok/s (2.07x), and the prose says "36 vs 17 tok/s". The PR is closed, and the author opened follow-up PRs (#26824, #30059). No RAM configuration is stated, as the report says. |
| S34, NVIDIA forum, pinned throughput Ubuntu vs Windows (https://forums.developer.nvidia.com/t/pinned-memory-throughput-significantly-lower-on-ubuntu-than-on-windows/352580) | D1 bandwidth range: RTX 4080 6.8 to 7.5 GiB/s on Ubuntu at gen 3 x16, about 23 GiB/s on Windows at gen 4 x16 | quote_found | Matches, and no cause is confirmed in the thread. Small unit point: the source gives GiB/s, and D1's table rounds to GB/s (23 GiB/s is about 24.7 GB/s). That does not change any conclusion. |

Result: 5 of 5 quote_found. No claims in the body were marked unverified as a result of this check.
