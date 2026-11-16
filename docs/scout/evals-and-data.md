# Scout report: evaluations and data

Scout: Opus 5.5, Task 10 (evals and data brief). Date: 2026-11-15.
No code was written, no GPU was used, nothing was installed. Dataset pages, papers and
repository listings were opened in this session. Item counts for BFCL and file sizes for
Toucan were read directly from the Hugging Face file API with `curl | wc` / `grep -c`,
streamed and not saved to disk.

**Labels used in the text.** **[V]** verified: I opened the source this session, and the
number points to the Sources list. **[P]** prior: my background knowledge, not checked this
session. **[I]** inference: my own reasoning or arithmetic. **[unverified]**: a claim about
the world for which I found no quotable sentence.

**Recommendations in one line each.**

1. Tool-calling evaluation: **BFCL v3 single-turn (AST categories plus irrelevance)**,
   Apache-2.0, 2,351 items with gold calls plus 1,122 "no call" items. This needs one change
   to the Task 6 scorer, because more than half of BFCL's gold answers list several
   acceptable values.
2. Reasoning: **GSM8K-Platinum** (1,209 numeric items; MIT, with CC BY-SA 4.0 annotations).
   Add MMLU-Pro (MIT, option letters A to J) as a second suite if the 2-point rule has to
   be decided by a confidence interval.
3. Tool-use training data: **Toucan-1.5M, SFT subset** (Apache-2.0, 119k trajectories,
   generated and judged entirely by open-weight models).
4. Micro-bench corpus: **enwik8** (100,000,000 bytes, the standard byte-level benchmark).
   Its licence is inherited from 2006 Wikipedia text (GFDL), and its own page does not
   state one. The runner-up with the cleanest licence is a fixed slice of **PG-19**
   (Apache-2.0).

The main risk: none of the three candidate tool-use training sets says on its card or in its
paper that it was decontaminated against BFCL, and two of them (Toucan, xLAM/APIGen)
report BFCL results. A local decontamination pass is needed before any adapter run
(see Flags).

---

## 1. Ranked candidates per slot (in place of "Ranked proposals")

Each recommendation uses the proposal fields: rung, metric, GPU-hours with the
arithmetic, fit in 8 GB, and kill result. My throughput assumption for a 3B donor at 4-bit
is about 25 generated tokens/s at batch size 1 **[I]**. It comes from the README's measured
47 tok/s for the 0.5B smoke model in bf16 [S34], scaled down for a model about six times
larger. The figure is not measured, and every eval-hour estimate below inherits it.

### Slot 1: function-calling evaluation (at least 1,000 held-out items)

**Rank 1 (recommended): BFCL v3 single-turn, from `gorilla-llm/Berkeley-Function-Calling-Leaderboard`.**

- Licence: the dataset card's licence field is `apache-2.0`. The only licence sentence in
  the card text is "All the models, and data used to train the models are released under
  Apache 2.0." [S3] That sentence is about Gorilla's models and their training data, so the
  Apache-2.0 reading for the evaluation files rests on the metadata field **[V]**. I did not
  open the GitHub repository's LICENSE file.
- Size **[V, counted]** [S4]: simple 400, multiple 200, parallel 200, parallel_multiple 200,
  live_simple 258, live_multiple 1,053, live_parallel 16 and live_parallel_multiple 24, for
  **2,351 items with gold calls**. Irrelevance 240 and live_irrelevance 882 add **1,122
  items whose gold is "no call"**, which Task 6's scorer already handles
  (`test_no_call_when_gold_expects_none_scores_one`). The card text says "multiple (1037)"
  for the live set [S3], but the file has 1,053 items, so the card is stale. Count from the
  files.
- Format **[V]** [S4]: one JSON object per line, `{"id", "question": [[{role, content}]],
  "function": [ {name, description, parameters} ]}`. The answer file is separate, under
  `possible_answer/`, and looks like
  `{"id": "simple_0", "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]}`.
  Each argument maps to a **list of acceptable values**, and `""` means the argument may be
  omitted. Parameter types use `"dict"` where JSON Schema uses `"object"`, so the converter
  must rewrite types before a chat template sees them **[V, seen in sample]**.
- Conversion to `{messages, tools, gold}`: `messages` = `question[0]`, `tools` =
  `function` with types rewritten, and `gold` = the ground truth. **This does not fit the Task 6
  scorer as written.** About 217 of the 400 `simple` items have at least one argument with
  two or more acceptable string values **[V, approximate count by regex over the answer
  file]** [S4]. BFCL's own checker accepts any listed value [S5], and "The order of model
  outputs relative to possible answers is not required." [S5] Task 6's `score_call`
  requires the same order and a single value. Taking the first acceptable value would mark
  correct answers wrong on roughly half the items **[I]**. The fix is a small, local
  change: let a gold argument hold a list of alternatives, and let parallel calls match in
  any order. That changes the Task 6 interface, so it is the orchestrator's decision
  (Open question 1).
- Provenance: the functions are "scraped and generated from different sources of
  websites" [S5]. Live data "uses real world data" [S3] from user queries, with "only
  necessary edits to the user prompts" [S6]. The only closed model named in the pipeline is
  OpenAI's embedding model, used for deduplication [S6]. What "generated" means for v1 is
  not stated, and I could not find which model, if any, wrote the v1 questions
  **[unverified]**. This matters less than it would for training data, because BFCL would
  only be used for evaluation.
- Held-out count: a 50/50 hash split gives about 1,175 held-out items with gold calls, or
  about 1,736 if irrelevance items count toward the 1,000 **[I]**. Either way the minimum is
  met.
- Split caution **[I]**: live item ids look like `live_multiple_0-0-0`, and the three
  numbers appear to group items that share a function document **[unverified]**. Hashing
  on the full id would put siblings in both dev and held-out. I recommend hashing on the
  group prefix.
- GPU-hours for one dev pass **[I]**: about 1,736 dev items (half of 3,473). Each item is
  about 1 s of prefill for 0.5k to 1.5k tool-schema tokens, plus about 60 output tokens at
  25 tok/s (2.4 s), so about 3.5 s. That gives 1,736 × 3.5 s ≈ 6,100 s ≈ **1.7 GPU-h per
  precision**, or about 5 GPU-h for the three-precision baseline. Selecting variants on a
  fixed 500-item dev subset costs about 0.5 GPU-h per variant.
- Fits in 8 GB: this is inference only, and prompts are under 2k tokens. The 8k-context
  budget is not stressed **[I]**.
- Kill result: the converted suite scores the donor more than about 15 points away from
  the donor's own published BFCL AST number at a comparable setting. That would mean the
  converter or scorer is wrong, not the model. It also dies if decontamination (Flags)
  removes enough items to leave fewer than 1,000 held-out.

**Rank 2: hold out about 2,000 items from `Salesforce/xlam-function-calling-60k`.**

- Licence: `cc-by-4.0` [S1]. The card also says "This release is for research purposes
  only in support of an academic paper." [S1] Files are gated: "you have to accept the
  conditions to access its files and content." [S1] Downloading needs an account action by
  the owner.
- Size and format: "60,000 data" [S1], with `query`, `tools` and `answers` (each answer is
  `{name, arguments}`), all stored as JSON strings [S1]. Each item has a single gold answer,
  so it drops into the Task 6 format with no scorer change **[V/I]**.
- Generation: "The first `33,659` data entries were generated by DeepSeek." [S1] The rest
  came from Mixtral-8x22B. The APIGen paper names "the two strongest models: Mixtral-8x22B-Inst
  and DeepSeek-V2-Chat (236B)" [S2]. Both are open-weight models **[P]**, not closed.
- Why it ranks second **[I]**: a single exact gold penalises equally valid alternatives
  that BFCL accepts. It is also in-distribution with the most common tool-use training sets,
  so a held-out slice measures fit to APIGen's style more than general tool use. And
  holding it out means xLAM cannot also be used as training data unless the split is
  enforced at the API level, not only the item level.
- GPU-hours: as for rank 1, about 1 GPU-h for 1,000 dev items **[I]**.

**Rank 3 (supplement, not a replacement): `nvidia/When2Call` test.** It is licensed
"under a Creative Commons Attribution 4.0 International License" [S16], has 3,652 test
items [S16], and "evaluates tool-calling decision-making: when to generate a tool call"
[S17]. It is multiple-choice, not `{messages, tools, gold calls}`, so it cannot fill the
slot. Its generator model is not named [S16, S17] **[unverified]**.

**Not ranked:** Toucan held-out slices. Toucan is the slot 3 training pick, so evaluating
on it would measure memorisation.

### Slot 2: reasoning benchmark (at least 500 items, answer a number or option letter)

**Rank 1 (recommended): GSM8K-Platinum (`madrylab/gsm8k-platinum`).**

- Licence: the metadata says `mit`, and the card says "The further annotations we provide
  are licensed under the" CC BY-SA 4.0 [S19]. The source GSM8K is "licensed under the MIT
  License" [S18].
- Size and format: 1,209 test items [S19], each answer ending in `#### <number>` [S19]. That
  fits `score_answer`'s "last number" rule directly **[I]**.
- Why it beats plain GSM8K: the authors remove "any question that we determine to be
  poorly written" and "revise the labels of mislabeled examples" [S19]. That is 110 items
  removed and 10 relabelled out of 1,319 [S19]. GSM8K's own card estimates that "1.7% of
  problems still produce disagreements among contractors." [S18] Under a 2-point rule,
  removing roughly 1 to 2 points of label noise is worth more than the 110 lost items
  **[I]**.
- Provenance: the problems were written by people, "by hiring freelance contractors on
  Upwork" [S18]. No closed-model generation is reported.
- Statistical power **[I]**, and this is where the slot is weakest. Assume 10% of items flip
  between two variants. A 50/50 split leaves about 605 held-out items, so the standard error
  of the paired difference is sqrt(0.10/605) = 1.3 points and the 95% half-width is about
  2.5 points. **That is wider than the 2-point "not materially worse" margin.** Two fixes
  exist: (a) take dev items from the GSM8K *train* split (7,473 items, MIT [S18]) and
  hold out all 1,209 Platinum items, which brings the half-width to about 1.8; or (b) add
  MMLU-Pro as a second reasoning suite (rank 2). See Open questions 2 and 3.
- GPU-hours for one dev pass **[I]**: 605 items × (about 200 chain-of-thought tokens / 25
  tok/s + 0.3 s prefill) ≈ 605 × 8.3 s ≈ **1.4 GPU-h**. A donor that emits a long "thinking"
  block can cost ten times as much, so the card must fix `max_new_tokens` and the thinking
  mode.
- Fits in 8 GB: prompts are under 1k tokens, and this is inference only.
- Kill result: if two baseline runs of the *same* donor at two precisions differ by more
  than 2 points with an interval that includes zero, the suite cannot resolve the margin.
  Add MMLU-Pro or move to fix (a).

**Rank 2: MMLU-Pro (`TIGER-Lab/MMLU-Pro`).** Licence tag `mit` [S20]. It has 12,032 test
items [S20], with up to ten options labelled A to J [S20]. **Closed-model flag:** "we
employed GPT-4 to augment the number of choices per question from **four** to **ten**."
[S20] That is acceptable for evaluation-only use under the owner's training-data rule
**[I]**, but it should be recorded. Its size is its strength: 2,000 held-out items bring
the half-width to about 1.4 points **[I]**. The card admits "There are mistakes in the
dataset." [S20] A January 2026 fix removed a leading-space artefact that "could have been
exploited as a shortcut." [S20] Two cautions **[I]**. First, `score_answer`'s
"last option letter" rule will misread chain-of-thought text that contains words like "A"
or "I", so the prompt must force a closing `Answer: X`. Second, it tests knowledge as much
as reasoning.

**Rank 3: GSM8K test, original.** MIT, 1,319 items [S18]. Use it only if the Platinum
labels are rejected. Evidence of overfitting to it is in "Tried and failed".

**Rank 4: ARC-Challenge (`allenai/ai2_arc`).** `cc-by-sa-4.0`, 1,172 test items [S21].
Some answer keys are digits, not letters (for example `NYSEDREGENTS_2004_8_31` has key
`2`) [S21], so keys must be normalised before scoring.

**Excluded:** MATH-500. It has only 500 items [S22], so there is no room for a dev split,
and its answers are "mostly LaTeX expressions" [S22], which breaks the number-or-letter
format. No licence was displayed [S22]. GSM-Symbolic is also excluded: it is
`cc-by-nc-nd-4.0` [S23], and a format conversion may count as a derivative **[I]**. It
remains a good robustness probe to run informally, never to train on.

### Slot 3: openly licensed tool-use training data (adapter rung)

**Rank 1 (recommended): Toucan-1.5M, `SFT` configuration (`Agent-Ark/Toucan-1.5M`).**

- Licence: "This dataset is released under Apache 2.0." [S8]
- Generation, all by open-weight models: queries came from "five open-source LLMs
  (Mistral-Small, DevStral-Small, GPT-OSS, Kimi-K2, and Qwen3-32B)" [S9], trajectories
  from "Qwen3-32B, Kimi-K2, and GPT-OSS-120B" [S8], task annotation used "the Kimi-K2 model
  as the annotator" [S9], and trajectory judging used "GPT-OSS-120B as a judge" [S9]. That
  all five are open-weight is my prior **[P]**; I did not open their cards this session
  **[unverified]**. No closed commercial model appears anywhere in the pipeline as described.
- Size: 1,646,546 rows in total, 21.8 GB [S8]. The SFT subset is 119k rows [S8] in three
  parquet files of 120,248,296 + 68,862,387 + 236,386,052 bytes = **425 MB** [S10]. That is
  well under the 30 GB download rule.
- Format: `messages` with "the associated list of tools with Hermes format" in the system
  prompt [S8]. The SFT subset is "in Swift format" [S8]. The card's schema text and its
  viewer disagree on column names (`target_tools` versus `available_tools`) [S8], so check
  the actual columns before writing the converter.
- Known quality issue: "Since we primarily use community MCP servers, the data are subject
  to stability issues such as frequent connection failures." [S8] Trajectories with failed
  tools were kept on purpose. That is useful for error handling, but it is noise if the
  goal is clean call format **[I]**.
- GPU-hours **[I]**: 425 MB of parquet over 119k rows is about 3.6 KB compressed per row.
  At about 3× expansion and 4 bytes per token, that is about 2.7k tokens per trajectory. A
  QLoRA run on a 3B donor at seq 4096 with gradient checkpointing, at an assumed 1,500
  training tokens/s on this GPU **[unverified, no source]**, processes 8,000 trajectories ×
  2.7k = 21.6M tokens in about 14,400 s ≈ **4.0 GPU-h**, under the 6-hour cap. The full
  119k-row subset is about 60 GPU-h and is out of scope for one job.
- Fits in 8 GB **[I]**: 3B weights at 4-bit are about 2 GB, LoRA parameters and optimizer
  state are under 0.5 GB, and activations at seq 4096 with checkpointing are about 2 to 3
  GB. Trajectories over 4k tokens must be truncated or dropped, which skews toward short
  tasks.
- Kill result: D-tuned (the donor plus a Toucan adapter) does not beat D-base on BFCL dev
  by a paired interval excluding zero, or it drops reasoning dev by more than 2 points.
  Then try rank 2.

**Rank 2: `nvidia/Nemotron-Post-Training-Dataset-v1`, `tool_calling` split.** CC BY 4.0
[S11], 310,051 rows [S11], covering "single-turn, multi-turn, and multi-step tool-calling
scenarios" [S11]. Responses come from DeepSeek-R1-0528 and Qwen3-235B-A22B [S11], both
open-weight **[P]**. Its weakness is prompt provenance: "Prompts have been sourced from
either public and open corpus or synthetically generated." [S11] The card does not name
the corpora, so they could include xLAM-like or BFCL-like prompts **[I]**. Responses may
carry reasoning traces [S11], which inflates sequence length.

**Rank 3: `Salesforce/xlam-function-calling-60k`.** CC BY 4.0, 60k items, generated by
DeepSeek and Mixtral [S1, S2]. It is single-turn only, gated, and labelled "for research
purposes only" [S1]. That is in tension with an open release of weights trained on it
**[I]**. It is also the rank-2 *evaluation* candidate, so it is one or the other, never both.

**Rank 4: `nvidia/When2Call` train.** CC BY 4.0 [S16], 15,000 SFT and 9,000 preference
items [S16]. It is narrow but on point for "when not to call", which is the BFCL
irrelevance category. The generator model is not named **[unverified]**.

**Rank 5, provenance unknown:** `glaiveai/glaive-function-calling-v2` (`apache-2.0`,
112,960 rows [S12]), `NousResearch/hermes-function-calling-v1` (`apache-2.0`, about 11.6k
rows over five configs [S13]) and `Team-ACE/ToolACE` (`apache-2.0`, 11,300 rows [S14]).
All three meet the letter of the "openly licensed" rule. None of them names the model that
generated it. Glaive says nothing [S12]. Hermes says "The synthetic data generation was led
by @interstellarninja" [S13]. ToolACE's paper says only "an agent powered by a frontier
LLM" [S15]. **I cannot rule out closed-model generation for any of the three
[unverified].** If a closed model wrote them, the dataset licence may conflict with that
model's terms **[I]**. I would use them only after the owner accepts that risk.

### Slot 4: small openly licensed corpus for sub-hour byte-level micro-bench runs

**Rank 1 (recommended): enwik8.**

- What and size: the first 10^8 bytes of "the English Wikipedia dump on Mar. 3, 2006"
  [S26]. It is 100,000,000 bytes, the Hutter Prize file [S26].
- Licence **[unverified]**: the enwik8 page states no licence for the text [S26]. Wikipedia
  says "all text published before June 15th, 2009 on Wikipedia was released under the
  GFDL" [S27], so enwik8 inherits the GFDL. That is copyleft. Micro-bench models are not
  released, so I judge the risk as low **[I]**, but it is the owner's call (Open question 5).
- Why it fits **[I]**: `farabi micro` reads raw bytes and holds out the last 10%
  (`VAL_FRACTION = 0.1`) [S34]. On enwik8 that is exactly the last 10M bytes, the
  conventional validation-plus-test region, so `val_loss` lines up with published byte-level
  numbers. The best of those is "1.06 on enwik8" for a "deep (64-layer) transformer" [S32].
  This is a public method curve someone else can re-run, which serves the owner's
  transferability goal.
- Sub-hour arithmetic **[I]**: a 20M-parameter model costs about 6 × 20M = 1.2e8 FLOPs per
  byte. At an assumed 15 TFLOPs effective bf16 on the laptop GPU **[unverified]**, that is
  about 125k bytes/s, or 150M bytes in 20 minutes: about 1.7 passes over the 90M training
  bytes. A 50M model gets about 0.7 passes in 20 minutes. There is enough data that
  repetition does not dominate, and a sub-hour run is not starved.
- GPU-hours: 0.33 to 1 per run by construction. A two-block × three-seed comparison at 20
  minutes costs 2 GPU-h.
- Fits in 8 GB: a 50M-parameter model with AdamW state is under 1 GB, plus activations at
  seq 1,024.
- Kill result: seed-to-seed spread of the baseline block's val loss at 20 minutes is
  larger than the differences the micro-bench is meant to detect (about 0.02 nats/byte,
  my guess at a useful resolution). Then runs must be longer, or the corpus does not
  matter and the run length does.

**Rank 2: PG-19, a fixed slice of books by id (`deepmind/pg19`).** "The dataset is licensed
under Apache License, Version 2.0" [S29]. The books were "published before 1919" [S29].
Its strengths are the cleanest licence of the four and long documents, which suit Axis A
long-context and memory probes. Its weaknesses are the 11.51 GB full download [S29] and
the lack of a byte-level small-model reference curve **[P]**. Pin the slice (for example,
train books in id order up to 100 MB) in the card.

**Rank 3: WikiText-103 raw (`Salesforce/wikitext`).** The card text says "CC BY-SA 4.0",
but its tags list `cc-by-sa-3.0` and `gfdl` [S28], which is inconsistent. The generated
dataset is 549.42 MB [S28], from "verified Good and Featured articles" [S28]. It is cleaner
prose than enwik8's raw XML. Its official validation and test sets are small, so
farabi's last-10% rule would not use them.

**Rank 4: FineWeb-Edu, a fixed slice of `sample-10BT`.** `odc-by` [S30], 9.67M rows in
sample-10BT [S30]. It is modern web text and the best match to a donor's pretraining
distribution. It needs a pinned shard and offset to stay reproducible. The card I read
does not say which model produced the educational-quality annotations **[unverified]**.

**Excluded:** TinyStories. Its licence is `cdla-sharing-1.0` [S31]. **Closed-model flag:**
the card describes it as "synthetically generated (by GPT-3.5 and GPT-4) short stories"
[S31], which fails the owner's rule that training data be openly licensed *or* generated by
open-weight models in spirit, because the text is closed-model output. Tiny Shakespeare
is also excluded: it is "a single (1MB) file" [S33], a run "takes about 3 minutes" on an A100
[S33], and a 20 to 50M model will memorise it within a sub-hour run **[I]**. Its licence
was not checked **[unverified]**.

### Flags: overlap between training and evaluation candidates

1. **Toucan and xLAM/APIGen versus BFCL: no decontamination is stated.** Toucan's authors
   "assess the performance of Toucan across several key tool-agentic benchmarks, including
   BFCL V3" [S9]. The Toucan paper sections and card I read have no decontamination
   statement [S8, S9]. APIGen evaluates on BFCL and, in the text I read, says nothing about
   overlap [S2]. Its APIs come from ToolBench and RapidAPI ("We primarily sourced APIs from
   ToolBench" [S2]), while BFCL's functions are "scraped and generated from different
   sources of websites" [S5]. Shared public APIs are plausible **[I]**. **Action for Task
   11:** before any adapter run, drop every training item whose user turn shares a 13-gram
   with a BFCL item, or whose tool name plus parameter-name set equals a BFCL function's.
   Record the drop counts on the card. This is a CPU-only measurement.
2. **Nemotron tool_calling prompts** are from unnamed "public and open corpus" sources
   [S11], so the same check applies. If xLAM is used for evaluation (slot 1, rank 2),
   Nemotron and any xLAM-derived set are suspect training data.
3. **BFCL dev versus held-out:** sibling items that share a function document must not be
   split across dev and held-out (slot 1, split caution).
4. **GSM8K:** neither Toucan nor the BFCL files contain GSM8K items, as far as their cards
   describe **[I]**. The donor itself may well have seen GSM8K test items (see "Tried and
   failed"). Because D-base, D-tuned and Farabi-0 share the donor, that contamination biases
   all arms equally. It inflates absolute scores, not the difference the lab measures
   **[I]**.
5. **enwik8 and WikiText-103** are both Wikipedia. Neither is an evaluation set, so there is
   no leakage issue.

### Flags: data generated by a closed commercial model

| Dataset | Slot | What its own page says | Verdict |
|---|---|---|---|
| TinyStories | 4 | "synthetically generated (by GPT-3.5 and GPT-4)" [S31] | Excluded from training |
| MMLU-Pro | 2 | "we employed GPT-4 to augment the number of choices" [S20] | Evaluation only, recorded |
| BFCL Live | 1 | dedup with "OpenAI's text-embedding-3-small model" [S6] | Not generation; acceptable |
| BFCL v1 | 1 | "scraped and generated" [S5], generator not named | **unverified** |
| ToolACE | 3 | "an agent powered by a frontier LLM" [S15] | **unverified**, rank 5 |
| glaive v2, hermes v1, When2Call | 3 | generator not named [S12, S13, S16] | **unverified** |
| Toucan, xLAM, Nemotron v1 | 3 | open-weight generators named [S8, S9, S1, S2, S11] | Clean on this axis |

---

## 2. Sources

All opened on 2026-11-15. Quotes are as returned by the page fetch. Where a page gave only
a field value, the field value is quoted.

- **S1** https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k. License field
  "cc-by-4.0". "This repo contains 60,000 data collected by" APIGen. "Note that we format
  the `query`, `tools`, and `answers` to a string." "The first `33,659` data entries were
  generated by DeepSeek." "This repository is publicly accessible, but you have to accept
  the conditions to access its files and content." "This release is for research purposes
  only in support of an academic paper." Supports slot 1 rank 2 and slot 3 rank 3.
- **S2** https://arxiv.org/html/2406.18518 (APIGen). "We primarily sourced APIs from
  ToolBench." "the two strongest models: Mixtral-8x22B-Inst and DeepSeek-V2-Chat (236B)."
  No sentence on BFCL overlap was found in the text read. Supports slot 1 rank 2, slot 3
  rank 3, and overlap flag 1.
- **S3** https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard.
  Metadata "apache-2.0". "All the models, and data used to train the models are released
  under Apache 2.0." "Simple (400 AST/100 Exec)". "multiple (1037)". "Our second release
  uses real world data". Supports slot 1 rank 1 (licence, provenance, stale count).
- **S4** https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/possible_answer/BFCL_v3_simple.json
  and the sibling `BFCL_v3_*.json` files, counted with `grep -c '^{"id"'` this session.
  Data line: `{"id": "simple_0", "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]}`.
  Supports the item counts, the format, and the alternatives finding (about 217 of 400).
- **S5** https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html.
  "Our evaluation JSON functions are scraped and generated from different sources of
  websites." "it extracts the arguments from the AST and check if each parameter can be
  found and exact matched in possible answers." "The order of model outputs relative to
  possible answers is not required." Supports slot 1 rank 1 (scorer change, provenance).
- **S6** https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html. "We use OpenAI's
  text-embedding-3-small model to further deduplicate user queries." "we only make
  necessary edits to the user prompts." "We start-off with 64,517 queries (post basic
  filtering for spam)." "we are only left with less than 3% of the original data."
  Supports slot 1 provenance, the closed-model table, and "Tried and failed".
- **S7** https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/CHANGELOG.md.
  "Fix wrong date in ground truth for `live_simple_205-116-13`." "Fix ground truth for
  `multi_turn_base_154`." "BFCL V4 release:" Supports "Tried and failed" (label errors) and
  pinning a commit.
- **S8** https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M (card and README.md). "This
  dataset is released under Apache 2.0." "We include trajectories generated by Qwen3-32B,
  Kimi-K2, and GPT-OSS-120B, each stored under separate configurations." "we provide a
  carefully curated SFT subset that is readily available for model fine-tuning in Swift
  format." "The system prompt includes the associated list of tools with Hermes format."
  "Since we primarily use community MCP servers, the data are subject to stability issues
  such as frequent connection failures." Row count "1,646,546", file size "21.8 GB", "SFT
  (119k rows)". Supports slot 3 rank 1.
- **S9** https://arxiv.org/html/2510.01179 (Toucan paper). "utilized five open-source LLMs
  (Mistral-Small, DevStral-Small, GPT-OSS, Kimi-K2, and Qwen3-32B) as task generators."
  "We employed the Kimi-K2 model as the annotator." "We then employ GPT-OSS-120B as a judge
  to annotate each trajectory." "We assess the performance of Toucan across several key
  tool-agentic benchmarks, including BFCL V3." Supports slot 3 rank 1 and overlap flag 1.
- **S10** https://huggingface.co/api/datasets/Agent-Ark/Toucan-1.5M/tree/main/SFT. Listing
  fragments: `"size":120248296 ... "path":"SFT/train-00000-of-00003.parquet"`,
  `"size":68862387 ... "train-00001-of-00003.parquet"`, `"size":236386052 ...
  "train-00002-of-00003.parquet"`. Supports the SFT subset size and the GPU-hour
  arithmetic.
- **S11** https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1. "This
  dataset is licensed under the Creative Commons Attribution 4.0 International License (CC
  BY 4.0)." Table: tool_calling "310,051". "The tool-calling split covers single-turn,
  multi-turn, and multi-step tool-calling scenarios." "Prompts have been sourced from either
  public and open corpus or synthetically generated." Responses from "DeepSeek-R1-0528" and
  "Qwen3-235B-A22B". "some prompts containing responses for both reasoning on and off
  modes." Supports slot 3 rank 2 and overlap flag 2.
- **S12** https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2. License
  "apache-2.0". Rows "112,960". No generator stated. Supports slot 3 rank 5.
- **S13** https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 (and its
  README.md). "license: apache-2.0." "The synthetic data generation was led by
  @interstellarninja in collaboration with @NousResearch." Config row counts 1.89k, 1.89k,
  5.21k, 1.34k and 1.24k. Supports slot 3 rank 5.
- **S14** https://huggingface.co/datasets/Team-ACE/ToolACE. License "apache-2.0". "Number of
  rows: 11,300." "To ensure data accuracy, we implement a dual-layer verification system
  combining rule-based and model-based checks." Supports slot 3 rank 5.
- **S15** https://arxiv.org/html/2409.00920 (ToolACE paper). "an agent powered by a frontier
  LLM." The three dialog agents are "each simulated by an LLM." Supports the closed-model
  table (unverified).
- **S16** https://huggingface.co/datasets/nvidia/When2Call. "This dataset is licensed under
  a Creative Commons Attribution 4.0 International License." "num_rows: 3652." The SFT set
  has 15,000 items and the preference set 9,000. Data collection method "Synthetic".
  Supports slot 1 rank 3 and slot 3 rank 4.
- **S17** https://arxiv.org/abs/2504.18851 (When2Call). "We develop a new benchmark,
  When2Call, which evaluates tool-calling decision-making: when to generate a tool call,"
  Supports slot 1 rank 3.
- **S18** https://huggingface.co/datasets/openai/gsm8k. "licensed under the MIT License."
  "by hiring freelance contractors on Upwork (upwork.com)." "1.7% of problems still produce
  disagreements among contractors." Train 7,473 and test 1,319. Supports slot 2 ranks 1 and 3.
- **S19** https://huggingface.co/datasets/madrylab/gsm8k-platinum. Metadata "mit". "The
  further annotations we provide are licensed under the" CC BY-SA 4.0. "We revise the labels
  of mislabeled examples." The card says it will "remove any question that we determine to be
  poorly written". 1,209 test rows, with 110 removed and 10 relabelled. Answer format
  "#### 3". Supports slot 2 rank 1.
- **S20** https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro. Tag "License: mit". "we employed
  GPT-4 to augment the number of choices per question from **four** to **ten**." "There are
  mistakes in the dataset. If you find anyone, please paste the question_id to the issue
  page." The January 2026 fix is for an issue that "could have been exploited as a
  shortcut." 12,032 test items, each "typically has **ten** multiple-choice options".
  Supports slot 2 rank 2 and the closed-model table.
- **S21** https://huggingface.co/datasets/allenai/ai2_arc. "cc-by-sa-4.0". ARC-Challenge has
  1,119 train, 299 validation and 1,172 test items. "`answerKey`: a `string` feature." Item
  NYSEDREGENTS_2004_8_31 has numeric labels. Supports slot 2 rank 4.
- **S22** https://huggingface.co/datasets/HuggingFaceH4/MATH-500. "test (500 rows)". Answers
  are mostly LaTeX, for example `\frac{14}{3}`. No licence shown. Supports the MATH-500
  exclusion.
- **S23** https://huggingface.co/datasets/apple/GSM-Symbolic. "cc-by-nc-nd-4.0". The main
  config has 5k rows. Supports the GSM-Symbolic exclusion.
- **S24** https://arxiv.org/abs/2405.00332 (GSM1k). "When evaluating leading open- and
  closed-source LLMs on GSM1k, we observe accuracy drops of up to 8%," "with several
  families of models showing evidence of systematic overfitting across almost all model
  sizes." Supports "Tried and failed" and overlap flag 4.
- **S25** https://arxiv.org/abs/2410.05229 (GSM-Symbolic). "the performance of all models
  declines when only the numerical values in the question are altered." "Adding a single
  clause that seems relevant to the question causes significant performance drops (up to
  65%)." Supports "Tried and failed".
- **S26** http://mattmahoney.net/dc/textdata.html. "The test data for the Large Text
  Compression Benchmark is the first 109 bytes of the English Wikipedia dump on Mar. 3,
  2006." ("109" is 10^9 with the superscript lost.) "Results are also given for the first
  108 bytes, which is also used for the [Hutter Prize]." Supports slot 4 rank 1.
- **S27** https://en.wikipedia.org/wiki/Wikipedia:Copyrights. "Since all text published
  before June 15th, 2009 on Wikipedia was released under the GFDL," "Most of Wikipedia's
  text and many of its images are co-licensed under the Creative Commons
  Attribution-ShareAlike 4.0 International License (CC BY-SA)." Supports the enwik8 licence
  inference.
- **S28** https://huggingface.co/datasets/Salesforce/wikitext. "The dataset is available
  under the Creative Commons Attribution-ShareAlike License (CC BY-SA 4.0)." Tags
  `cc-by-sa-3.0` and `gfdl`. "extracted from the set of verified Good and Featured articles
  on Wikipedia." Generated dataset 549.42 MB. Supports slot 4 rank 3.
- **S29** https://huggingface.co/datasets/deepmind/pg19. "The dataset is licensed under
  Apache License, Version 2.0." The dataset includes books "that were published before
  1919." Generated dataset 11.51 GB. Supports slot 4 rank 2.
- **S30** https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu. "odc-by".
  "sample-10BT (9.67M rows)". Supports slot 4 rank 4.
- **S31** https://huggingface.co/datasets/roneneldan/TinyStories. "cdla-sharing-1.0".
  "synthetically generated (by GPT-3.5 and GPT-4) short stories that only use a small
  vocabulary." Supports the TinyStories exclusion and the closed-model table.
- **S32** https://arxiv.org/abs/1808.04444. "1.13 bits per character on text8 and 1.06 on
  enwik8." "deep (64-layer) transformer model with fixed context." Supports the enwik8
  reference curve.
- **S33** https://github.com/karpathy/nanoGPT. "we download it as a single (1MB) file." "On
  one A100 GPU this training run takes about 3 minutes." Supports the Tiny Shakespeare
  exclusion.
- **S34** Local repository: `/home/ray-aqno/farabi/src/farabi/micro/train.py` line 24
  `VAL_FRACTION = 0.1`, and line 3 "The corpus is read as raw bytes (vocabulary 256)".
  `/home/ray-aqno/farabi/README.md` reports `"tokens_per_s": 47.0` for
  Qwen2.5-0.5B-Instruct in bf16. Supports the slot 4 split alignment and the throughput
  anchor.

## 3. Tried and failed

- **GSM8K as a clean measure of reasoning has failed before.** On a freshly commissioned
  look-alike set, "we observe accuracy drops of up to 8%," with "several families of models
  showing evidence of systematic overfitting" [S24]. Changing only the numbers lowers
  every model's score, and one irrelevant clause causes drops "up to 65%" [S25]. Lesson for
  Farabi **[I]**: absolute GSM8K numbers are inflated. Use the suite only for paired
  differences on the same donor, which is what the lab does.
- **GSM8K's labels are not fully clean.** GSM8K-Platinum removed 110 items and relabelled 10
  [S19]. GSM8K's own card puts residual disagreement at 1.7% [S18].
- **MMLU-Pro shipped with a shortcut and with label errors.** The leading-space artefact
  "could have been exploited as a shortcut" until January 2026 [S20], and "There are
  mistakes in the dataset." [S20] Pin the dataset revision.
- **BFCL ground truth has had errors**, for example "Fix wrong date in ground truth for
  `live_simple_205-116-13`." [S7] The Hugging Face copy is named `BFCL_v3_*`, and its card
  count for live_multiple (1037) does not match the file (1,053) [S3, S4]. Pin a GitHub
  commit, not "latest".
- **Raw real-world function-calling data is mostly unusable.** BFCL Live started from
  64,517 queries and kept "less than 3% of the original data" [S6].
- **Community MCP servers fail often**, and Toucan kept many partly failed trajectories on
  purpose [S8].
- **Naive conversion of BFCL to a single gold call fails.** This one I measured, not
  something a paper reported. About 217 of 400 `simple` items allow several values [S4],
  so first-value conversion would mark correct calls wrong on roughly half of them.
- I found no published report of an attempt to train on Toucan and decontaminate against
  BFCL. That gap is itself the risk in overlap flag 1.

## 4. Top pick and its weakest point

**Top pick: BFCL v3 single-turn as the held-out tool-calling suite.** It is the one choice
that decides whether "Farabi-0 beats its donor" means anything. It is Apache-2.0 by its
card's licence field. It is mostly human-curated or real-user data. It is large enough:
2,351 gold-call items plus 1,122 no-call items. And it is the field's common yardstick, so
a Farabi transformation can be compared with published numbers on other people's models.

**Its weakest point: it is the field's common yardstick.** Every tool-use dataset on this
list that reports results reports them on BFCL. None says it was decontaminated against
BFCL [S2, S8, S9], and donor models are likely tuned toward it **[I]**. Contamination of
the donor affects D-base, D-tuned and Farabi-0 equally, so it does not bias the comparison.
Contamination of the *adapter* data would favour every tuned arm over D-base, and could
make D-tuned look stronger than it is. The local decontamination pass in overlap flag 1 is
therefore part of adopting BFCL, not optional. The second weakness is mechanical: the Task 6
scorer must accept per-argument alternatives and unordered parallel calls, or the suite
mis-scores about half its items.

## 5. Open questions for the orchestrator

1. **Scorer change.** Will you approve extending Task 6's `score_call` so a gold argument
   may be a list of acceptable values (BFCL `""` meaning "may be omitted"), and parallel
   calls may match in any order? Without it, BFCL cannot be used, and xLAM (rank 2) is the
   drop-in instead.
2. **Split rule.** Task 11 fixes dev and held-out by item-id hash. Two exceptions would help.
   (a) Hash BFCL live items on their group prefix, so siblings sharing a function document
   do not straddle the split. (b) For reasoning, take dev from the GSM8K *train* split and
   hold out all 1,209 GSM8K-Platinum items. Is that allowed?
3. **The 2-point reasoning rule.** Is "not materially worse" a point estimate or a
   confidence-interval bound? At about 605 held-out items the 95% half-width is about 2.5
   points **[I]**, so an interval-based rule cannot be met without option 2(b) or adding
   MMLU-Pro.
4. **Do BFCL irrelevance items (gold = no call) count toward the 1,000 held-out
   tool-calling items?** They test a real agent skill, but they are easier to game by a
   model that rarely calls tools. I suggest counting them but also reporting the gold-call
   subset separately.
5. **Licences.** Are copyleft corpora (enwik8 under GFDL, WikiText under CC BY-SA)
   acceptable for the micro-bench, given micro models are never released? If not, use the
   PG-19 slice (Apache-2.0). Are rank-5 tool sets whose generator model is not stated
   acceptable at all?
6. **xLAM gating.** If xLAM is used anywhere, the owner must accept its access conditions
   on Hugging Face. That is an account action I cannot take.
7. **Thinking mode.** The reasoning and tool-calling cards must fix the donor's thinking
   on or off and `max_new_tokens`. The eval-hour estimates above assume short outputs, and
   a thinking donor could multiply them by ten.

## Source check (independent)

Checked 2026-11-15 by a separate checker who did not write this report. This is a sample:
five of the 34 sources, chosen because the top picks (BFCL v3, GSM8K-Platinum, Toucan SFT)
rest on them. The other 29 sources were not checked.

| Source | What was checked | Verdict |
|---|---|---|
| S3 (BFCL dataset card) | Licence field `apache-2.0`; "All the models, and data used to train the models are released under Apache 2.0."; "Simple (400 AST/100 Exec)"; "multiple (1037)"; "Our second release uses real world data" | quote_found |
| S4 (BFCL v3 data files) | Recounted `^{"id"` lines in each `BFCL_v3_*.json` file: 400, 200, 200, 200, 258, 1,053, 16, 24 (= 2,351), and 240 + 882 (= 1,122), all as the report says. The `simple_0` answer line matches exactly. | quote_found |
| S8 (Toucan-1.5M card) | "This dataset is released under Apache 2.0."; the three trajectory generators; "Swift format"; "Hermes format"; the "stability issues" sentence. The config `num_examples` values add up to 1,646,546, and the SFT config has 119,287 rows. | quote_found |
| S9 (Toucan paper, arXiv HTML) | "five open-source LLMs (Mistral-Small, DevStral-Small, GPT-OSS, Kimi-K2, and Qwen3-32B)"; "Kimi-K2 model as the annotator"; "GPT-OSS-120B as a judge"; "including BFCL V3". The words "contamination" and "decontamination" do not appear in the HTML, which fits overlap flag 1. | quote_found |
| S19 (GSM8K-Platinum card) | Licence `mit`; the CC BY-SA 4.0 annotations sentence; "We revise the labels of mislabeled examples"; "poorly written"; `num_examples: 1209`. The cleaning table reads 1319, 219 flagged, 110 rejected, 10 re-labelled, 1209. The answer ends in "#### 3". | quote_found |

One note on S4, which does not change its verdict. The report's "about 217 of 400 `simple`
items" figure was not reproduced. Counting the items that have an argument with two or more
acceptable string values gives 197. Counting any argument with two or more acceptable
values of any type gives 263. The conclusion that roughly half the items allow alternatives
holds either way.
