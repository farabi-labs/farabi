# Smoke model

> Historical run. The meter reported allocated tensor memory. Generation inherited
> the model’s sampling settings. See the [source audit](experiments/2026-12-24-november-source-audit.md).

`SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"` (exported from `src/farabi/models/hf.py`).

| | |
|---|---|
| Model | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), snapshot `7ae557604adf67be50417f59c2c2f167def9a775` |
| Licence (quoted from the card's front matter) | `license: apache-2.0`, `license_link: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE` |
| Size | "Number of Parameters: 0.49B" (card); 494,032,768 by the Hub's safetensors count; about 1 GB of weights |
| Tools in chat template | Yes. With `tools=` the template lists each tool as JSON inside `<tools></tools>` and asks for `<tool_call>{"name": ..., "arguments": ...}</tool_call>`. `parse_tool_calls` uses those tags. |

## Why not the first choice

`HuggingFaceTB/SmolLM2-135M-Instruct` is Apache-2.0 (card: `license: apache-2.0`).
Its chat template renders only `role` and `content` and never reads `tools`, so tool
definitions passed with `tools=` would be dropped without any error. The card also says
function calling is supported only "for the 1.7B". `SmolLM2-360M-Instruct` has the same
template. Both were rejected because the smoke model has to exercise the tool path.

## Checked on this machine (2026-11-15)

Prompt "Use the add tool to add 17 and 25." with one `add` tool, 64 new tokens, seed 0.
All three precisions returned `<tool_call>{"name": "add", "arguments": {"a": 17, "b": 25}}</tool_call>`,
which parsed to one well-formed call.

| precision | linear layer | peak VRAM (MiB) |
|---|---|---|
| bf16 | `Linear`, bfloat16 | 981 |
| 8bit | `Linear8bitLt`, int8 | 648 |
| 4bit (NF4, bf16 compute) | `Linear4bit`, uint8 | 503 |

Versions: torch 2.15.0+cu134, transformers 5.23.0, bitsandbytes 0.50.2. bitsandbytes logs
"No prebuilt binary for CUDA 13.4, loading CUDA 13.2 instead". It still loaded and generated.
