"""CPU-only regression coverage for transformers>=5.25 Hub kernels, offline loading, and generation."""

from __future__ import annotations

from contextlib import nullcontext
import importlib.util
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from farabi.eval.types import GenResult
from farabi.gpu import queue
from farabi.models import hf


class _FakeBatch(dict):
    def to(self, device):
        del device
        return self


@pytest.mark.parametrize("precision", ["bf16", "8bit", "4bit"])
def test_hf_generator_offline_load_disables_hub_kernels(
    monkeypatch: pytest.MonkeyPatch,
    precision: str,
) -> None:
    model_loader = Mock()
    tok_loader = Mock()
    tok_loader.return_value.chat_template = (
        "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>"
    )
    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", tok_loader)
    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", model_loader)
    monkeypatch.setattr(hf, "gpu_slot", lambda job: nullcontext())
    monkeypatch.setattr(queue, "gpu_slot", lambda job: nullcontext())

    gen = hf.HFGenerator("local/fixture", precision=precision, local_files_only=True)
    assert gen.name == f"local/fixture@{precision}"

    tok_loader.assert_called_once_with("local/fixture", local_files_only=True)
    model_loader.assert_called_once()
    kwargs = model_loader.call_args.kwargs
    assert kwargs["device_map"] == "cuda"
    assert kwargs["local_files_only"] is True
    assert kwargs["use_kernels"] is False
    if precision == "bf16":
        assert kwargs["dtype"] == torch.bfloat16
        assert "quantization_config" not in kwargs
    elif precision == "8bit":
        assert kwargs["quantization_config"].load_in_8bit is True
    else:
        qcfg = kwargs["quantization_config"]
        assert qcfg.load_in_4bit is True
        assert qcfg.bnb_4bit_quant_type == "nf4"
        assert qcfg.bnb_4bit_compute_dtype == torch.bfloat16


@pytest.mark.parametrize("decoding", ["greedy", "sample"])
def test_hf_generator_generate_regression_cpu_mock(
    monkeypatch: pytest.MonkeyPatch,
    decoding: str,
) -> None:
    captured_gen_kwargs: list[dict[str, object]] = []

    class _FakeModel:
        device = torch.device("cpu")
        generation_config = type("GC", (), {"eos_token_id": [151645, 151643]})()

        def eval(self):
            return self

        def generate(self, **kw):
            captured_gen_kwargs.append(dict(kw))
            return torch.tensor([[10, 11, 42, 43, 151645]], dtype=torch.long)

    class _FakeTokenizer:
        chat_template = "<tool_call></tool_call>"
        pad_token_id = 151643

        def apply_chat_template(self, messages, **kw):
            del messages, kw
            return _FakeBatch(input_ids=torch.tensor([[10, 11]], dtype=torch.long))

        def decode(self, ids):
            assert ids == [42, 43]
            return '<tool_call>{"name": "ping", "arguments": {"x": 1}}</tool_call>'

    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeTokenizer())
    monkeypatch.setattr(hf.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(hf, "gpu_slot", lambda job: nullcontext())
    monkeypatch.setattr(queue, "gpu_slot", lambda job: nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    gen = hf.HFGenerator("local/fixture", precision="bf16", decoding=decoding, local_files_only=True)
    res = gen.generate([{"role": "user", "content": "hi"}], [{"type": "function"}], 8, seed=7)

    assert isinstance(res, GenResult)
    assert res.n_tokens == 3
    assert res.malformed is False
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "ping"
    assert res.tool_calls[0].arguments == {"x": 1}

    gkw = captured_gen_kwargs[0]
    assert gkw["max_new_tokens"] == 8
    assert gkw["pad_token_id"] == 151643
    if decoding == "greedy":
        assert gkw["do_sample"] is False
        assert gkw["num_beams"] == 1
        assert gkw["temperature"] is None
        assert gkw["top_p"] is None
        assert gkw["top_k"] is None
    else:
        assert gkw["do_sample"] is True
        assert "temperature" not in gkw


def test_package_loader_and_core_graph_do_not_import_kernels_or_hf() -> None:
    code = (
        "import sys, farabi.adapters.package, farabi.core.graph; "
        "leaked = sorted(m for m in ('transformers', 'bitsandbytes', 'kernels', 'tomlkit') if m in sys.modules); "
        "assert not leaked, f'unexpected imports: {leaked}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.skipif(importlib.util.find_spec("kernels") is None, reason="kernels package not installed")
def test_from_pretrained_use_kernels_false_skips_kernelize_on_saved_tiny_qwen2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers.integrations import hub_kernels

    torch.manual_seed(13)
    cfg = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
    tiny = Qwen2ForCausalLM(cfg).eval()
    ckpt_dir = tmp_path / "tiny-qwen2"
    tiny.save_pretrained(ckpt_dir)

    kernelize_calls: list[tuple[tuple, dict]] = []
    orig_kernelize = hub_kernels._kernels_kernelize

    def _spy_kernelize(*args, **kwargs):
        kernelize_calls.append((args, kwargs))
        return orig_kernelize(*args, **kwargs)

    monkeypatch.setattr(hub_kernels, "_kernels_kernelize", _spy_kernelize)
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    loaded = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        dtype=torch.float32,
        local_files_only=True,
        use_kernels=False,
    )
    assert loaded.use_kernels is False
    assert kernelize_calls == []

    # With use_kernels omitted and USE_HUB_KERNELS=YES, transformers>=5.25 calls kernelize.
    loaded_default = AutoModelForCausalLM.from_pretrained(
        ckpt_dir,
        dtype=torch.float32,
        local_files_only=True,
    )
    assert loaded_default.use_kernels is True
    assert len(kernelize_calls) == 1
