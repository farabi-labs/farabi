"""Tests for Llama/Qwen2 donor transplant adapter and HF-free safetensors package loader."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from farabi.adapters.llama_like import (
    build_llama_like_spec,
    map_llama_like_state_dict,
    transplant_hf_model,
)
from farabi.adapters.package import load_graph_package
from farabi.core.contracts import ExecContext
from farabi.core.graph import save_graph_spec
from farabi.profiles import HardwareProfile

_TINY_PROFILE = HardwareProfile(
    id="tiny-cpu",
    vram_total_mib=8192,
    torch_usable_mib=7500,
    idle_context_mib=0,
    vram_budget_mib=7500,
    ram_gb=16.0,
    target_context=128,
    allow_cpu_offload=True,
    num_gpus=1,
    measured=False,
)


def _make_tiny_qwen2(*, tie_word_embeddings: bool = True) -> Qwen2ForCausalLM:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        hidden_size=64,
        intermediate_size=172,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        rope_theta=1e6,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    return model


def _make_tiny_llama(*, tie_word_embeddings: bool = False, attention_bias: bool = False) -> LlamaForCausalLM:
    torch.manual_seed(11)
    cfg = LlamaConfig(
        hidden_size=64,
        intermediate_size=172,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        rope_theta=5e5,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tie_word_embeddings,
        attention_bias=attention_bias,
    )
    model = LlamaForCausalLM(cfg).eval()
    return model


def _write_package(tmp_path: Path, spec, mapped_sd: dict[str, torch.Tensor]) -> Path:
    pkg_dir = tmp_path / spec.id
    pkg_dir.mkdir(parents=True, exist_ok=True)
    save_graph_spec(spec, pkg_dir / "graph.yaml")
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in mapped_sd.items()},
        str(pkg_dir / "model.safetensors"),
    )
    return pkg_dir


def test_build_and_load_tiny_qwen2_tied_roundtrip(tmp_path: Path) -> None:
    hf_model = _make_tiny_qwen2(tie_word_embeddings=True)
    spec = build_llama_like_spec(
        hf_model.config.to_dict(),
        graph_id="tiny-qwen2-tied",
        target_profile=_TINY_PROFILE.id,
        precision="fp32",
        placement="cpu",
        license="apache-2.0",
        source_weights={
            "format": "safetensors",
            "path": "model.safetensors",
            "adapter": "llama_like",
            "donor_id": "in-memory/tiny-qwen2",
        },
    )

    assert spec.nodes["attn_0"].config["qkv_bias"] is True
    assert spec.nodes["attn_0"].config["o_bias"] is False
    assert spec.nodes["attn_0"].config["rope_theta"] == pytest.approx(1e6)
    assert spec.readouts["lm_head"].config["tied_from"] == "encoder.embed.weight"

    mapped = map_llama_like_state_dict(hf_model.state_dict(), spec)
    assert "readouts.lm_head.weight" not in mapped
    assert "encoder.embed.weight" in mapped

    pkg_dir = _write_package(tmp_path, spec, mapped)
    raw_saved = load_file(str(pkg_dir / "model.safetensors"))
    assert "readouts.lm_head.weight" not in raw_saved

    loaded = load_graph_package(pkg_dir, profile=_TINY_PROFILE, mode="eval")
    assert loaded.readouts["lm_head"].weight is loaded.encoder.embed.weight
    assert torch.equal(loaded.encoder.embed.weight, hf_model.model.embed_tokens.weight)
    assert torch.equal(loaded.nodes["attn_0"].q_proj.bias, hf_model.model.layers[0].self_attn.q_proj.bias)

    tokens = torch.randint(0, 128, (2, 13))
    with torch.no_grad():
        hf_logits = hf_model(input_ids=tokens).logits
        mod_out, _ = loaded(tokens, None, ExecContext(mode="eval", seq_len=tokens.size(1)))
    assert torch.allclose(mod_out["logits"], hf_logits, atol=1e-5, rtol=1e-5)


def test_build_and_load_tiny_llama_untied_roundtrip(tmp_path: Path) -> None:
    hf_model = _make_tiny_llama(tie_word_embeddings=False, attention_bias=False)
    spec = build_llama_like_spec(
        hf_model.config.to_dict(),
        graph_id="tiny-llama-untied",
        target_profile=_TINY_PROFILE.id,
        precision="fp32",
        placement="cpu",
        license="other",
    )

    assert spec.nodes["attn_0"].config["qkv_bias"] is False
    assert spec.nodes["attn_0"].config["o_bias"] is False
    assert spec.nodes["attn_0"].config["rope_theta"] == pytest.approx(5e5)
    assert "tied_from" not in spec.readouts["lm_head"].config

    mapped = map_llama_like_state_dict(hf_model.state_dict(), spec)
    assert "readouts.lm_head.weight" in mapped

    pkg_dir = _write_package(tmp_path, spec, mapped)
    loaded = load_graph_package(pkg_dir, profile=_TINY_PROFILE, mode="eval")
    assert loaded.readouts["lm_head"].weight is not loaded.encoder.embed.weight
    assert torch.equal(loaded.readouts["lm_head"].weight, hf_model.lm_head.weight)

    tokens = torch.randint(0, 128, (2, 11))
    with torch.no_grad():
        hf_logits = hf_model(input_ids=tokens).logits
        mod_out, _ = loaded(tokens, None, ExecContext(mode="eval", seq_len=tokens.size(1)))
    assert torch.allclose(mod_out["logits"], hf_logits, atol=1e-5, rtol=1e-5)

    # Explicit attention_bias=True on Llama maps both qkv_bias and o_bias.
    biased = _make_tiny_llama(tie_word_embeddings=False, attention_bias=True)
    biased_spec = build_llama_like_spec(
        biased.config.to_dict(),
        graph_id="tiny-llama-biased",
        target_profile=_TINY_PROFILE.id,
        precision="fp32",
        placement="cpu",
    )
    assert biased_spec.nodes["attn_0"].config["qkv_bias"] is True
    assert biased_spec.nodes["attn_0"].config["o_bias"] is True
    biased_mapped = map_llama_like_state_dict(biased.state_dict(), biased_spec)
    biased_pkg = _write_package(tmp_path, biased_spec, biased_mapped)
    biased_loaded = load_graph_package(biased_pkg, profile=_TINY_PROFILE, mode="eval")
    with torch.no_grad():
        hf_b = biased(input_ids=tokens).logits
        mod_b, _ = biased_loaded(tokens, None, ExecContext(mode="eval", seq_len=tokens.size(1)))
    assert torch.allclose(mod_b["logits"], hf_b, atol=1e-5, rtol=1e-5)


def test_map_state_dict_rejects_missing_and_mismatched_keys(tmp_path: Path) -> None:
    hf_model = _make_tiny_llama(tie_word_embeddings=False)
    spec = build_llama_like_spec(
        hf_model.config.to_dict(),
        graph_id="tiny-llama-err",
        target_profile=_TINY_PROFILE.id,
        precision="fp32",
        placement="cpu",
    )
    hf_sd = dict(hf_model.state_dict())

    # Dropped required weight.
    missing_q = dict(hf_sd)
    missing_q.pop("model.layers.0.self_attn.q_proj.weight")
    with pytest.raises(ValueError, match="q_proj.weight"):
        map_llama_like_state_dict(missing_q, spec)

    # Dropped lm_head.weight when untied.
    missing_head = dict(hf_sd)
    missing_head.pop("lm_head.weight")
    with pytest.raises(ValueError, match="lm_head.weight"):
        map_llama_like_state_dict(missing_head, spec)

    # Wrong shape.
    bad_shape = dict(hf_sd)
    bad_shape["model.layers.0.self_attn.q_proj.weight"] = torch.zeros(16, 64)
    with pytest.raises(ValueError, match="shape"):
        map_llama_like_state_dict(bad_shape, spec)

    # Package loader: missing non-tied key.
    mapped = map_llama_like_state_dict(hf_sd, spec)
    pkg_missing = dict(mapped)
    pkg_missing.pop("nodes.attn_0.q_proj.weight")
    with pytest.raises(ValueError, match="missing"):
        load_graph_package(_write_package(tmp_path / "m1", spec, pkg_missing), profile=_TINY_PROFILE)

    # Package loader: missing lm_head.weight on untied spec.
    pkg_missing_head = dict(mapped)
    pkg_missing_head.pop("readouts.lm_head.weight")
    with pytest.raises(ValueError, match="missing"):
        load_graph_package(
            _write_package(tmp_path / "m2", spec, pkg_missing_head), profile=_TINY_PROFILE
        )

    # Package loader: unexpected extra key.
    pkg_extra = dict(mapped)
    pkg_extra["nodes.attn_0.unexpected_extra"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unexpected"):
        load_graph_package(_write_package(tmp_path / "m3", spec, pkg_extra), profile=_TINY_PROFILE)

    # Package loader: wrong shape.
    pkg_bad_shape = dict(mapped)
    pkg_bad_shape["nodes.attn_0.q_proj.weight"] = torch.zeros(8, 64)
    with pytest.raises(ValueError, match="shape"):
        load_graph_package(
            _write_package(tmp_path / "m4", spec, pkg_bad_shape), profile=_TINY_PROFILE
        )


def test_build_spec_rejects_unsupported_model_type() -> None:
    with pytest.raises(ValueError, match="gpt2"):
        build_llama_like_spec(
            {
                "model_type": "gpt2",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "intermediate_size": 172,
                "vocab_size": 128,
            },
            graph_id="bad",
            target_profile=_TINY_PROFILE.id,
            precision="fp32",
            placement="cpu",
        )

    with pytest.raises(ValueError, match="mlp_bias"):
        build_llama_like_spec(
            {
                "model_type": "llama",
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "intermediate_size": 172,
                "vocab_size": 128,
                "mlp_bias": True,
            },
            graph_id="bad-mlp-bias",
            target_profile=_TINY_PROFILE.id,
            precision="fp32",
            placement="cpu",
        )

    for extra, match in (
        ({"rope_parameters": {"rope_type": "llama3", "rope_theta": 10000.0}}, "llama3"),
        ({"rope_scaling": {"type": "yarn", "factor": 2.0}}, "rope_scaling"),
        ({"rope_theta": -1.0}, "rope_theta"),
        ({"rms_norm_eps": 0.0}, "rms_norm_eps"),
        ({"hidden_act": "gelu"}, "hidden_act"),
        ({"use_sliding_window": True, "sliding_window": 128}, "sliding_window"),
        ({"layer_types": ["full_attention", "sliding_attention"]}, "sliding_attention"),
        ({"layer_types": ["full_attention", "linear_attention"]}, "linear_attention"),
        ({"rope_parameters": {"rope_type": "default", "factor": 2.0, "rope_theta": 10000.0}}, "factor"),
        ({"partial_rotary_factor": 0.5}, "partial_rotary_factor"),
    ):
        cfg = {
            "model_type": "qwen2",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 172,
            "vocab_size": 128,
            **extra,
        }
        with pytest.raises(ValueError, match=match):
            build_llama_like_spec(
                cfg,
                graph_id="bad-extra",
                target_profile=_TINY_PROFILE.id,
                precision="fp32",
                placement="cpu",
            )


def test_transplant_hf_model_writes_package_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import transformers

    tiny = _make_tiny_qwen2(tie_word_embeddings=True)
    captured_kwargs: dict[str, object] = {}

    def _fake_config(model_id: str, **kwargs):
        assert model_id == "in-memory/tiny-qwen2"
        assert kwargs.get("local_files_only") is True
        return tiny.config

    def _fake_model(model_id: str, **kwargs):
        captured_kwargs.update(kwargs)
        assert model_id == "in-memory/tiny-qwen2"
        return tiny

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", _fake_config)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", _fake_model)

    out_dir = tmp_path / "pkg"
    returned = transplant_hf_model(
        "in-memory/tiny-qwen2",
        out_dir=out_dir,
        profile=_TINY_PROFILE,
        precision="fp32",
        placement="cpu",
        license="apache-2.0",
        local_files_only=True,
    )
    assert returned == out_dir
    assert captured_kwargs["dtype"] == torch.float32
    assert captured_kwargs["local_files_only"] is True
    assert captured_kwargs["use_kernels"] is False
    assert (out_dir / "graph.yaml").exists()
    assert (out_dir / "model.safetensors").exists()
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert prov["donor_id"] == "in-memory/tiny-qwen2"
    assert prov["model_type"] == "qwen2"
    assert prov["precision"] == "fp32"
    assert prov["placement"] == "cpu"
    assert prov["tie_word_embeddings"] is True
    assert isinstance(prov["param_count"], int) and prov["param_count"] > 0
    assert "git_sha" in prov and "git_dirty" in prov

    loaded = load_graph_package(out_dir, profile=_TINY_PROFILE, mode="eval")
    assert loaded.count_params()["distinct"] == prov["param_count"]


def test_package_loader_has_no_transformers_import() -> None:
    package_py = Path(__file__).resolve().parents[2] / "src" / "farabi" / "adapters" / "package.py"
    tree = ast.parse(package_py.read_text(encoding="utf-8"), filename=str(package_py))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & {"transformers", "bitsandbytes"}), imported
