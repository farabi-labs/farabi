"""Config and weight transplant adapter for LlamaForCausalLM / Qwen2ForCausalLM."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import gc
import json
from pathlib import Path
from typing import Any

from safetensors.torch import save_file
import torch
from torch import Tensor

from farabi.core.graph import GraphSpec, NodeSpec, save_graph_spec, validate_graph
from farabi.eval.provenance import collect_git_state
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile

_SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset({"llama", "qwen2"})
_PRECISION_TO_DTYPE: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
}


def _require_positive_int(cfg: Mapping[str, Any], key: str) -> int:
    value = cfg.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"HF config field {key!r} must be a positive int, got {value!r}")
    return value


def _extract_rope_theta(hf_config: Mapping[str, Any]) -> float:
    rope_params = hf_config.get("rope_parameters")
    if isinstance(rope_params, Mapping):
        rope_type = rope_params.get("rope_type")
        if rope_type is not None and rope_type != "default":
            raise ValueError(
                f"Unsupported HF RoPE type {rope_type!r}; only 'default' (unscaled) RoPE is supported"
            )
        rope_factor = rope_params.get("factor")
        if rope_factor is not None and (
            isinstance(rope_factor, bool)
            or not isinstance(rope_factor, (int, float))
            or float(rope_factor) != 1.0
        ):
            raise ValueError(
                f"Unsupported HF RoPE factor {rope_factor!r}; only unscaled RoPE (factor=1.0) is supported"
            )
    rope_scaling = hf_config.get("rope_scaling")
    if rope_scaling is not None:
        if isinstance(rope_scaling, Mapping):
            scaling_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
            if scaling_type not in (None, "default"):
                raise ValueError(
                    f"Unsupported HF rope_scaling {scaling_type!r}; only unscaled RoPE is supported"
                )
        else:
            raise ValueError(
                f"Unsupported HF rope_scaling {rope_scaling!r}; only unscaled RoPE is supported"
            )

    raw = hf_config.get("rope_theta")
    if raw is None and isinstance(rope_params, Mapping):
        raw = rope_params.get("rope_theta")
    if raw is None:
        return 10000.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"HF config field 'rope_theta' must be a number, got {raw!r}")
    theta = float(raw)
    if not (theta > 0.0) or not (theta < float("inf")):
        raise ValueError(f"HF config field 'rope_theta' must be finite and positive, got {raw!r}")
    return theta


def _resolve_attention_biases(model_type: str, hf_config: Mapping[str, Any]) -> tuple[bool, bool]:
    if model_type == "qwen2":
        return True, False
    # Llama: explicit attention_bias controls q/k/v/o biases together.
    attn_bias = bool(hf_config.get("attention_bias", False))
    return attn_bias, attn_bias


def build_llama_like_spec(
    hf_config: Mapping[str, Any],
    *,
    graph_id: str,
    target_profile: str,
    precision: str,
    placement: str,
    license: str = "unknown",
    source_weights: dict[str, Any] | None = None,
) -> GraphSpec:
    """Build a declarative ``GraphSpec`` matching a Llama or Qwen2 HF config dict."""
    model_type = hf_config.get("model_type")
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}; "
            f"expected one of {sorted(_SUPPORTED_MODEL_TYPES)}"
        )

    if hf_config.get("mlp_bias", False):
        raise ValueError("Unsupported HF config: mlp_bias=True is not supported by rms_swiglu")
    hidden_act = hf_config.get("hidden_act")
    if hidden_act is not None and hidden_act != "silu":
        raise ValueError(
            f"Unsupported HF config: hidden_act={hidden_act!r}; only 'silu' is supported"
        )
    if hf_config.get("use_sliding_window") and hf_config.get("sliding_window") is not None:
        raise ValueError(
            "Unsupported HF config: use_sliding_window=True is not supported by rope_attn"
        )
    partial_rotary = hf_config.get("partial_rotary_factor")
    if partial_rotary is not None and (
        isinstance(partial_rotary, bool)
        or not isinstance(partial_rotary, (int, float))
        or float(partial_rotary) != 1.0
    ):
        raise ValueError(
            f"Unsupported HF config: partial_rotary_factor={partial_rotary!r}; only 1.0 is supported"
        )
    layer_types = hf_config.get("layer_types")
    if isinstance(layer_types, (list, tuple)) and any(t != "full_attention" for t in layer_types):
        bad_types = sorted({str(t) for t in layer_types if t != "full_attention"})
        raise ValueError(
            f"Unsupported HF config: non-full_attention layer_types {bad_types} are not supported by rope_attn"
        )

    hidden_size = _require_positive_int(hf_config, "hidden_size")
    num_layers = _require_positive_int(hf_config, "num_hidden_layers")
    num_heads = _require_positive_int(hf_config, "num_attention_heads")
    raw_kv_heads = hf_config.get("num_key_value_heads")
    num_kv_heads = num_heads if raw_kv_heads is None else _require_positive_int(
        hf_config, "num_key_value_heads"
    )
    intermediate_size = _require_positive_int(hf_config, "intermediate_size")
    vocab_size = _require_positive_int(hf_config, "vocab_size")

    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_attention_heads={num_heads} must be divisible by "
            f"num_key_value_heads={num_kv_heads}"
        )

    raw_head_dim = hf_config.get("head_dim")
    if raw_head_dim is None:
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by num_attention_heads={num_heads}"
            )
        head_dim = hidden_size // num_heads
    else:
        head_dim = _require_positive_int(hf_config, "head_dim")

    raw_eps = hf_config.get("rms_norm_eps", 1e-6)
    if isinstance(raw_eps, bool) or not isinstance(raw_eps, (int, float)):
        raise ValueError(f"HF config field 'rms_norm_eps' must be a number, got {raw_eps!r}")
    rms_norm_eps = float(raw_eps)
    if not (rms_norm_eps > 0.0) or not (rms_norm_eps < float("inf")):
        raise ValueError(
            f"HF config field 'rms_norm_eps' must be finite and positive, got {raw_eps!r}"
        )
    rope_theta = _extract_rope_theta(hf_config)
    tie_word_embeddings = bool(hf_config.get("tie_word_embeddings", False))
    qkv_bias, o_bias = _resolve_attention_biases(model_type, hf_config)

    encoder = NodeSpec(
        plugin="token_embed",
        kind="encoder",
        config={"vocab_size": vocab_size, "d_model": hidden_size},
        precision=precision,  # type: ignore[arg-type]
        placement=placement,  # type: ignore[arg-type]
    )

    nodes: dict[str, NodeSpec] = {}
    steps: list[str] = []
    for layer_idx in range(num_layers):
        attn_id = f"attn_{layer_idx}"
        mlp_id = f"mlp_{layer_idx}"
        nodes[attn_id] = NodeSpec(
            plugin="rope_attn",
            kind="mixer",
            config={
                "d_model": hidden_size,
                "n_heads": num_heads,
                "n_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "qkv_bias": qkv_bias,
                "o_bias": o_bias,
                "rope_theta": rope_theta,
                "rms_norm_eps": rms_norm_eps,
            },
            precision=precision,  # type: ignore[arg-type]
            placement=placement,  # type: ignore[arg-type]
        )
        nodes[mlp_id] = NodeSpec(
            plugin="rms_swiglu",
            kind="channel",
            config={
                "d_model": hidden_size,
                "intermediate_size": intermediate_size,
                "rms_norm_eps": rms_norm_eps,
            },
            precision=precision,  # type: ignore[arg-type]
            placement=placement,  # type: ignore[arg-type]
        )
        steps.extend((attn_id, mlp_id))

    readout_cfg: dict[str, Any] = {
        "d_model": hidden_size,
        "vocab_size": vocab_size,
        "rms_norm_eps": rms_norm_eps,
    }
    if tie_word_embeddings:
        readout_cfg["tied_from"] = "encoder.embed.weight"

    readouts = {
        "lm_head": NodeSpec(
            plugin="rms_lm_head",
            kind="readout",
            config=readout_cfg,
            precision=precision,  # type: ignore[arg-type]
            placement=placement,  # type: ignore[arg-type]
        )
    }

    return GraphSpec(
        schema_version=1,
        id=graph_id,
        description=f"Transplanted {model_type} graph ({num_layers} layers, d_model={hidden_size})",
        license=license,
        origin="transplant",
        target_profile=target_profile,
        encoder=encoder,
        nodes=nodes,
        depth_schedule={"plugin": "sequential", "kind": "depth", "config": {}, "steps": steps},
        memory=None,
        readouts=readouts,
        source_weights=None if source_weights is None else copy.deepcopy(source_weights),
    )


def _expected_key_map(spec: GraphSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Return ``{modular_key: (hf_key, expected_shape)}`` derived from ``spec``."""
    if spec.encoder.plugin != "token_embed":
        raise ValueError(
            f"Expected encoder plugin 'token_embed', got {spec.encoder.plugin!r}"
        )
    if "lm_head" not in spec.readouts or spec.readouts["lm_head"].plugin != "rms_lm_head":
        raise ValueError("Expected readouts['lm_head'] with plugin 'rms_lm_head'")

    vocab_size = int(spec.encoder.config["vocab_size"])
    d_model = int(spec.encoder.config["d_model"])

    mapping: dict[str, tuple[str, tuple[int, ...]]] = {
        "encoder.embed.weight": ("model.embed_tokens.weight", (vocab_size, d_model))
    }

    layer_idx = 0
    matched_nodes: set[str] = set()
    while f"attn_{layer_idx}" in spec.nodes or f"mlp_{layer_idx}" in spec.nodes:
        attn_id = f"attn_{layer_idx}"
        mlp_id = f"mlp_{layer_idx}"
        if attn_id not in spec.nodes or mlp_id not in spec.nodes:
            raise ValueError(
                f"Layer {layer_idx} incomplete: expected both {attn_id!r} and {mlp_id!r}"
            )
        attn_node = spec.nodes[attn_id]
        mlp_node = spec.nodes[mlp_id]
        if attn_node.plugin != "rope_attn":
            raise ValueError(f"Expected {attn_id} plugin 'rope_attn', got {attn_node.plugin!r}")
        if mlp_node.plugin != "rms_swiglu":
            raise ValueError(f"Expected {mlp_id} plugin 'rms_swiglu', got {mlp_node.plugin!r}")

        matched_nodes.update((attn_id, mlp_id))
        n_heads = int(attn_node.config["n_heads"])
        n_kv_heads = int(attn_node.config.get("n_kv_heads") or n_heads)
        head_dim = int(attn_node.config.get("head_dim") or (d_model // n_heads))
        q_out = n_heads * head_dim
        kv_out = n_kv_heads * head_dim
        qkv_bias = bool(attn_node.config.get("qkv_bias", False))
        o_bias = bool(attn_node.config.get("o_bias", False))
        intermediate = int(mlp_node.config["intermediate_size"])

        prefix_mod_a = f"nodes.{attn_id}"
        prefix_hf_a = f"model.layers.{layer_idx}.self_attn"
        mapping[f"{prefix_mod_a}.norm.weight"] = (
            f"model.layers.{layer_idx}.input_layernorm.weight",
            (d_model,),
        )
        mapping[f"{prefix_mod_a}.q_proj.weight"] = (f"{prefix_hf_a}.q_proj.weight", (q_out, d_model))
        mapping[f"{prefix_mod_a}.k_proj.weight"] = (f"{prefix_hf_a}.k_proj.weight", (kv_out, d_model))
        mapping[f"{prefix_mod_a}.v_proj.weight"] = (f"{prefix_hf_a}.v_proj.weight", (kv_out, d_model))
        mapping[f"{prefix_mod_a}.o_proj.weight"] = (f"{prefix_hf_a}.o_proj.weight", (d_model, q_out))
        if qkv_bias:
            mapping[f"{prefix_mod_a}.q_proj.bias"] = (f"{prefix_hf_a}.q_proj.bias", (q_out,))
            mapping[f"{prefix_mod_a}.k_proj.bias"] = (f"{prefix_hf_a}.k_proj.bias", (kv_out,))
            mapping[f"{prefix_mod_a}.v_proj.bias"] = (f"{prefix_hf_a}.v_proj.bias", (kv_out,))
        if o_bias:
            mapping[f"{prefix_mod_a}.o_proj.bias"] = (f"{prefix_hf_a}.o_proj.bias", (d_model,))

        prefix_mod_m = f"nodes.{mlp_id}"
        prefix_hf_m = f"model.layers.{layer_idx}.mlp"
        mapping[f"{prefix_mod_m}.norm.weight"] = (
            f"model.layers.{layer_idx}.post_attention_layernorm.weight",
            (d_model,),
        )
        mapping[f"{prefix_mod_m}.gate_proj.weight"] = (
            f"{prefix_hf_m}.gate_proj.weight",
            (intermediate, d_model),
        )
        mapping[f"{prefix_mod_m}.up_proj.weight"] = (
            f"{prefix_hf_m}.up_proj.weight",
            (intermediate, d_model),
        )
        mapping[f"{prefix_mod_m}.down_proj.weight"] = (
            f"{prefix_hf_m}.down_proj.weight",
            (d_model, intermediate),
        )
        layer_idx += 1

    extra_nodes = sorted(set(spec.nodes.keys()) - matched_nodes)
    if extra_nodes:
        raise ValueError(f"Unexpected non-layer nodes in llama_like spec: {extra_nodes}")

    lm_head_spec = spec.readouts["lm_head"]
    mapping["readouts.lm_head.norm.weight"] = ("model.norm.weight", (d_model,))
    tied_from = lm_head_spec.config.get("tied_from")
    if not (isinstance(tied_from, str) and tied_from.strip()):
        mapping["readouts.lm_head.weight"] = ("lm_head.weight", (vocab_size, d_model))

    return mapping


def map_llama_like_state_dict(
    hf_state_dict: Mapping[str, Tensor],
    spec: GraphSpec,
) -> dict[str, Tensor]:
    """Map HF Llama/Qwen2 ``state_dict`` keys to exact ``ModularModel`` keys.

    Omits ``readouts.lm_head.weight`` when ``tied_from`` is set on
    ``readouts.lm_head`` so ``safetensors`` never rejects shared storage.
    """
    key_map = _expected_key_map(spec)
    missing: list[str] = []
    shape_errors: list[str] = []
    mapped: dict[str, Tensor] = {}

    for mod_key, (hf_key, expected_shape) in key_map.items():
        if hf_key not in hf_state_dict:
            missing.append(hf_key)
            continue
        tensor = hf_state_dict[hf_key]
        if tuple(tensor.shape) != expected_shape:
            shape_errors.append(
                f"{hf_key} (-> {mod_key}): got shape {tuple(tensor.shape)}, "
                f"expected {expected_shape}"
            )
            continue
        mapped[mod_key] = tensor

    errors: list[str] = []
    if missing:
        errors.append(f"missing required HF keys: {missing}")
    if shape_errors:
        errors.append(f"shape mismatches: {shape_errors}")
    if errors:
        raise ValueError("Failed to map HF state_dict: " + "; ".join(errors))

    return mapped


def transplant_hf_model(
    model_id: str,
    *,
    out_dir: Path,
    profile: HardwareProfile,
    precision: str = "bf16",
    placement: str = "cuda:0",
    license: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Export a Llama/Qwen2 HF checkpoint to a standalone Farabi graph package."""
    if precision not in _PRECISION_TO_DTYPE:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {sorted(_PRECISION_TO_DTYPE)}"
        )
    torch_dtype = _PRECISION_TO_DTYPE[precision]

    from transformers import AutoConfig, AutoModelForCausalLM

    register_builtin_plugins()
    hf_config = AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
    cfg_dict = hf_config.to_dict()
    model_type = cfg_dict.get("model_type")
    graph_id = model_id.replace("/", "--")

    spec = build_llama_like_spec(
        cfg_dict,
        graph_id=graph_id,
        target_profile=profile.id,
        precision=precision,
        placement=placement,
        license="unknown" if license is None else license,
        source_weights={
            "format": "safetensors",
            "path": "model.safetensors",
            "adapter": "llama_like",
            "donor_id": model_id,
        },
    )
    errors = validate_graph(spec, profile, mode="eval")
    if errors:
        raise ValueError(f"Transplanted GraphSpec failed validation:\n- " + "\n- ".join(errors))

    # Disable Hub kernels so transformers>=5.25 cannot download remote kernels or fail offline if moved to CUDA.
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        local_files_only=local_files_only,
        use_kernels=False,
    )
    try:
        mapped = map_llama_like_state_dict(hf_model.state_dict(), spec)
        cpu_tensors = {
            k: v.detach().to(device="cpu", dtype=torch_dtype).contiguous()
            for k, v in mapped.items()
        }
    finally:
        del hf_model
        gc.collect()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_graph_spec(spec, out_path / "graph.yaml")
    save_file(cpu_tensors, str(out_path / "model.safetensors"))

    git_state = collect_git_state()
    tie_word_embeddings = "tied_from" in spec.readouts["lm_head"].config
    provenance = {
        "donor_id": model_id,
        "model_type": model_type,
        "git_sha": git_state["git_sha"],
        "git_dirty": git_state["git_dirty"],
        "precision": precision,
        "placement": placement,
        "tie_word_embeddings": tie_word_embeddings,
        "param_count": sum(t.numel() for t in cpu_tensors.values()),
        "parity_passed": False,
    }
    (out_path / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path
