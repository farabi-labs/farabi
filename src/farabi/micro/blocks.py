"""Block registry and the micro language model that stacks registered blocks.

A block is an nn.Module built as Block(d_model, n_heads) whose forward(x, mask)
maps (batch, seq, d_model) to the same shape. mask is a (seq, seq) bool tensor,
True where a query position may attend to a key position.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BLOCKS: dict[str, type[nn.Module]] = {}


def register_block(name: str):
    def decorator(cls: type[nn.Module]) -> type[nn.Module]:
        BLOCKS[name] = cls
        return cls

    return decorator


@register_block("baseline")
class BaselineBlock(nn.Module):
    """Pre-norm transformer block: causal self-attention, then a 4x GELU MLP."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.n_heads, d // self.n_heads).unbind(2)
        att = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
        )
        x = x + self.proj(att.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.norm2(x))


def _sinusoidal(t: int, d: int, device: torch.device) -> Tensor:
    pos = torch.arange(t, device=device, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(t, d, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq[: d // 2])
    return pe


class MicroLM(nn.Module):
    """Token embedding, sinusoidal positions, n_layers blocks applied `loops` times, tied readout.

    loops > 1 reuses the same layer stack, so it adds compute but no parameters.
    """

    def __init__(self, vocab: int, d_model: int, n_layers: int, n_heads: int, block: str, loops: int = 1) -> None:
        super().__init__()
        if block not in BLOCKS:
            raise KeyError(f"unknown block {block!r}; available blocks: {sorted(BLOCKS)}")
        if loops < 1:
            raise ValueError(f"loops must be at least 1, got {loops}")
        self.loops = loops
        self.embed = nn.Embedding(vocab, d_model)
        # Tied readout: std d^-0.5 keeps initial logits near unit scale (loss near ln(vocab));
        # forward multiplies by sqrt(d) so tokens are on the same scale as the positions.
        nn.init.normal_(self.embed.weight, std=d_model**-0.5)
        self.layers = nn.ModuleList(BLOCKS[block](d_model, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: Tensor) -> Tensor:
        t = tokens.shape[1]
        d = self.embed.embedding_dim
        x = self.embed(tokens) * math.sqrt(d) + _sinusoidal(t, d, tokens.device)
        mask = torch.ones(t, t, dtype=torch.bool, device=tokens.device).tril()
        for _ in range(self.loops):
            for layer in self.layers:
                x = layer(x, mask)
        return self.norm(x) @ self.embed.weight.T


def count_params(model: nn.Module) -> int:
    """Distinct parameters; a weight shared across loops or tied to the readout counts once."""
    return sum(p.numel() for p in model.parameters())


def build_baseline_graph_spec(
    *,
    vocab: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    max_seq_len: int = 8192,
    precision: str = "fp32",
    placement: str = "cpu",
    target_profile: str = "8gb-laptop",
):
    """Build a uniform-precision/placement GraphSpec equivalent to the baseline stack."""
    from farabi.core.graph import GraphSpec, NodeSpec

    if n_layers < 0:
        raise ValueError(f"n_layers must be non-negative, got {n_layers}")

    nodes: dict[str, NodeSpec] = {}
    steps: list[str] = []
    for i in range(n_layers):
        attn_id = f"attn_{i}"
        mlp_id = f"mlp_{i}"
        nodes[attn_id] = NodeSpec(
            plugin="softmax_attn",
            kind="mixer",
            config={
                "d_model": d_model,
                "n_heads": n_heads,
                "n_kv_heads": n_heads,
                "bias": False,
            },
            precision=precision,  # type: ignore[arg-type]
            placement=placement,  # type: ignore[arg-type]
        )
        nodes[mlp_id] = NodeSpec(
            plugin="mlp",
            kind="channel",
            config={
                "d_model": d_model,
                "expansion": 4,
                "activation": "gelu",
            },
            precision=precision,  # type: ignore[arg-type]
            placement=placement,  # type: ignore[arg-type]
        )
        steps.extend([attn_id, mlp_id])

    return GraphSpec(
        schema_version=1,
        id="micro-baseline",
        description="Baseline byte-level Transformer micro graph.",
        license="MIT",
        origin="scratch",
        target_profile=target_profile,
        encoder=NodeSpec(
            plugin="byte",
            kind="encoder",
            config={
                "vocab_size": vocab,
                "d_model": d_model,
                "max_seq_len": max_seq_len,
            },
            precision=precision,  # type: ignore[arg-type]
            placement=placement,  # type: ignore[arg-type]
        ),
        nodes=nodes,
        depth_schedule={"plugin": "sequential", "steps": steps},
        memory=None,
        readouts={
            "lm_head": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config={
                    "d_model": d_model,
                    "vocab_size": vocab,
                    "tied_from": "encoder.embed.weight",
                },
                precision=precision,  # type: ignore[arg-type]
                placement=placement,  # type: ignore[arg-type]
            )
        },
    )
