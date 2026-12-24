"""Equal-budget trainer for micro models: stops at max_steps or max_minutes, whichever is first.

The corpus is read as raw bytes (vocabulary 256), so no tokenizer is needed and every
block sees exactly the same data. The last 10% of the file is the validation split.
"""

import argparse
from importlib.resources import as_file, files
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from farabi.gpu.profile import hardware_profile
from farabi.cards.schema import CardNotPreRegistered, Result, load_card, record_result
from farabi.gpu.meter import VramMeter, tokens_per_second
from farabi.gpu.queue import gpu_slot
from farabi.micro.blocks import MicroLM, build_baseline_graph_spec, count_params
from farabi.profiles import load_profile
from farabi.train.scratch import ScratchConfig, train_graph_scratch

VOCAB = 256  # byte-level
VAL_FRACTION = 0.1
VAL_WINDOWS = 64  # fixed validation windows, so val_loss is comparable across runs
LR = 1e-3
MAX_GPU_MINUTES = 6 * 60  # no single GPU job over 6 hours without the owner's approval
DEFAULT_PROFILE_RESOURCE = files("farabi.profiles").joinpath("builtins", "8gb-laptop.yaml")


@dataclass
class MicroConfig:
    block: str
    d_model: int
    n_layers: int
    n_heads: int
    loops: int
    seq_len: int
    batch_size: int
    max_steps: int
    max_minutes: float
    seed: int
    data_path: Path
    device: str = "cuda"


@dataclass
class MicroResult:
    val_loss: float
    params: int
    steps: int
    minutes: float
    peak_vram_mib: float


def train_micro(cfg: MicroConfig, card_path: Path | None) -> MicroResult:
    """Train one micro model; when card_path is given, record the result (or the failure) on it."""
    if cfg.device not in ("cuda", "cpu"):
        raise ValueError("device must be cuda or cpu")
    if not math.isfinite(cfg.max_minutes) or cfg.max_minutes <= 0:
        raise ValueError("max_minutes must be positive and finite")
    if cfg.device == "cuda" and cfg.max_minutes > MAX_GPU_MINUTES:
        raise ValueError(f"max_minutes {cfg.max_minutes} exceeds 6 h; needs owner approval")
    if card_path is not None:
        card = load_card(card_path)
        empty = [n for n in ("hypothesis", "metric", "win_margin") if not (getattr(card, n) or "").strip()]
        if empty:  # refuse before spending GPU time, not after
            raise CardNotPreRegistered(f"{card.id}: empty {', '.join(empty)}; fill them before running")
    if cfg.block == "baseline" and cfg.loops == 1:
        # Match MicroLM's fp32 training contract on both CPU and CUDA to avoid pure-bf16
        # AdamW weight-update underflow without fp32 master weights.
        precision = "fp32"
        placement = "cuda:0" if cfg.device == "cuda" else "cpu"
        spec = build_baseline_graph_spec(
            vocab=VOCAB,
            d_model=cfg.d_model,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            max_seq_len=max(cfg.seq_len, 8192),
            precision=precision,
            placement=placement,
        )
        with as_file(DEFAULT_PROFILE_RESOURCE) as profile_path:
            profile = load_profile(profile_path)
        scratch_cfg = ScratchConfig(
            seq_len=cfg.seq_len,
            batch_size=cfg.batch_size,
            max_steps=cfg.max_steps,
            max_minutes=cfg.max_minutes,
            seed=cfg.seed,
            data_path=cfg.data_path,
            device=cfg.device,
            lr=LR,
            val_fraction=VAL_FRACTION,
            val_windows=VAL_WINDOWS,
        )
        if cfg.device == "cuda":
            with gpu_slot(f"micro:{cfg.block}"):
                sr = train_graph_scratch(spec, scratch_cfg, profile=profile, card_path=card_path)
        else:
            sr = train_graph_scratch(spec, scratch_cfg, profile=profile, card_path=card_path)
        return MicroResult(
            val_loss=sr.val_loss,
            params=sr.distinct_params,
            steps=sr.steps,
            minutes=sr.monotonic_seconds / 60.0,
            peak_vram_mib=sr.peak_vram_mib,
        )

    try:
        if cfg.device == "cuda":
            with gpu_slot(f"micro:{cfg.block}"):
                result = _train(cfg)
        else:
            result = _train(cfg)
    except Exception as e:
        if card_path is not None:
            record_result(card_path, Result(
                status="failed", scores={}, peak_vram_mib=None, tokens_per_s=None,
                gpu_hours=0.0, notes=f"{type(e).__name__}: {e}", verified_by=None,
            ))
        raise
    if card_path is not None:
        on_gpu = cfg.device == "cuda"
        record_result(card_path, Result(
            # A single run has no verdict; win/loss needs a comparison against baseline_id.
            status="measured",
            scores={"val_loss": result.val_loss, "params": float(result.params), "steps": float(result.steps)},
            peak_vram_mib=result.peak_vram_mib if on_gpu else None,
            tokens_per_s=tokens_per_second(result.steps * cfg.batch_size * cfg.seq_len, result.minutes * 60),
            gpu_hours=result.minutes / 60 if on_gpu else 0.0,
            notes="verdict not judged by train_micro; compare val_loss with the baseline card at equal budget",
            verified_by=None,
            hardware=hardware_profile(),
        ))
    return result


def _train(cfg: MicroConfig) -> MicroResult:
    train, val = _load_bytes(Path(cfg.data_path), cfg.seq_len)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    meter = VramMeter()
    with meter:
        model = MicroLM(VOCAB, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.block, cfg.loops).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        budget_s = cfg.max_minutes * 60
        start = time.monotonic()
        steps = 0
        while steps < cfg.max_steps and time.monotonic() - start < budget_s:
            starts = torch.randint(0, len(train) - cfg.seq_len, (cfg.batch_size,), generator=gen)
            x, y = _windows(train, starts, cfg.seq_len, device)
            loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        minutes = (time.monotonic() - start) / 60
        val_loss = _val_loss(model, val, cfg.seq_len, cfg.batch_size, device)
    if not math.isfinite(val_loss):
        raise FloatingPointError(f"val_loss is {val_loss} after {steps} steps")
    return MicroResult(
        val_loss=val_loss, params=count_params(model), steps=steps, minutes=minutes,
        peak_vram_mib=meter.peak_mib if device.type == "cuda" else 0.0,
    )


def _load_bytes(path: Path, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.from_numpy(np.fromfile(path, dtype=np.uint8))
    split = len(data) - max(int(len(data) * VAL_FRACTION), seq_len + 1)
    if split < seq_len + 1:
        raise ValueError(f"{path}: {len(data)} bytes is too small for seq_len {seq_len}")
    return data[:split], data[split:]


def _windows(data: torch.Tensor, starts: torch.Tensor, seq_len: int, device: torch.device):
    idx = starts[:, None] + torch.arange(seq_len + 1)
    chunk = data[idx].long().to(device)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def _val_loss(model: MicroLM, val: torch.Tensor, seq_len: int, batch_size: int, device: torch.device) -> float:
    model.eval()
    starts = torch.arange(0, len(val) - seq_len, seq_len)[:VAL_WINDOWS]
    total, count = 0.0, 0
    for i in range(0, len(starts), batch_size):
        x, y = _windows(val, starts[i:i + batch_size], seq_len, device)
        total += F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count


def register_cli(subparsers) -> None:
    """Add `farabi micro` to the CLI's subparsers."""
    p = subparsers.add_parser("micro", help="train a micro model from scratch on a byte-level corpus")
    p.add_argument("--block", default="baseline")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--loops", type=int, default=1, help="apply the layer stack this many times, shared weights")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=10**9, help="step budget (default: effectively none)")
    p.add_argument("--minutes", type=float, default=20.0, help="wall-clock budget for training")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", type=Path, required=True, help="text file, read as raw bytes")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--card", type=Path, default=None, help="experiments/<id>/card.yaml to record the result on")
    p.set_defaults(func=_run)


def _run(args: argparse.Namespace) -> int:
    cfg = MicroConfig(
        block=args.block, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
        loops=args.loops, seq_len=args.seq_len, batch_size=args.batch_size, max_steps=args.steps,
        max_minutes=args.minutes, seed=args.seed, data_path=args.data, device=args.device,
    )
    r = train_micro(cfg, args.card)
    print(
        f"val_loss={r.val_loss:.4f} params={r.params} steps={r.steps} "
        f"minutes={r.minutes:.2f} peak_vram_mib={r.peak_vram_mib:.0f}"
    )
    return 0
