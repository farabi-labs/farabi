"""Equal-budget scratch trainer for validated GraphSpec modular models."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from farabi.cards.schema import CardNotPreRegistered, Result, load_card, record_result
from farabi.core.contracts import ExecContext
from farabi.core.events import EventEmitter
from farabi.core.graph import (
    GraphSpec,
    ModularModel,
    _iter_labeled_nodes,
    build_model,
    validate_graph,
)
from farabi.eval.provenance import detect_kernel_backends
from farabi.gpu.meter import VramMeter, tokens_per_second
from farabi.gpu.profile import hardware_profile
from farabi.gpu.queue import gpu_slot
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile
from farabi.train.smoke import run_preflight_smoke

MAX_GPU_MINUTES = 6 * 60  # no single GPU job over 6 hours without the owner's approval


@dataclass
class ScratchConfig:
    """Configuration for a byte-level GraphSpec scratch training run."""

    seq_len: int
    batch_size: int
    max_steps: int
    max_minutes: float
    seed: int
    data_path: Path
    device: str = "cpu"
    lr: float = 1e-3
    grad_clip: float = 1.0
    val_fraction: float = 0.1
    val_windows: int = 64
    log_every: int = 1
    mode: str = "train"
    aux_loss_weight: float = 0.01


@dataclass
class ScratchResult:
    """Measured outcome of a GraphSpec scratch training run."""

    val_loss: float
    distinct_params: int
    active_params: int
    steps: int
    wall_seconds: float
    monotonic_seconds: float
    peak_vram_mib: float
    idle_context_mib: float
    total_estimated_mib: float
    preflight: dict[str, Any]
    kernel_backends: dict[str, str] = field(default_factory=dict)


def _load_bytes(path: Path, seq_len: int, val_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.from_numpy(np.fromfile(path, dtype=np.uint8))
    val_len = max(int(len(data) * val_fraction), seq_len + 1)
    split = len(data) - val_len
    if split < seq_len + 1:
        raise ValueError(f"{path}: {len(data)} bytes is too small for seq_len {seq_len}")
    # Disjoint slice: train is [0, split), val is [split, len(data)).
    return data[:split], data[split:]


def _windows(
    data: torch.Tensor,
    starts: torch.Tensor,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    idx = starts[:, None] + torch.arange(seq_len + 1)
    chunk = data[idx].long().to(device)
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def _val_loss(
    model: ModularModel,
    val: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    val_windows: int,
) -> float:
    was_training = model.training
    model.eval()
    try:
        starts = torch.arange(0, len(val) - seq_len, seq_len)[:val_windows]
        total, count = 0.0, 0
        for i in range(0, len(starts), batch_size):
            x, y = _windows(val, starts[i : i + batch_size], seq_len, device)
            ctx = ExecContext(mode="eval", seq_len=x.size(1))
            outputs, _ = model(x, state=None, ctx=ctx)
            logits = outputs["logits"]
            total += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                y.reshape(-1),
                reduction="sum",
            ).item()
            count += y.numel()
        return total / count
    finally:
        model.train(was_training)


def _normalize_device_for_compare(device_str: str) -> torch.device:
    device = torch.device(device_str)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", 0)
    if device.type == "cpu" and device.index == 0:
        return torch.device("cpu")
    return device


def _check_device_placement(spec: GraphSpec, device_str: str) -> None:
    target = _normalize_device_for_compare(device_str)
    mismatches: list[str] = []
    for label, node in _iter_labeled_nodes(spec):
        placement = _normalize_device_for_compare(node.placement.strip())
        if placement != target:
            mismatches.append(f"{label}={node.placement!r}")
    if mismatches:
        raise ValueError(
            f"GraphSpec node placement(s) do not match requested device {device_str!r}: "
            + ", ".join(mismatches)
        )


def _check_card_preregistered(card_path: Path) -> None:
    card = load_card(card_path)
    empty = [n for n in ("hypothesis", "metric", "win_margin") if not (getattr(card, n) or "").strip()]
    if empty:  # refuse before spending GPU time, not after
        raise CardNotPreRegistered(f"{card.id}: empty {', '.join(empty)}; fill them before running")


def _train_inner(
    spec: GraphSpec,
    cfg: ScratchConfig,
    *,
    profile: HardwareProfile,
    emitter: EventEmitter | None,
) -> ScratchResult:
    device = _normalize_device_for_compare(cfg.device)
    train_data, val_data = _load_bytes(Path(cfg.data_path), cfg.seq_len, cfg.val_fraction)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    meter = VramMeter()
    with meter:
        model = build_model(spec, mode=cfg.mode, profile=profile)
        param_counts = model.count_params()
        distinct_params = int(param_counts["distinct"])
        active_params = int(param_counts["active_per_token"])

        smoke_starts = torch.zeros((1,), dtype=torch.long)
        smoke_idx = smoke_starts[:, None] + torch.arange(cfg.seq_len + 1)
        sample_tokens = train_data[smoke_idx].long()
        preflight = run_preflight_smoke(
            model,
            sample_tokens,
            device=str(device),
            train_len=len(train_data),
            val_len=len(val_data),
        )
        if emitter is not None:
            emitter.emit("preflight_result", preflight)

        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
        budget_s = cfg.max_minutes * 60.0
        ctx = ExecContext(mode="train", seq_len=cfg.seq_len)
        wall_start = time.time()
        mono_start = time.monotonic()
        steps = 0
        while steps < cfg.max_steps and (time.monotonic() - mono_start) < budget_s:
            starts = torch.randint(0, len(train_data) - cfg.seq_len, (cfg.batch_size,), generator=gen)
            x, y = _windows(train_data, starts, cfg.seq_len, device)
            outputs, _ = model(x, state=None, ctx=ctx)
            logits = outputs["logits"]
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
            aux_losses = getattr(model, "last_aux_losses", {})
            if aux_losses:
                aux_total = sum(
                    (v.float() for v in aux_losses.values()),
                    torch.zeros((), device=ce_loss.device, dtype=torch.float32),
                )
                loss = ce_loss + cfg.aux_loss_weight * aux_total
                aux_loss_value = float(aux_total.item())
            else:
                loss = ce_loss
                aux_loss_value = 0.0
            loss_value = float(loss.item())
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"loss is {loss_value} at step {steps + 1}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            steps += 1
            if emitter is not None and (steps % cfg.log_every == 0 or steps == cfg.max_steps):
                emitter.emit(
                    "step_metrics",
                    {
                        "step": steps,
                        "loss": loss_value,
                        "aux_loss": aux_loss_value,
                        "elapsed_monotonic_s": time.monotonic() - mono_start,
                    },
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        monotonic_seconds = time.monotonic() - mono_start
        wall_seconds = time.time() - wall_start
        val_loss = _val_loss(model, val_data, cfg.seq_len, cfg.batch_size, device, cfg.val_windows)

    if not math.isfinite(val_loss):
        raise FloatingPointError(f"val_loss is {val_loss} after {steps} steps")

    peak_vram_mib = meter.peak_mib if device.type == "cuda" else 0.0
    idle_context_mib = meter.idle_context_mib if device.type == "cuda" else 0.0
    total_estimated_mib = meter.total_estimated_mib if device.type == "cuda" else 0.0

    return ScratchResult(
        val_loss=val_loss,
        distinct_params=distinct_params,
        active_params=active_params,
        steps=steps,
        wall_seconds=wall_seconds,
        monotonic_seconds=monotonic_seconds,
        peak_vram_mib=peak_vram_mib,
        idle_context_mib=idle_context_mib,
        total_estimated_mib=total_estimated_mib,
        preflight=preflight,
        kernel_backends=detect_kernel_backends(),
    )


def train_graph_scratch(
    spec: GraphSpec,
    cfg: ScratchConfig,
    *,
    profile: HardwareProfile,
    card_path: Path | None = None,
    events_path: Path | None = None,
) -> ScratchResult:
    """Validate, smoke-check, and train a GraphSpec model from scratch on raw bytes."""
    register_builtin_plugins()
    if isinstance(cfg.log_every, bool) or not isinstance(cfg.log_every, int) or cfg.log_every <= 0:
        raise ValueError(f"log_every must be a positive int, got {cfg.log_every!r}")
    if cfg.mode != "train":
        raise ValueError(f"train_graph_scratch requires mode='train', got {cfg.mode!r}")
    if (
        isinstance(cfg.aux_loss_weight, bool)
        or not isinstance(cfg.aux_loss_weight, (int, float))
        or not math.isfinite(cfg.aux_loss_weight)
        or cfg.aux_loss_weight < 0
    ):
        raise ValueError(
            f"aux_loss_weight must be a finite non-negative number, got {cfg.aux_loss_weight!r}"
        )
    if card_path is not None:
        _check_card_preregistered(card_path)

    emitter = EventEmitter(events_path) if events_path is not None else None
    if emitter is not None:
        emitter.emit(
            "run_started",
            {
                "graph_id": spec.id,
                "profile_id": profile.id,
                "device": cfg.device,
                "mode": cfg.mode,
                "seq_len": cfg.seq_len,
                "batch_size": cfg.batch_size,
                "max_steps": cfg.max_steps,
                "max_minutes": cfg.max_minutes,
                "seed": cfg.seed,
                "data_path": str(cfg.data_path),
            },
        )

    try:
        device = torch.device(cfg.device)
        if device.type == "cuda" and cfg.max_minutes > MAX_GPU_MINUTES:
            raise ValueError(f"max_minutes {cfg.max_minutes} exceeds 6 h; needs owner approval")
        errors = validate_graph(spec, profile, mode=cfg.mode)
        if errors:
            raise ValueError("Invalid GraphSpec:\n- " + "\n- ".join(errors))
        _check_device_placement(spec, cfg.device)

        if device.type == "cuda":
            with gpu_slot(f"graph:{spec.id}"):
                result = _train_inner(spec, cfg, profile=profile, emitter=emitter)
        else:
            result = _train_inner(spec, cfg, profile=profile, emitter=emitter)
    except Exception as exc:
        if emitter is not None:
            emitter.emit(
                "run_failed",
                {
                    "graph_id": spec.id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        if card_path is not None:
            record_result(
                card_path,
                Result(
                    status="failed",
                    scores={},
                    peak_vram_mib=None,
                    tokens_per_s=None,
                    gpu_hours=0.0,
                    notes=f"{type(exc).__name__}: {exc}",
                    verified_by=None,
                    hardware=hardware_profile(),
                ),
            )
        raise

    if emitter is not None:
        emitter.emit(
            "run_finished",
            {
                "graph_id": spec.id,
                "status": "measured",
                "val_loss": result.val_loss,
                "distinct_params": result.distinct_params,
                "active_params": result.active_params,
                "steps": result.steps,
                "wall_seconds": result.wall_seconds,
                "monotonic_seconds": result.monotonic_seconds,
                "peak_vram_mib": result.peak_vram_mib,
                "idle_context_mib": result.idle_context_mib,
                "total_estimated_mib": result.total_estimated_mib,
            },
        )

    if card_path is not None:
        on_gpu = device.type == "cuda"
        backends_note = ", ".join(
            f"{k}={v}" for k, v in sorted(result.kernel_backends.items())
        )
        notes = "verdict not judged by train_graph_scratch; compare val_loss with the baseline card at equal budget"
        if backends_note:
            notes = f"{notes}; kernel_backends: {backends_note}"
        record_result(
            card_path,
            Result(
                status="measured",
                scores={
                    "val_loss": result.val_loss,
                    "params": float(result.distinct_params),
                    "distinct_params": float(result.distinct_params),
                    "active_per_token": float(result.active_params),
                    "steps": float(result.steps),
                    "wall_seconds": result.wall_seconds,
                    "monotonic_seconds": result.monotonic_seconds,
                },
                peak_vram_mib=result.peak_vram_mib if on_gpu else None,
                tokens_per_s=tokens_per_second(
                    result.steps * cfg.batch_size * cfg.seq_len, result.monotonic_seconds
                ),
                gpu_hours=result.monotonic_seconds / 3600.0 if on_gpu else 0.0,
                notes=notes,
                verified_by=None,
                hardware=hardware_profile(),
            ),
        )

    return result
