"""Offline activation-cached block-local distillation for ModularModel nodes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

from safetensors.torch import save_file
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from farabi.core.contracts import ExecContext
from farabi.core.events import EventEmitter
from farabi.core.graph import ModularModel
from farabi.core.registry import REGISTRY
from farabi.eval.provenance import detect_kernel_backends
from farabi.gpu.meter import VramMeter
from farabi.gpu.queue import gpu_slot
from farabi.plugins import register_builtin_plugins
from farabi.profiles import HardwareProfile

MAX_GPU_MINUTES = 6 * 60  # no single GPU job over 6 hours without the owner's approval

_CACHE_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


@dataclass
class DistillConfig:
    """Configuration for offline block-local node distillation."""

    node_id: str
    replacement_plugin: str
    replacement_kind: str
    replacement_config: dict[str, Any]
    max_steps: int
    batch_size: int
    lr: float = 1e-3
    grad_clip: float = 1.0
    cosine_weight: float = 0.1
    seed: int = 0
    device: str = "cpu"
    max_minutes: float = 10.0
    aux_loss_weight: float = 0.01


@dataclass
class DistillResult:
    """Measured outcome of an offline block-local distillation run."""

    node_id: str
    replacement_plugin: str
    train_loss: float
    val_mse: float
    val_cosine: float
    steps: int
    wall_seconds: float
    monotonic_seconds: float
    peak_vram_mib: float
    idle_context_mib: float
    total_estimated_mib: float
    kernel_backends: dict[str, str] = field(default_factory=dict)
    weights_path: Path = Path()


def _is_pos_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _module_device(module: nn.Module) -> torch.device:
    for param in module.parameters():
        return param.device
    for buf in module.buffers():
        return buf.device
    return torch.device("cpu")


def _device_matches(actual: torch.device, expected: torch.device) -> bool:
    norm_actual = torch.device("cpu") if actual.type == "cpu" and actual.index == 0 else actual
    norm_expected = (
        torch.device("cpu") if expected.type == "cpu" and expected.index == 0 else expected
    )
    if norm_expected.index is None:
        return norm_actual.type == norm_expected.type
    return norm_actual == norm_expected


def _hash_token_rows(batches: Sequence[Tensor], split_name: str) -> tuple[set[str], int]:
    hashes: set[str] = set()
    total_rows = 0
    for idx, batch in enumerate(batches):
        if not isinstance(batch, Tensor):
            raise TypeError(
                f"{split_name}[{idx}] must be a Tensor, got {type(batch).__name__}"
            )
        if batch.ndim != 2 or batch.size(0) < 1 or batch.size(1) < 1:
            raise ValueError(
                f"{split_name}[{idx}] must be 2D (B, T) with B, T >= 1, "
                f"got shape {tuple(batch.shape)}"
            )
        if batch.is_floating_point() or batch.is_complex() or batch.dtype == torch.bool:
            raise ValueError(
                f"{split_name}[{idx}] must have an integer dtype, got {batch.dtype}"
            )
        canonical = batch.detach().to(device="cpu", dtype=torch.int64).contiguous()
        for row in canonical:
            hashes.add(hashlib.sha256(row.numpy().tobytes()).hexdigest())
            total_rows += 1
    return hashes, total_rows


def _capture_split(
    model: ModularModel,
    target_node: nn.Module,
    node_id: str,
    batches: Sequence[Tensor],
    *,
    device: torch.device,
    target_dtype: torch.dtype,
    split_name: str,
) -> tuple[list[Tensor], list[Tensor]]:
    inputs_out: list[Tensor] = []
    targets_out: list[Tensor] = []
    captured: list[tuple[Tensor, Tensor]] = []

    def _hook(_module: nn.Module, mod_inputs: tuple[Any, ...], mod_output: Any) -> None:
        if captured:
            raise RuntimeError(
                f"Node {node_id!r} fired more than once in a single forward pass during "
                f"{split_name} capture; looped schedules are not yet supported"
            )
        if not mod_inputs or not isinstance(mod_inputs[0], Tensor):
            raise TypeError(
                f"Expected Tensor as first input to node {node_id!r}, "
                f"got {type(mod_inputs[0]).__name__ if mod_inputs else 'empty'}"
            )
        input_x = mod_inputs[0]
        if isinstance(mod_output, tuple):
            if not mod_output:
                raise TypeError(f"Node {node_id!r} returned an empty tuple")
            output_y = mod_output[0]
        else:
            output_y = mod_output
        if not isinstance(output_y, Tensor):
            raise TypeError(
                f"Expected Tensor output from node {node_id!r}, got {type(output_y).__name__}"
            )
        if tuple(input_x.shape) != tuple(output_y.shape):
            raise ValueError(
                f"Node {node_id!r} activation shape mismatch: "
                f"input={tuple(input_x.shape)} vs output={tuple(output_y.shape)}"
            )
        input_cast = input_x.detach().to(device="cpu", dtype=target_dtype).contiguous()
        output_cast = output_y.detach().to(device="cpu", dtype=target_dtype).contiguous()
        if not torch.isfinite(input_cast).all() or not torch.isfinite(output_cast).all():
            raise FloatingPointError(
                f"Node {node_id!r} produced non-finite activations during {split_name} capture "
                f"(after cast to {target_dtype})"
            )
        captured.append((input_cast, output_cast))

    handle = target_node.register_forward_hook(_hook)
    try:
        for idx, batch in enumerate(batches):
            captured.clear()
            tokens = batch.to(device=device, dtype=torch.long)
            ctx = ExecContext(mode="eval", seq_len=tokens.size(1))
            model(tokens, state=None, ctx=ctx)
            if len(captured) != 1:
                raise RuntimeError(
                    f"Node {node_id!r} did not execute on {split_name}[{idx}]"
                )
            inputs_out.append(captured[0][0])
            targets_out.append(captured[0][1])
    finally:
        handle.remove()

    return inputs_out, targets_out


def cache_node_activations(
    model: ModularModel,
    node_id: str,
    train_batches: Sequence[Tensor],
    val_batches: Sequence[Tensor],
    *,
    out_dir: Path,
    cache_dtype: str = "bf16",
) -> Path:
    """Capture disjoint CPU-cached ``(input, output)`` activations for one donor node."""
    if node_id not in model.nodes:
        raise ValueError(
            f"Unknown node_id {node_id!r}; available nodes: {sorted(model.nodes.keys())}"
        )
    if cache_dtype not in _CACHE_DTYPES:
        raise ValueError(
            f"Unsupported cache_dtype {cache_dtype!r}; expected one of {sorted(_CACHE_DTYPES)}"
        )
    if not train_batches:
        raise ValueError("train_batches must not be empty")
    if not val_batches:
        raise ValueError("val_batches must not be empty")

    train_hashes, train_count = _hash_token_rows(train_batches, "train_batches")
    val_hashes, val_count = _hash_token_rows(val_batches, "val_batches")
    overlap = train_hashes & val_hashes
    if overlap:
        raise ValueError(
            f"Train/val overlap detected: {len(overlap)} shared sequence(s) between splits"
        )

    target_dtype = _CACHE_DTYPES[cache_dtype]
    device = _module_device(model)
    target_node = model.nodes[node_id]

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            train_inputs, train_targets = _capture_split(
                model,
                target_node,
                node_id,
                train_batches,
                device=device,
                target_dtype=target_dtype,
                split_name="train",
            )
            val_inputs, val_targets = _capture_split(
                model,
                target_node,
                node_id,
                val_batches,
                device=device,
                target_dtype=target_dtype,
                split_name="val",
            )
    finally:
        model.train(was_training)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    torch.save({"inputs": train_inputs, "targets": train_targets}, out_path / "train.pt")
    torch.save({"inputs": val_inputs, "targets": val_targets}, out_path / "val.pt")

    input_shape = list(train_inputs[0].shape)
    target_shape = list(train_targets[0].shape)
    meta = {
        "node_id": node_id,
        "cache_dtype": cache_dtype,
        "d_model": int(input_shape[-1]),
        "train_count": train_count,
        "val_count": val_count,
        "overlap": 0,
        "input_shape": input_shape,
        "target_shape": target_shape,
    }
    (out_path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_path


def _validate_distill_config(cfg: DistillConfig) -> torch.device:
    if not _is_pos_int(cfg.max_steps):
        raise ValueError(f"max_steps must be a positive int, got {cfg.max_steps!r}")
    if not _is_pos_int(cfg.batch_size):
        raise ValueError(f"batch_size must be a positive int, got {cfg.batch_size!r}")
    if not _is_finite_number(cfg.lr) or float(cfg.lr) <= 0.0:
        raise ValueError(f"lr must be a finite positive number, got {cfg.lr!r}")
    if not _is_finite_number(cfg.grad_clip) or float(cfg.grad_clip) <= 0.0:
        raise ValueError(f"grad_clip must be a finite positive number, got {cfg.grad_clip!r}")
    if not _is_finite_number(cfg.cosine_weight) or float(cfg.cosine_weight) < 0.0:
        raise ValueError(
            f"cosine_weight must be a finite non-negative number, got {cfg.cosine_weight!r}"
        )
    if not _is_finite_number(cfg.aux_loss_weight) or float(cfg.aux_loss_weight) < 0.0:
        raise ValueError(
            f"aux_loss_weight must be a finite non-negative number, got {cfg.aux_loss_weight!r}"
        )
    if not _is_finite_number(cfg.max_minutes) or float(cfg.max_minutes) <= 0.0:
        raise ValueError(
            f"max_minutes must be a finite positive number, got {cfg.max_minutes!r}"
        )
    device = torch.device(cfg.device)
    if device.type == "cuda" and float(cfg.max_minutes) > MAX_GPU_MINUTES:
        raise ValueError(f"max_minutes {cfg.max_minutes} exceeds 6 h; needs owner approval")
    return device


def _load_split_pt(path: Path, split_name: str) -> tuple[list[Tensor], list[Tensor]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing activation cache file: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "inputs" not in payload or "targets" not in payload:
        raise ValueError(f"{split_name} cache {path} must be a dict with 'inputs' and 'targets'")
    inputs = list(payload["inputs"])
    targets = list(payload["targets"])
    if not inputs or len(inputs) != len(targets):
        raise ValueError(
            f"{split_name} cache {path} must have non-empty equal-length inputs/targets "
            f"(got {len(inputs)} inputs, {len(targets)} targets)"
        )
    for idx, (x, y) in enumerate(zip(inputs, targets)):
        if not isinstance(x, Tensor) or not isinstance(y, Tensor):
            raise ValueError(f"{split_name}[{idx}] entries must be Tensors")
        if x.ndim != 3 or tuple(x.shape) != tuple(y.shape):
            raise ValueError(
                f"{split_name}[{idx}] must be matching 3D (B, T, D) tensors, "
                f"got input={tuple(x.shape)} target={tuple(y.shape)}"
            )
    return inputs, targets


def _student_forward(student: nn.Module, x: Tensor, *, mode: str) -> Tensor:
    ctx = ExecContext(mode=mode, seq_len=x.size(1))
    out = student(x, None, ctx)
    if isinstance(out, tuple):
        if not out:
            raise TypeError("Replacement node returned an empty tuple")
        pred = out[0]
    else:
        pred = out
    if not isinstance(pred, Tensor):
        raise TypeError(f"Replacement node returned {type(pred).__name__}, expected Tensor")
    return pred


def _consume_aux_loss(student: nn.Module, device: torch.device) -> tuple[Tensor, float]:
    aux_raw = getattr(student, "last_aux_loss", None)
    if aux_raw is None:
        return torch.zeros((), device=device, dtype=torch.float32), 0.0
    student.last_aux_loss = None
    aux_f32 = aux_raw.float()
    aux_val = float(aux_f32.item())
    if not math.isfinite(aux_val):
        raise FloatingPointError(f"Replacement node emitted non-finite aux_loss: {aux_val}")
    return aux_f32, aux_val


def _compute_loss(
    pred: Tensor,
    target: Tensor,
    student: nn.Module,
    *,
    cosine_weight: float,
    aux_loss_weight: float,
) -> tuple[Tensor, float, float]:
    pred_f = pred.float()
    target_f = target.float()
    mse = F.mse_loss(pred_f, target_f)
    cos = F.cosine_similarity(pred_f, target_f, dim=-1, eps=1e-8).mean()
    aux_tensor, aux_val = _consume_aux_loss(student, pred_f.device)
    total = mse + cosine_weight * (1.0 - cos) + aux_loss_weight * aux_tensor
    loss_val = float(total.item())
    if not math.isfinite(loss_val):
        raise FloatingPointError(f"Distillation loss is not finite: {loss_val}")
    return total, loss_val, aux_val


@torch.no_grad()
def _eval_validation(
    student: nn.Module,
    val_inputs: list[Tensor],
    val_targets: list[Tensor],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[float, float]:
    was_training = student.training
    student.eval()
    try:
        sq_err_sum = 0.0
        elem_count = 0
        cos_sum = 0.0
        tok_count = 0
        for x_batch, y_batch in zip(val_inputs, val_targets):
            for start in range(0, x_batch.size(0), batch_size):
                x = x_batch[start : start + batch_size].to(device=device, dtype=torch.float32)
                y = y_batch[start : start + batch_size].to(device=device, dtype=torch.float32)
                pred = _student_forward(student, x, mode="eval")
                if getattr(student, "last_aux_loss", None) is not None:
                    student.last_aux_loss = None
                pred_f = pred.float()
                sq_err_sum += float((pred_f - y).pow(2).sum().item())
                elem_count += int(y.numel())
                cos_sum += float(F.cosine_similarity(pred_f, y, dim=-1, eps=1e-8).sum().item())
                tok_count += int(y.size(0) * y.size(1))
        val_mse = sq_err_sum / elem_count
        val_cosine = cos_sum / tok_count
        if not math.isfinite(val_mse) or not math.isfinite(val_cosine):
            raise FloatingPointError(
                f"Validation metrics are not finite: val_mse={val_mse}, val_cosine={val_cosine}"
            )
        return val_mse, val_cosine
    finally:
        student.train(was_training)


def _sample_train_batch(
    train_pool: tuple[Tensor, Tensor] | None,
    train_inputs: list[Tensor],
    train_targets: list[Tensor],
    batch_size: int,
    gen: torch.Generator,
) -> tuple[Tensor, Tensor]:
    if train_pool is not None:
        pool_x, pool_y = train_pool
        idx = torch.randint(0, pool_x.size(0), (batch_size,), generator=gen)
        return pool_x[idx], pool_y[idx]
    b_idx = int(torch.randint(0, len(train_inputs), (1,), generator=gen).item())
    bx, by = train_inputs[b_idx], train_targets[b_idx]
    idx = torch.randint(0, bx.size(0), (batch_size,), generator=gen)
    return bx[idx], by[idx]


def _distill_inner(
    train_inputs: list[Tensor],
    train_targets: list[Tensor],
    val_inputs: list[Tensor],
    val_targets: list[Tensor],
    cfg: DistillConfig,
    factory: Any,
    *,
    device: torch.device,
    out_weights_path: Path,
    emitter: EventEmitter | None,
) -> DistillResult:
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    first_tail = tuple(train_inputs[0].shape[1:])
    if all(tuple(t.shape[1:]) == first_tail for t in train_inputs):
        train_pool: tuple[Tensor, Tensor] | None = (
            torch.cat(train_inputs, dim=0),
            torch.cat(train_targets, dim=0),
        )
    else:
        train_pool = None

    meter = VramMeter()
    with meter:
        student: nn.Module = factory(**cfg.replacement_config).to(
            device=device, dtype=torch.float32
        )

        # 1-batch preflight smoke check on first train batch.
        x0 = train_inputs[0][:1].to(device=device, dtype=torch.float32)
        y0 = train_targets[0][:1].to(device=device, dtype=torch.float32)
        student.train()
        student.zero_grad(set_to_none=True)
        pred0 = _student_forward(student, x0, mode="train")
        if tuple(pred0.shape) != tuple(y0.shape):
            raise ValueError(
                f"Preflight output shape mismatch: got {tuple(pred0.shape)}, "
                f"expected {tuple(y0.shape)}"
            )
        if pred0.dtype != torch.float32:
            raise ValueError(f"Preflight expected fp32 output, got {pred0.dtype}")
        if not _device_matches(pred0.device, device):
            raise ValueError(f"Preflight output on {pred0.device}, expected {device}")
        smoke_loss, smoke_loss_val, smoke_aux_val = _compute_loss(
            pred0,
            y0,
            student,
            cosine_weight=cfg.cosine_weight,
            aux_loss_weight=cfg.aux_loss_weight,
        )
        smoke_loss.backward()
        has_params = False
        has_grad = False
        for name, param in student.named_parameters():
            has_params = True
            if param.grad is None:
                continue
            has_grad = True
            if not torch.isfinite(param.grad).all():
                raise FloatingPointError(
                    f"Preflight smoke gradient is not finite for parameter {name!r}"
                )
        if has_params and not has_grad:
            raise RuntimeError("Preflight smoke produced no gradients for any parameter")
        student.zero_grad(set_to_none=True)

        if emitter is not None:
            emitter.emit(
                "preflight_result",
                {
                    "ok": True,
                    "node_id": cfg.node_id,
                    "replacement_plugin": cfg.replacement_plugin,
                    "loss": smoke_loss_val,
                    "aux_loss": smoke_aux_val,
                    "finite_grads": True,
                    "output_shape": list(pred0.shape),
                    "dtype": str(pred0.dtype),
                    "device": str(device),
                },
            )

        trainable_params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=cfg.lr) if trainable_params else None
        budget_s = float(cfg.max_minutes) * 60.0
        wall_start = time.time()
        mono_start = time.monotonic()
        steps = 0
        last_loss = smoke_loss_val

        while steps < cfg.max_steps and (time.monotonic() - mono_start) < budget_s:
            x_cpu, y_cpu = _sample_train_batch(
                train_pool, train_inputs, train_targets, cfg.batch_size, gen
            )
            x = x_cpu.to(device=device, dtype=torch.float32)
            y = y_cpu.to(device=device, dtype=torch.float32)
            pred = _student_forward(student, x, mode="train")
            loss, loss_val, aux_val = _compute_loss(
                pred,
                y,
                student,
                cosine_weight=cfg.cosine_weight,
                aux_loss_weight=cfg.aux_loss_weight,
            )
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
                if not math.isfinite(float(grad_norm)):
                    raise FloatingPointError(
                        f"Non-finite gradient norm ({float(grad_norm)}) at step {steps + 1}"
                    )
                opt.step()
            steps += 1
            last_loss = loss_val
            if emitter is not None:
                emitter.emit(
                    "step_metrics",
                    {
                        "step": steps,
                        "loss": loss_val,
                        "aux_loss": aux_val,
                        "elapsed_monotonic_s": time.monotonic() - mono_start,
                    },
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        monotonic_seconds = time.monotonic() - mono_start
        wall_seconds = time.time() - wall_start

        val_mse, val_cosine = _eval_validation(
            student,
            val_inputs,
            val_targets,
            batch_size=cfg.batch_size,
            device=device,
        )

    weights_path = Path(out_weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            k: v.detach().cpu().clone(memory_format=torch.contiguous_format)
            for k, v in student.state_dict().items()
        },
        str(weights_path),
    )

    peak_vram_mib = meter.peak_mib if device.type == "cuda" else 0.0
    idle_context_mib = meter.idle_context_mib if device.type == "cuda" else 0.0
    total_estimated_mib = meter.total_estimated_mib if device.type == "cuda" else 0.0

    return DistillResult(
        node_id=cfg.node_id,
        replacement_plugin=cfg.replacement_plugin,
        train_loss=last_loss,
        val_mse=val_mse,
        val_cosine=val_cosine,
        steps=steps,
        wall_seconds=wall_seconds,
        monotonic_seconds=monotonic_seconds,
        peak_vram_mib=peak_vram_mib,
        idle_context_mib=idle_context_mib,
        total_estimated_mib=total_estimated_mib,
        kernel_backends=detect_kernel_backends(),
        weights_path=weights_path,
    )


def distill_node_local(
    cache_dir: Path,
    cfg: DistillConfig,
    *,
    out_weights_path: Path,
    profile: HardwareProfile,
    events_path: Path | None = None,
) -> DistillResult:
    """Train a replacement plugin node offline in fp32 master weights from cached activations."""
    register_builtin_plugins()
    emitter = EventEmitter(events_path) if events_path is not None else None
    if emitter is not None:
        emitter.emit(
            "run_started",
            {
                "node_id": cfg.node_id,
                "replacement_kind": cfg.replacement_kind,
                "replacement_plugin": cfg.replacement_plugin,
                "profile_id": profile.id,
                "device": cfg.device,
                "max_steps": cfg.max_steps,
                "batch_size": cfg.batch_size,
                "lr": cfg.lr,
                "cosine_weight": cfg.cosine_weight,
                "aux_loss_weight": cfg.aux_loss_weight,
                "seed": cfg.seed,
                "cache_dir": str(cache_dir),
            },
        )

    try:
        device = _validate_distill_config(cfg)
        cache_path = Path(cache_dir)
        meta_path = cache_path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing activation cache metadata: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw_overlap = meta.get("overlap", -1)
        if isinstance(raw_overlap, bool) or not isinstance(raw_overlap, int) or raw_overlap != 0:
            raise ValueError(
                f"Activation cache {cache_path} reports invalid or non-zero train/val overlap: "
                f"{raw_overlap!r}"
            )

        train_inputs, train_targets = _load_split_pt(cache_path / "train.pt", "train")
        val_inputs, val_targets = _load_split_pt(cache_path / "val.pt", "val")

        _, factory = REGISTRY.get(cfg.replacement_kind, cfg.replacement_plugin)
        estimator = REGISTRY.get_estimator(cfg.replacement_kind, cfg.replacement_plugin)
        if estimator is not None:
            hint = estimator(cfg.replacement_config, "fp32")
            weights_mib = (hint.param_count * 4.0) / float(2**20)
            estimated_train_mib = 4.0 * weights_mib + profile.idle_context_mib
            if device.type == "cuda" and estimated_train_mib > profile.vram_budget_mib:
                raise ValueError(
                    f"Replacement node ({cfg.replacement_kind}/{cfg.replacement_plugin}) "
                    f"fp32 training estimate ({estimated_train_mib:.1f} MiB = 4x "
                    f"{weights_mib:.1f} MiB weights/grads/AdamW + {profile.idle_context_mib:.1f} MiB "
                    f"idle) exceeds profile {profile.id!r} budget ({profile.vram_budget_mib} MiB)"
                )

        if device.type == "cuda":
            with gpu_slot(f"distill:{cfg.node_id}"):
                result = _distill_inner(
                    train_inputs,
                    train_targets,
                    val_inputs,
                    val_targets,
                    cfg,
                    factory,
                    device=device,
                    out_weights_path=out_weights_path,
                    emitter=emitter,
                )
        else:
            result = _distill_inner(
                train_inputs,
                train_targets,
                val_inputs,
                val_targets,
                cfg,
                factory,
                device=device,
                out_weights_path=out_weights_path,
                emitter=emitter,
            )
    except Exception as exc:
        if emitter is not None:
            emitter.emit(
                "run_failed",
                {
                    "node_id": cfg.node_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
        raise

    if emitter is not None:
        emitter.emit(
            "run_finished",
            {
                "node_id": result.node_id,
                "replacement_plugin": result.replacement_plugin,
                "status": "measured",
                "train_loss": result.train_loss,
                "val_mse": result.val_mse,
                "val_cosine": result.val_cosine,
                "steps": result.steps,
                "wall_seconds": result.wall_seconds,
                "monotonic_seconds": result.monotonic_seconds,
                "peak_vram_mib": result.peak_vram_mib,
                "idle_context_mib": result.idle_context_mib,
                "total_estimated_mib": result.total_estimated_mib,
                "weights_path": str(result.weights_path),
            },
        )
    return result
