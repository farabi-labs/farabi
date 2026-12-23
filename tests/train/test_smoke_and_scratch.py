"""Tests for pre-flight smoke gate and GraphSpec scratch trainer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from farabi.cards.schema import ExperimentCard, load_card, save_card
from farabi.core.graph import GraphSpec, NodeSpec, build_model
from farabi.plugins import register_builtin_plugins
from farabi.profiles import load_profile
from farabi.train.scratch import ScratchConfig, ScratchResult, train_graph_scratch
from farabi.train.smoke import run_preflight_smoke

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILE_8GB = REPO_ROOT / "profiles" / "8gb-laptop.yaml"


def _make_cpu_spec(
    *,
    vocab_size: int = 256,
    d_model: int = 32,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    shared_layers: bool = False,
    tied: bool = True,
    precision: str = "fp32",
    placement: str = "cpu",
) -> GraphSpec:
    encoder = NodeSpec(
        plugin="byte",
        kind="encoder",
        config={"vocab_size": vocab_size, "d_model": d_model, "max_seq_len": 8192},
        precision=precision,
        placement=placement,
    )
    if shared_layers:
        nodes = {
            "attn_0": NodeSpec(
                plugin="softmax_attn",
                kind="mixer",
                config={
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "bias": False,
                },
                precision=precision,
                placement=placement,
            ),
            "mlp_0": NodeSpec(
                plugin="mlp",
                kind="channel",
                config={"d_model": d_model, "expansion": 2, "activation": "gelu"},
                precision=precision,
                placement=placement,
            ),
        }
        steps = ["attn_0", "mlp_0", "attn_0", "mlp_0"]
    else:
        nodes = {
            "attn_0": NodeSpec(
                plugin="softmax_attn",
                kind="mixer",
                config={
                    "d_model": d_model,
                    "n_heads": n_heads,
                    "n_kv_heads": n_kv_heads,
                    "bias": False,
                },
                precision=precision,
                placement=placement,
            ),
            "mlp_0": NodeSpec(
                plugin="mlp",
                kind="channel",
                config={"d_model": d_model, "expansion": 2, "activation": "gelu"},
                precision=precision,
                placement=placement,
            ),
        }
        steps = ["attn_0", "mlp_0"]

    lm_head_cfg: dict[str, object] = {"d_model": d_model, "vocab_size": vocab_size}
    if tied:
        lm_head_cfg["tied_from"] = "encoder.embed.weight"

    return GraphSpec(
        schema_version=1,
        id="tiny-cpu-baseline",
        description="Tiny CPU baseline graph for smoke and scratch trainer tests.",
        license="MIT",
        origin="scratch",
        target_profile="8gb-laptop",
        encoder=encoder,
        nodes=nodes,
        depth_schedule={"plugin": "sequential", "steps": steps},
        memory=None,
        readouts={
            "lm_head": NodeSpec(
                plugin="lm_head",
                kind="readout",
                config=lm_head_cfg,
                precision=precision,
                placement=placement,
            )
        },
    )


def _synthetic_bytes(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.txt"
    path.write_bytes(b"the quick brown fox jumps over the lazy dog. " * 120)
    return path


def test_preflight_smoke_passes_on_cpu_baseline():
    register_builtin_plugins()
    spec = _make_cpu_spec()
    model = build_model(spec, mode="train")
    sample_tokens = torch.randint(0, 256, (2, 17))
    res = run_preflight_smoke(
        model,
        sample_tokens,
        device="cpu",
        train_len=1024,
        val_len=256,
    )
    assert res["ok"] is True
    assert math.isfinite(res["loss"])
    assert res["finite_grads"] is True
    # Grads must be cleared after the smoke gate completes.
    assert all(p.grad is None for p in model.parameters())


def test_preflight_smoke_rejects_empty_split():
    register_builtin_plugins()
    spec = _make_cpu_spec()
    model = build_model(spec, mode="train")
    sample_tokens = torch.randint(0, 256, (2, 17))
    with pytest.raises(ValueError, match="train_len"):
        run_preflight_smoke(model, sample_tokens, device="cpu", train_len=0, val_len=128)
    with pytest.raises(ValueError, match="val_len"):
        run_preflight_smoke(model, sample_tokens, device="cpu", train_len=128, val_len=0)


def test_preflight_smoke_rejects_short_sample_tokens():
    register_builtin_plugins()
    spec = _make_cpu_spec()
    model = build_model(spec, mode="train")
    with pytest.raises(ValueError, match="seq"):
        run_preflight_smoke(
            model, torch.randint(0, 256, (2, 1)), device="cpu", train_len=128, val_len=64
        )


def test_train_graph_scratch_emits_events_and_records_distinct_and_active_params(tmp_path):
    data_path = _synthetic_bytes(tmp_path)
    events_path = tmp_path / "events.jsonl"
    card_path = tmp_path / "card.yaml"
    save_card(
        ExperimentCard(
            id="graph-001",
            track="explore",
            axis="baseline",
            rung="micro",
            hypothesis="Shared-layer CPU graph trains cleanly and logs events.",
            change="none",
            metric="val_loss",
            win_margin="lower val_loss",
            gpu_budget_hours=0.1,
            baseline_id=None,
            result=None,
        ),
        card_path,
    )

    spec = _make_cpu_spec(shared_layers=True)
    profile = load_profile(PROFILE_8GB)
    cfg = ScratchConfig(
        seq_len=16,
        batch_size=4,
        max_steps=5,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device="cpu",
    )
    r = train_graph_scratch(
        spec,
        cfg,
        profile=profile,
        card_path=card_path,
        events_path=events_path,
    )
    assert isinstance(r, ScratchResult)
    assert math.isfinite(r.val_loss)
    assert r.steps == 5
    assert r.distinct_params > 0
    assert r.active_params > 0
    assert r.active_params > r.distinct_params  # shared_layers executed twice
    assert r.wall_seconds >= 0.0
    assert r.monotonic_seconds >= 0.0

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    types = [ev["type"] for ev in events]
    assert "run_started" in types
    assert "preflight_result" in types
    assert "step_metrics" in types
    assert "run_finished" in types
    assert all(ev["schema_version"] == 1 for ev in events)
    assert types.count("step_metrics") == 5

    card = load_card(card_path)
    assert card.result is not None
    assert card.result.status == "measured"
    assert card.result.scores["val_loss"] == pytest.approx(r.val_loss)
    assert card.result.scores["distinct_params"] == float(r.distinct_params)
    assert card.result.scores["active_per_token"] == float(r.active_params)
    assert "wall_seconds" in card.result.scores
    assert "monotonic_seconds" in card.result.scores
    assert card.result.hardware is not None
    assert card.result.notes is not None
    assert "kernel_backends" in card.result.notes
    assert "causal_conv1d=" in card.result.notes
    assert "flash_linear_attention=" in card.result.notes


def test_check_device_placement_normalizes_cuda_index() -> None:
    from farabi.train.scratch import _check_device_placement

    cuda_spec = _make_cpu_spec(precision="bf16", placement="cuda:0")
    # Bare "cuda" matches "cuda:0".
    _check_device_placement(cuda_spec, "cuda")
    _check_device_placement(cuda_spec, "cuda:0")

    with pytest.raises(ValueError, match="cpu"):
        _check_device_placement(cuda_spec, "cpu")
    with pytest.raises(ValueError, match="cuda:1"):
        _check_device_placement(cuda_spec, "cuda:1")

    cpu_spec = _make_cpu_spec(precision="fp32", placement="cpu")
    _check_device_placement(cpu_spec, "cpu:0")
    cpu0_spec = _make_cpu_spec(precision="fp32", placement="cpu:0")
    _check_device_placement(cpu0_spec, "cpu")


@pytest.mark.parametrize(
    ("placement", "device"),
    [
        ("cpu", "cpu:0"),
        ("cpu:0", "cpu"),
    ],
)
def test_train_graph_scratch_accepts_cpu_zero_alias(
    tmp_path: Path, placement: str, device: str
) -> None:
    data_path = _synthetic_bytes(tmp_path)
    spec = _make_cpu_spec(precision="fp32", placement=placement)
    profile = load_profile(PROFILE_8GB)
    cfg = ScratchConfig(
        seq_len=16,
        batch_size=4,
        max_steps=1,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device=device,
    )
    res = train_graph_scratch(spec, cfg, profile=profile)
    assert res.steps == 1
    assert math.isfinite(res.val_loss)


def test_train_graph_scratch_invalid_device_records_failure(tmp_path: Path) -> None:
    data_path = _synthetic_bytes(tmp_path)
    events_path = tmp_path / "events.jsonl"
    card_path = tmp_path / "card.yaml"
    save_card(
        ExperimentCard(
            id="bad-device-001",
            track="explore",
            axis="baseline",
            rung="micro",
            hypothesis="Invalid device emits run_failed and records a failed card.",
            change="none",
            metric="val_loss",
            win_margin="lower val_loss",
            gpu_budget_hours=0.1,
            baseline_id=None,
            result=None,
        ),
        card_path,
    )
    spec = _make_cpu_spec()
    profile = load_profile(PROFILE_8GB)
    cfg = ScratchConfig(
        seq_len=16,
        batch_size=4,
        max_steps=1,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device="bogus_device",
    )
    with pytest.raises(RuntimeError):
        train_graph_scratch(
            spec,
            cfg,
            profile=profile,
            card_path=card_path,
            events_path=events_path,
        )

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert [ev["type"] for ev in events] == ["run_started", "run_failed"]
    card = load_card(card_path)
    assert card.result is not None
    assert card.result.status == "failed"


def test_train_graph_scratch_rejects_invalid_graph_before_training(tmp_path):
    data_path = _synthetic_bytes(tmp_path)
    events_path = tmp_path / "events.jsonl"
    spec = _make_cpu_spec(precision="fp8")
    profile = load_profile(PROFILE_8GB)
    cfg = ScratchConfig(
        seq_len=16,
        batch_size=4,
        max_steps=2,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device="cpu",
    )
    with pytest.raises(ValueError, match="fp8"):
        train_graph_scratch(spec, cfg, profile=profile, events_path=events_path)


def test_train_graph_scratch_guards_log_every_and_mode(tmp_path):
    data_path = _synthetic_bytes(tmp_path)
    spec = _make_cpu_spec()
    profile = load_profile(PROFILE_8GB)
    with pytest.raises(ValueError, match="log_every"):
        train_graph_scratch(
            spec,
            ScratchConfig(
                seq_len=16,
                batch_size=4,
                max_steps=1,
                max_minutes=1.0,
                seed=0,
                data_path=data_path,
                device="cpu",
                log_every=0,
            ),
            profile=profile,
        )
    with pytest.raises(ValueError, match="log_every"):
        train_graph_scratch(
            spec,
            ScratchConfig(
                seq_len=16,
                batch_size=4,
                max_steps=1,
                max_minutes=1.0,
                seed=0,
                data_path=data_path,
                device="cpu",
                log_every=-1,
            ),
            profile=profile,
        )
    with pytest.raises(ValueError, match="mode"):
        train_graph_scratch(
            spec,
            ScratchConfig(
                seq_len=16,
                batch_size=4,
                max_steps=1,
                max_minutes=1.0,
                seed=0,
                data_path=data_path,
                device="cpu",
                mode="eval",
            ),
            profile=profile,
        )


def test_micro_bridge_uses_fp32_on_cuda(tmp_path, monkeypatch):
    from contextlib import nullcontext

    import farabi.micro.train as micro_train

    captured: dict[str, object] = {}

    def fake_scratch(spec, cfg, *, profile, card_path=None, events_path=None):
        captured["spec"] = spec
        captured["cfg"] = cfg
        return ScratchResult(
            val_loss=1.0,
            distinct_params=10,
            active_params=10,
            steps=1,
            wall_seconds=0.1,
            monotonic_seconds=0.1,
            peak_vram_mib=0.0,
            idle_context_mib=0.0,
            total_estimated_mib=0.0,
            preflight={"ok": True},
        )

    monkeypatch.setattr(micro_train, "gpu_slot", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(micro_train, "train_graph_scratch", fake_scratch)

    data_path = _synthetic_bytes(tmp_path)
    cfg = micro_train.MicroConfig(
        block="baseline",
        d_model=32,
        n_layers=1,
        n_heads=4,
        loops=1,
        seq_len=16,
        batch_size=4,
        max_steps=1,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device="cuda",
    )
    micro_train.train_micro(cfg, None)

    spec = captured["spec"]
    assert isinstance(spec, GraphSpec)
    all_nodes = [spec.encoder, *spec.nodes.values(), *spec.readouts.values()]
    assert all(node.precision == "fp32" for node in all_nodes)
    assert all(node.placement == "cuda:0" for node in all_nodes)


def test_train_graph_scratch_raises_on_nonfinite_step_loss(tmp_path, monkeypatch):
    import farabi.train.scratch as scratch_mod

    data_path = _synthetic_bytes(tmp_path)
    events_path = tmp_path / "events.jsonl"
    spec = _make_cpu_spec()
    profile = load_profile(PROFILE_8GB)

    real_ce = scratch_mod.F.cross_entropy
    calls = 0

    def _nan_ce(*args, **kwargs):
        nonlocal calls
        calls += 1
        out = real_ce(*args, **kwargs)
        # First call runs inside preflight smoke; fail on the first training step.
        return out if calls == 1 else out * float("nan")

    monkeypatch.setattr(scratch_mod.F, "cross_entropy", _nan_ce)

    with pytest.raises(FloatingPointError, match="nan"):
        train_graph_scratch(
            spec,
            ScratchConfig(
                seq_len=16,
                batch_size=4,
                max_steps=2,
                max_minutes=1.0,
                seed=0,
                data_path=data_path,
                device="cpu",
            ),
            profile=profile,
            events_path=events_path,
        )

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    types = [ev["type"] for ev in events]
    assert "step_metrics" not in types
    assert "run_failed" in types


def test_train_graph_scratch_adds_aux_loss_and_reports_kernel_backends(tmp_path, monkeypatch):
    import farabi.train.scratch as scratch_mod

    data_path = _synthetic_bytes(tmp_path)
    events_path = tmp_path / "events.jsonl"
    spec = _make_cpu_spec()
    profile = load_profile(PROFILE_8GB)

    real_build_model = scratch_mod.build_model

    class _AuxWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.aux_scale = torch.nn.Parameter(torch.tensor(2.0))
            self.last_aux_loss: torch.Tensor | None = None

        def forward(self, x, state, ctx):
            y, s = self.inner(x, state, ctx)
            self.last_aux_loss = self.aux_scale.pow(2)
            return y, s

    captured_models = []

    def _wrapped_build_model(*args, **kwargs):
        m = real_build_model(*args, **kwargs)
        m.nodes["mlp_0"] = _AuxWrapper(m.nodes["mlp_0"])
        captured_models.append(m)
        return m

    monkeypatch.setattr(scratch_mod, "build_model", _wrapped_build_model)

    cfg = ScratchConfig(
        seq_len=16,
        batch_size=4,
        max_steps=2,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device="cpu",
        aux_loss_weight=0.25,
    )
    res = train_graph_scratch(spec, cfg, profile=profile, events_path=events_path)

    assert isinstance(res.kernel_backends, dict)
    assert "causal_conv1d" in res.kernel_backends
    assert "flash_linear_attention" in res.kernel_backends

    # aux_scale is only connected to last_aux_loss; descent moves it below 2.0.
    assert captured_models[0].nodes["mlp_0"].aux_scale.item() < 2.0

    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    step_events = [ev for ev in events if ev["type"] == "step_metrics"]
    assert len(step_events) == 2
    assert step_events[0]["payload"]["aux_loss"] == pytest.approx(4.0, rel=1e-4)


def test_train_inner_preserves_bare_cuda_device_for_preflight(tmp_path: Path, monkeypatch) -> None:
    from contextlib import nullcontext

    import farabi.train.scratch as scratch_mod

    data_path = _synthetic_bytes(tmp_path)
    spec = _make_cpu_spec(precision="fp32", placement="cuda:0")
    profile = load_profile(PROFILE_8GB)
    cfg = ScratchConfig(
        seq_len=16,
        batch_size=2,
        max_steps=0,
        max_minutes=1.0,
        seed=0,
        data_path=data_path,
        device="cuda",
    )

    seen: dict[str, object] = {}

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def count_params(self) -> dict[str, int]:
            return {"distinct": 1, "active_per_token": 1}

    def _fake_preflight(model, sample_tokens, *, device, train_len, val_len):
        del model, sample_tokens, train_len, val_len
        seen["device"] = device
        return {"ok": True, "loss": 1.0, "finite_grads": True}

    monkeypatch.setattr(scratch_mod, "build_model", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(scratch_mod, "run_preflight_smoke", _fake_preflight)
    monkeypatch.setattr(scratch_mod, "gpu_slot", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(scratch_mod, "_val_loss", lambda *a, **kw: 1.0)
    monkeypatch.setattr(scratch_mod.torch.cuda, "synchronize", lambda: None)

    scratch_mod._train_inner(spec, cfg, profile=profile, emitter=None)
    assert seen["device"] == "cuda"
