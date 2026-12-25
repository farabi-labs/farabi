"""Command-line entry point. Subcommands are registered by the modules that own them."""

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    from farabi import __version__

    parser = argparse.ArgumentParser(prog="farabi", description="Farabi micro-lab")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")
    _add_export(sub)
    _add_agent(sub)
    _add_eval(sub)
    _add_graph(sub)
    _add_plugins(sub)
    _add_bench(sub)
    _add_transplant(sub)
    _add_distill(sub)
    _add_leaderboard(sub)
    from farabi.micro.train import register_cli

    register_cli(sub)
    return parser


def _add_export(sub) -> None:
    p = sub.add_parser("export", help="retarget a graph package to a hardware profile")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--precision", choices=("bf16", "fp32"))
    p.add_argument("--placement")
    p.add_argument("--copy-tokenizer-from")
    p.add_argument("--local-files-only", action="store_true")
    p.set_defaults(func=_export)


def _export(args) -> int:
    from tempfile import TemporaryDirectory

    from farabi.adapters import export_graph_package
    from farabi.profiles import load_profile

    profile = load_profile(args.profile)
    with TemporaryDirectory() as tmp:
        assets = []
        if args.copy_tokenizer_from:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                args.copy_tokenizer_from, local_files_only=args.local_files_only
            )
            tokenizer.save_pretrained(tmp)
            assets = list(Path(tmp).iterdir())
        out = export_graph_package(args.package, out_dir=args.out, target_profile=profile,
                                   precision=args.precision, placement=args.placement,
                                   extra_files=assets)
    print(json.dumps({"package": str(out), "target_profile": profile.id}))
    return 0


def _add_agent(sub) -> None:
    p = sub.add_parser("agent", help="run a local tool-use agent")
    run = p.add_subparsers(required=True).add_parser("run")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Hugging Face model id")
    source.add_argument("--package", type=Path, help="graph package containing tokenizer.json")
    run.add_argument("--precision", choices=("bf16", "8bit", "4bit"))
    run.add_argument("--profile", type=Path, help="hardware profile override for this run")
    run.add_argument("--prompt", required=True)
    run.add_argument("--sandbox", choices=("stdlib", "ml"), default="stdlib")
    run.add_argument("--max-steps", type=int, default=12)
    run.add_argument("--events", type=Path)
    run.add_argument("--local-files-only", action="store_true")
    run.set_defaults(func=_agent_run)


def _agent_run(args) -> int:
    from dataclasses import asdict
    from tempfile import TemporaryDirectory

    from farabi.agent.loop import AgentConfig, run_agent
    from farabi.eval.ml_workflow.sandbox import MLSandbox
    from farabi.eval.sandbox.tools import Sandbox
    from farabi.gpu.meter import VramMeter
    from farabi.gpu.queue import gpu_slot
    from farabi.profiles import load_profile

    if bool(args.model) != bool(args.precision):
        raise ValueError("--precision is required with --model and defined by the graph with --package")
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    profile_path = args.profile
    if args.package and profile_path is None:
        from farabi.core.graph import load_graph_spec

        target = load_graph_spec(args.package / "graph.yaml").target_profile
        bundled = args.package / "profile.yaml"
        if bundled.is_file():
            profile_path = bundled
        elif target != "8gb-laptop":
            raise ValueError("Package lacks profile.yaml. Supply --profile for this target.")
    profile = load_profile(profile_path or Path(__file__).parent / "profiles/builtins/8gb-laptop.yaml")
    if args.package and args.profile is None and profile.id != target:
        raise ValueError("Package profile disagrees with graph target")
    with TemporaryDirectory() as tmp, gpu_slot("agent run"):
        sandbox = (MLSandbox if args.sandbox == "ml" else Sandbox)(Path(tmp))
        with VramMeter() as meter:
            if args.package:
                from transformers import TokenizersBackend
                from farabi.eval.formats import detect_format

                from farabi.adapters import load_graph_package
                from farabi.agent.graph_gen import GraphGenerator

                tokenizer = TokenizersBackend.from_pretrained(str(args.package.resolve()), local_files_only=True)
                template = tokenizer.get_chat_template(tools=sandbox.schemas()) if tokenizer.chat_template else None

                def render(messages, tools):
                    return tokenizer.apply_chat_template(
                        messages, tools=tools, tokenize=False, add_generation_prompt=True,
                        enable_thinking=False, chat_template=template,
                    )

                graph = load_graph_package(args.package, profile=profile, mode="decode")
                uses_cuda = any(p.is_cuda for p in graph.parameters()) or any(
                    b.is_cuda for b in graph.buffers()
                )
                gen = GraphGenerator(
                    graph, encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
                    decode=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                    render_prompt=render if template else None, parser_fmt=detect_format(template),
                    name=graph.spec.id, eos_token_id=tokenizer.eos_token_id,
                    max_seq_len=profile.target_context,
                )
            else:
                from farabi.models.hf import HFGenerator

                uses_cuda = True  # HFGenerator loads its model with device_map="cuda".
                gen = HFGenerator(args.model, args.precision, local_files_only=args.local_files_only)
            result = run_agent(gen, sandbox, args.prompt, cfg=AgentConfig(max_steps=args.max_steps),
                               events_path=args.events)
        peak = meter.peak_mib if uses_cuda else 0.0
        idle = meter.idle_context_mib if uses_cuda else 0.0
        idle_source = meter.idle_context_source if uses_cuda else "cpu-only"
        if idle_source == "unavailable":
            idle = profile.idle_context_mib
            idle_source = "hardware-profile"
        total = peak + idle
        print(json.dumps({**asdict(result), "peak_vram_mib": peak, "idle_context_source": idle_source,
                          "idle_context_mib": idle, "total_estimated_mib": total}))
        if total > profile.vram_budget_mib:
            print(f"Agent exceeded VRAM budget of {profile.vram_budget_mib} MiB", file=sys.stderr)
            return 1
    return int(result.final_answer is None)


def _add_eval(sub) -> None:
    p = sub.add_parser("eval", help="score one model on the evaluation suites")
    p.add_argument("--model", required=True, help="Hugging Face model id")
    p.add_argument("--precision", required=True, choices=["bf16", "8bit", "4bit"])
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--decoding", default="greedy", choices=["greedy", "sample"],
                   help="greedy repeats exactly (default); sample uses the model's own settings, seeded")
    p.add_argument("--thinking", action="store_true", help="let the model think before it answers (off by default)")
    p.add_argument("--parser-mode", default="strict-v1", choices=["strict-v1", "xml-pylit-v1"],
                   help="tool-call parser mode stamped into provenance (default: strict-v1)")
    p.add_argument("--norm-mode", default="bfcl-loose", choices=["bfcl-loose", "strict"],
                   help="tool-call argument normalization mode (default: bfcl-loose)")
    p.add_argument("--limit", type=int, help="score the first N entries per suite in dataset or task/seed order")
    p.add_argument("--suites", default="toolcall,sandbox,reasoning", help="comma-separated suites")
    p.add_argument("--split", default="dev", choices=["dev", "heldout"])
    p.add_argument("--final", action="store_true", help="required for the held-out split; the run is logged")
    p.add_argument("--card", type=Path, help="experiments/<id>/card.yaml; the measured result (or a load failure) is recorded on it")
    p.add_argument("--data-dir", type=Path, default=Path("data/eval"),
                   help="holds toolcall.jsonl, reasoning.jsonl and sandbox.json (default: data/eval)")
    p.add_argument("--out", type=Path, help="write the full report with per-item scores to this JSON file;"
                   " needed to compare two runs with the paired bootstrap")
    p.set_defaults(func=_eval)


def _eval(args) -> int:
    from farabi.eval.run import HeldOutRefused, run_eval, save_report
    from farabi.models.hf import HFGenerator

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    try:
        report = run_eval(
            lambda: HFGenerator(
                args.model, args.precision, args.decoding, args.thinking, parser_mode=args.parser_mode,
                local_files_only=args.local_files_only
            ),
            suites,
            args.split,
            args.final,
            args.card,
            args.data_dir,
            args.limit,
            parser_mode=args.parser_mode,
            norm_mode=args.norm_mode,
        )
    except HeldOutRefused as e:
        print(f"farabi eval: {e}", file=sys.stderr)
        return 2
    label = f"{args.model}@{args.precision}" + ("+sample" if args.decoding == "sample" else "") + (
        "+think" if args.thinking else "")
    if args.out is not None:
        save_report(report, label, args.split, args.out)
    print(json.dumps({
        "model": label,
        "split": args.split,
        "status": report.status,
        "notes": report.notes,
        "suites": {s: {"n": len(v), "mean": round(report.means[s], 4)} for s, v in report.scores.items()},
        "peak_vram_mib": round(report.peak_vram_mib, 1),
        "tokens_per_s": round(report.tokens_per_s, 1),
        "gpu_hours": round(report.gpu_hours, 4),
    }, indent=2))
    return 0 if report.status == "ok" else 1


def _add_graph(sub) -> None:
    p = sub.add_parser("graph", help="validate and inspect GraphSpec YAML configurations")
    graph_sub = p.add_subparsers(dest="graph_command", required=True)
    pv = graph_sub.add_parser("validate", help="validate a GraphSpec against a HardwareProfile")
    pv.add_argument("--graph", type=Path, required=True, help="path to GraphSpec YAML file")
    pv.add_argument("--profile", type=Path, required=True, help="path to HardwareProfile YAML file")
    pv.add_argument("--mode", default="eval", choices=["train", "eval", "decode"],
                    help="execution mode to validate (default: eval)")
    pv.set_defaults(func=_graph_validate)


def _graph_validate(args) -> int:
    from farabi.core.graph import load_graph_spec, validate_graph_with_estimate
    from farabi.plugins import register_builtin_plugins
    from farabi.profiles import load_profile

    register_builtin_plugins()
    try:
        spec = load_graph_spec(args.graph)
        profile = load_profile(args.profile)
    except Exception as exc:
        print(json.dumps({"valid": False, "errors": [f"{type(exc).__name__}: {exc}"]}, indent=2))
        return 1

    errors, est = validate_graph_with_estimate(spec, profile, mode=args.mode)
    estimate_dict = None
    if est is not None:
        estimate_dict = {
            "weights_mib": est.weights_mib,
            "state_mib": est.state_mib,
            "transient_mib": est.transient_mib,
            "idle_context_mib": est.idle_context_mib,
            "total_estimated_mib": est.total_estimated_mib,
            "fits": est.fits,
            "breakdown": est.breakdown,
        }

    payload = {
        "valid": not errors,
        "graph": spec.id,
        "profile": profile.id,
        "mode": args.mode,
        "estimate": estimate_dict,
        "errors": errors,
    }
    print(json.dumps(payload, indent=2))
    return 0 if not errors else 1


def _add_plugins(sub) -> None:
    p = sub.add_parser("plugins", help="inspect registered core plugins")
    plugins_sub = p.add_subparsers(dest="plugins_command", required=True)
    pl = plugins_sub.add_parser("list", help="list registered plugins as JSON")
    pl.set_defaults(func=_plugins_list)


def _plugins_list(args) -> int:
    del args
    from farabi.core.registry import REGISTRY
    from farabi.plugins import register_builtin_plugins

    register_builtin_plugins()
    print(json.dumps(REGISTRY.describe(), indent=2))
    return 0


def _add_bench(sub) -> None:
    p = sub.add_parser("bench", help="run equal-budget architecture benchmarks")
    bench_sub = p.add_subparsers(dest="bench_command", required=True)
    ps = bench_sub.add_parser(
        "scratch", help="train and compare multiple GraphSpec configs from scratch"
    )
    ps.add_argument(
        "--graphs",
        required=True,
        help="comma-separated list of GraphSpec YAML paths",
    )
    ps.add_argument(
        "--profile",
        type=Path,
        required=True,
        help="path to HardwareProfile YAML file",
    )
    ps.add_argument(
        "--data",
        type=Path,
        required=True,
        help="corpus file read as raw bytes",
    )
    ps.add_argument("--steps", type=int, required=True, help="max training steps per graph")
    ps.add_argument(
        "--minutes", type=float, required=True, help="max monotonic minutes per graph"
    )
    ps.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        required=True,
        help="execution device (cpu or cuda)",
    )
    ps.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default=None,
        help="override precision uniformly across all nodes and align placement with --device",
    )
    ps.add_argument("--seq-len", type=int, default=128, help="sequence length (default: 128)")
    ps.add_argument("--batch-size", type=int, default=16, help="batch size (default: 16)")
    ps.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    ps.add_argument(
        "--card-dir",
        type=Path,
        default=None,
        help="optional directory containing <graph_id>/card.yaml pre-registered cards",
    )
    ps.add_argument(
        "--out",
        type=Path,
        default=None,
        help="optional path to write JSON comparison report",
    )
    ps.set_defaults(func=_bench_scratch)


def _bench_scratch(args) -> int:
    from farabi.bench.scratch_compare import compare_scratch_graphs
    from farabi.profiles import load_profile

    graph_paths = [Path(item.strip()) for item in args.graphs.split(",") if item.strip()]
    if not graph_paths:
        print("farabi bench scratch: --graphs must list at least one YAML path", file=sys.stderr)
        return 2

    profile = load_profile(args.profile)
    rows = compare_scratch_graphs(
        graph_paths,
        profile=profile,
        data_path=args.data,
        max_steps=args.steps,
        max_minutes=args.minutes,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        card_dir=args.card_dir,
        out_path=args.out,
    )
    print(json.dumps(rows, indent=2))
    return 0


_PARITY_PROMPTS: tuple[str, ...] = (
    "The quick brown fox jumps over the lazy dog.",
    "def fibonacci(n: int) -> int:\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "Explain why RMSNorm computes variance in float32 before casting back to bfloat16.",
    "SELECT id, name FROM models WHERE vram_mib <= 7500 ORDER BY score DESC LIMIT 5;",
    "In 1905, Albert Einstein published papers on the photoelectric effect and special relativity.",
    "Write a concise checklist for validating a machine learning train/validation split.",
    "The sum of angles in a Euclidean triangle is 180 degrees.",
    "import json\nfrom pathlib import Path\n\ndef load_cfg(p: Path) -> dict:\n    return json.loads(p.read_text())",
)


def _add_transplant(sub) -> None:
    p = sub.add_parser(
        "transplant",
        help="export a Llama/Qwen2 HF donor checkpoint into a Farabi graph package",
    )
    p.add_argument("--model", required=True, help="Hugging Face model id or local path")
    p.add_argument("--profile", type=Path, required=True, help="path to HardwareProfile YAML file")
    p.add_argument(
        "--precision",
        required=True,
        choices=["bf16", "fp32"],
        help="export weight precision",
    )
    p.add_argument("--placement", required=True, help="node placement (e.g. cuda:0, cpu)")
    p.add_argument("--out", type=Path, required=True, help="output package directory")
    p.add_argument("--license", default=None, help="optional explicit license string")
    p.add_argument(
        "--verify-parity",
        action="store_true",
        help="verify HF-vs-ModularModel full and incremental-decode logit parity",
    )
    p.add_argument(
        "--local-files-only",
        action="store_true",
        help="forbid network downloads when loading donor files",
    )
    p.add_argument(
        "--prompt-count",
        type=int,
        default=4,
        help="number of deterministic prompts for --verify-parity (default: 4)",
    )
    p.set_defaults(func=_transplant)


def _transplant(args) -> int:
    from dataclasses import asdict
    import gc

    from farabi.adapters import transplant_hf_model
    from farabi.core.graph import load_graph_spec, validate_graph_with_estimate
    from farabi.plugins import register_builtin_plugins
    from farabi.profiles import load_profile

    if args.verify_parity and (
        isinstance(args.prompt_count, bool)
        or not (1 <= args.prompt_count <= len(_PARITY_PROMPTS))
    ):
        print(
            f"farabi transplant: --prompt-count must be in [1, {len(_PARITY_PROMPTS)}], "
            f"got {args.prompt_count!r}",
            file=sys.stderr,
        )
        return 2

    register_builtin_plugins()
    profile = load_profile(args.profile)
    pkg_dir = transplant_hf_model(
        args.model,
        out_dir=args.out,
        profile=profile,
        precision=args.precision,
        placement=args.placement,
        license=args.license,
        local_files_only=args.local_files_only,
    )

    spec = load_graph_spec(pkg_dir / "graph.yaml")
    errors, est = validate_graph_with_estimate(spec, profile, mode="eval")
    provenance_path = pkg_dir / "provenance.json"
    provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance_path.is_file()
        else None
    )

    estimate_dict = None
    if est is not None:
        estimate_dict = {
            "weights_mib": est.weights_mib,
            "state_mib": est.state_mib,
            "transient_mib": est.transient_mib,
            "idle_context_mib": est.idle_context_mib,
            "total_estimated_mib": est.total_estimated_mib,
            "fits": est.fits,
        }

    payload: dict[str, object] = {
        "package_dir": str(pkg_dir),
        "valid": not errors,
        "errors": errors,
        "estimate": estimate_dict,
        "provenance": provenance,
    }

    if not args.verify_parity:
        print(json.dumps(payload, indent=2))
        return 0 if not errors else 1

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from farabi.adapters import load_graph_package, verify_logit_parity
    from farabi.gpu.meter import VramMeter
    from farabi.gpu.queue import gpu_slot

    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    target_device = torch.device(args.placement)
    on_cuda = target_device.type == "cuda"

    if on_cuda and est is not None:
        dual_estimated_mib = 2.0 * est.weights_mib + profile.idle_context_mib
        if dual_estimated_mib > profile.vram_budget_mib:
            err = (
                f"Dual-model parity verification requires ~{dual_estimated_mib:.1f} MiB "
                f"(2x weights {2.0 * est.weights_mib:.1f} + idle {profile.idle_context_mib:.1f}), "
                f"exceeding profile {profile.id!r} budget {profile.vram_budget_mib} MiB; "
                "re-run --verify-parity with --placement cpu or a larger profile"
            )
            errors = [*errors, err]
            payload["valid"] = False
            payload["errors"] = errors
            payload["dual_model_estimated_mib"] = dual_estimated_mib
            print(json.dumps(payload, indent=2))
            return 1

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    token_batches = []
    for i in range(args.prompt_count):
        prompt = _PARITY_PROMPTS[i]
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        if len(ids) < 2:
            raise ValueError(f"Parity prompt {i} tokenized to fewer than 2 tokens: {ids!r}")
        token_batches.append(torch.tensor([ids], dtype=torch.long))

    def _run_parity():
        meter = VramMeter()
        hf_model = None
        modular_model = None
        try:
            with meter:
                modular_model = load_graph_package(pkg_dir, profile=profile, mode="eval")
                # Disable Hub kernels so transformers>=5.25 preserves PyTorch parity and offline behavior.
                hf_model = AutoModelForCausalLM.from_pretrained(
                    args.model,
                    dtype=torch_dtype,
                    local_files_only=args.local_files_only,
                    use_kernels=False,
                ).to(target_device)
                hf_model.eval()
                report = verify_logit_parity(
                    hf_model,
                    modular_model,
                    token_batches,
                    dtype=args.precision,
                    check_decode=True,
                )
        finally:
            del hf_model
            del modular_model
            gc.collect()
            if on_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()
        return report, meter

    if on_cuda:
        with gpu_slot(f"parity:{spec.id}"):
            report, meter = _run_parity()
    else:
        report, meter = _run_parity()

    payload["parity"] = asdict(report)
    peak_vram_mib = meter.peak_mib if on_cuda else 0.0
    idle_context_mib = meter.idle_context_mib if on_cuda else 0.0
    total_estimated_mib = meter.total_estimated_mib if on_cuda else 0.0
    effective_total_mib = (
        peak_vram_mib + (idle_context_mib if idle_context_mib > 0 else profile.idle_context_mib)
        if on_cuda
        else 0.0
    )
    vram_budget_ok = (not on_cuda) or (effective_total_mib <= profile.vram_budget_mib)
    if not vram_budget_ok:
        errors = [
            *errors,
            f"Dual-model parity verification peak VRAM {effective_total_mib:.1f} MiB "
            f"(peak {peak_vram_mib:.1f} + idle {effective_total_mib - peak_vram_mib:.1f}) "
            f"exceeded profile {profile.id!r} budget {profile.vram_budget_mib} MiB",
        ]
        payload["valid"] = False
        payload["errors"] = errors

    parity_ok = bool(not errors and report.passed and vram_budget_ok)
    if provenance is not None:
        provenance["parity_passed"] = parity_ok
        provenance["parity"] = asdict(report)
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        payload["provenance"] = provenance

    payload["peak_vram_mib"] = peak_vram_mib
    payload["idle_context_mib"] = idle_context_mib
    payload["total_estimated_mib"] = total_estimated_mib
    print(json.dumps(payload, indent=2))
    return 0 if parity_ok else 1


def _chunk_token_stream(tokens, seq_len: int, batch_size: int) -> list:
    import torch

    n_windows = len(tokens) // seq_len
    if n_windows < 1:
        return []
    rows = tokens[: n_windows * seq_len].view(n_windows, seq_len)
    return [rows[i : i + batch_size] for i in range(0, n_windows, batch_size)]


def _add_distill(sub) -> None:
    p = sub.add_parser("distill", help="offline activation-cached distillation commands")
    distill_sub = p.add_subparsers(dest="distill_command", required=True)
    pn = distill_sub.add_parser(
        "node",
        help="cache donor node activations and distill a replacement plugin offline",
    )
    pn.add_argument("--package", type=Path, required=True, help="exported graph package directory")
    pn.add_argument("--profile", type=Path, required=True, help="path to HardwareProfile YAML file")
    pn.add_argument("--node", required=True, help="node id in the donor graph to distill")
    pn.add_argument("--plugin", required=True, help="replacement plugin name")
    pn.add_argument("--kind", required=True, help="replacement plugin kind")
    pn.add_argument(
        "--plugin-config",
        required=True,
        help="JSON object string specifying replacement plugin config",
    )
    pn.add_argument("--data", type=Path, required=True, help="text corpus file")
    pn.add_argument("--steps", type=int, required=True, help="max distillation steps")
    pn.add_argument("--seq-len", type=int, required=True, help="sequence length per sample")
    pn.add_argument("--batch-size", type=int, required=True, help="batch size")
    pn.add_argument("--device", required=True, help="student training device (cpu, cuda, cuda:0)")
    pn.add_argument("--cache-dir", type=Path, required=True, help="activation cache directory")
    pn.add_argument("--out", type=Path, required=True, help="output .safetensors weights path")
    pn.add_argument("--events", type=Path, default=None, help="optional JSONL events path")
    pn.add_argument("--lr", type=float, default=1e-3, help="learning rate (default: 1e-3)")
    pn.add_argument(
        "--cosine-weight",
        type=float,
        default=0.1,
        help="weight for (1 - cosine_similarity) loss term (default: 0.1)",
    )
    pn.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    pn.add_argument(
        "--max-minutes",
        type=float,
        default=10.0,
        help="max monotonic training minutes (default: 10.0)",
    )
    pn.add_argument(
        "--cache-dtype",
        choices=["fp32", "bf16", "fp16"],
        default="bf16",
        help="dtype used for CPU activation cache (default: bf16)",
    )
    pn.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="fraction of token stream reserved for validation (default: 0.1)",
    )
    pn.add_argument(
        "--tokenizer",
        default=None,
        help="optional local HF tokenizer id/path (defaults to raw UTF-8 byte IDs)",
    )
    pn.add_argument(
        "--allow-unverified",
        action="store_true",
        help="allow distilling from a package whose provenance.json lacks parity_passed: true",
    )
    pn.set_defaults(func=_distill_node)


def _distill_node(args) -> int:
    import gc
    import math

    import numpy as np
    import torch

    from farabi.adapters.package import load_graph_package
    from farabi.core.graph import load_graph_spec
    from farabi.core.registry import REGISTRY
    from farabi.gpu.queue import gpu_slot
    from farabi.plugins import register_builtin_plugins
    from farabi.profiles import load_profile
    from farabi.train.distill import (
        DistillConfig,
        cache_node_activations,
        distill_node_local,
    )

    try:
        plugin_config = json.loads(args.plugin_config)
    except json.JSONDecodeError as exc:
        print(f"farabi distill node: invalid --plugin-config JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(plugin_config, dict):
        print("farabi distill node: --plugin-config must be a JSON object", file=sys.stderr)
        return 2
    if args.steps <= 0:
        print("farabi distill node: --steps must be > 0", file=sys.stderr)
        return 2
    if not math.isfinite(args.lr) or args.lr <= 0:
        print("farabi distill node: --lr must be finite and > 0", file=sys.stderr)
        return 2
    if not math.isfinite(args.cosine_weight) or args.cosine_weight < 0:
        print("farabi distill node: --cosine-weight must be finite and >= 0", file=sys.stderr)
        return 2
    if not math.isfinite(args.max_minutes) or args.max_minutes <= 0:
        print("farabi distill node: --max-minutes must be finite and > 0", file=sys.stderr)
        return 2
    if args.seq_len < 1 or args.batch_size < 1:
        print("farabi distill node: --seq-len and --batch-size must be >= 1", file=sys.stderr)
        return 2
    if not (0.0 < args.val_fraction < 1.0):
        print("farabi distill node: --val-fraction must be in (0, 1)", file=sys.stderr)
        return 2
    try:
        torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        print(f"farabi distill node: invalid --device {args.device!r}: {exc}", file=sys.stderr)
        return 2

    register_builtin_plugins()
    try:
        REGISTRY.get(args.kind, args.plugin)
    except KeyError as exc:
        print(f"farabi distill node: {exc}", file=sys.stderr)
        return 2

    spec = load_graph_spec(args.package / "graph.yaml")
    if args.node not in spec.nodes:
        print(
            f"farabi distill node: unknown node {args.node!r}; "
            f"available nodes: {sorted(spec.nodes.keys())}",
            file=sys.stderr,
        )
        return 2

    donor_placements = [spec.encoder.placement]
    donor_placements.extend(node.placement for node in spec.nodes.values())
    donor_placements.extend(ro.placement for ro in spec.readouts.values())
    if spec.memory is not None:
        donor_placements.append(spec.memory.placement)
    try:
        donor_on_cuda = any(torch.device(p).type == "cuda" for p in donor_placements)
    except (RuntimeError, ValueError) as exc:
        print(f"farabi distill node: invalid donor placement in graph.yaml: {exc}", file=sys.stderr)
        return 2

    provenance_path = args.package / "provenance.json"
    if not args.allow_unverified and (spec.origin == "transplant" or provenance_path.is_file()):
        if not provenance_path.is_file():
            raise ValueError(
                f"Package {args.package} has origin='transplant' but is missing provenance.json; "
                "run 'farabi transplant --verify-parity' first or pass --allow-unverified"
            )
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("parity_passed") is not True:
            raise ValueError(
                f"Package {args.package} has not passed parity verification "
                f"(parity_passed={provenance.get('parity_passed')!r}); "
                "run 'farabi transplant --verify-parity' first or pass --allow-unverified"
            )

    if args.tokenizer is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        text = args.data.read_text(encoding="utf-8")
        ids = tokenizer.encode(text, add_special_tokens=False)
        tokens = torch.tensor(ids, dtype=torch.long)
    else:
        raw = np.fromfile(args.data, dtype=np.uint8)
        tokens = torch.from_numpy(raw).long()

    vocab_size = spec.encoder.config.get("vocab_size")
    if isinstance(vocab_size, int) and len(tokens) > 0:
        max_tok = int(tokens.max().item())
        if max_tok >= vocab_size:
            raise ValueError(
                f"Token ID {max_tok} exceeds package vocab_size {vocab_size}; "
                "pass --tokenizer matching the donor model"
            )

    val_len = max(int(len(tokens) * args.val_fraction), args.seq_len)
    split = len(tokens) - val_len
    if split < args.seq_len:
        raise ValueError(
            f"{args.data}: {len(tokens)} tokens is too small for seq_len {args.seq_len}"
        )

    # Strictly disjoint slices: train is [0, split), val is [split, len(tokens)).
    train_batches = _chunk_token_stream(tokens[:split], args.seq_len, args.batch_size)
    val_batches = _chunk_token_stream(tokens[split:], args.seq_len, args.batch_size)
    if not train_batches or not val_batches:
        raise ValueError("Corpus produced empty train or validation batches")

    profile = load_profile(args.profile)

    def _run_cache() -> None:
        donor = None
        try:
            donor = load_graph_package(args.package, profile=profile, mode="eval")
            cache_node_activations(
                donor,
                args.node,
                train_batches,
                val_batches,
                out_dir=args.cache_dir,
                cache_dtype=args.cache_dtype,
            )
        finally:
            del donor
            gc.collect()
            if donor_on_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if donor_on_cuda:
        with gpu_slot(f"cache:{args.node}"):
            _run_cache()
    else:
        _run_cache()

    cfg = DistillConfig(
        node_id=args.node,
        replacement_plugin=args.plugin,
        replacement_kind=args.kind,
        replacement_config=plugin_config,
        max_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        cosine_weight=args.cosine_weight,
        seed=args.seed,
        device=args.device,
        max_minutes=args.max_minutes,
    )
    result = distill_node_local(
        args.cache_dir,
        cfg,
        out_weights_path=args.out,
        profile=profile,
        events_path=args.events,
    )
    payload = {
        "node_id": result.node_id,
        "replacement_plugin": result.replacement_plugin,
        "train_loss": result.train_loss,
        "val_mse": result.val_mse,
        "val_cosine": result.val_cosine,
        "steps": result.steps,
        "wall_seconds": result.wall_seconds,
        "monotonic_seconds": result.monotonic_seconds,
        "peak_vram_mib": result.peak_vram_mib,
        "idle_context_mib": result.idle_context_mib,
        "total_estimated_mib": result.total_estimated_mib,
        "kernel_backends": result.kernel_backends,
        "weights_path": str(result.weights_path),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _add_leaderboard(sub) -> None:
    p = sub.add_parser("leaderboard", help="write LEADERBOARD.md from experiments/*/card.yaml")
    p.set_defaults(func=_leaderboard)


def _leaderboard(args) -> int:
    from farabi.cards.leaderboard import build_leaderboard

    Path("LEADERBOARD.md").write_text(build_leaderboard(Path("experiments")))
    print("wrote LEADERBOARD.md")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)
