"""Command-line entry point. Subcommands are registered by the modules that own them."""

import argparse
import json
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="farabi", description="Farabi micro-lab")
    sub = parser.add_subparsers(dest="command")
    _add_eval(sub)
    _add_graph(sub)
    _add_plugins(sub)
    _add_bench(sub)
    _add_leaderboard(sub)
    from farabi.micro.train import register_cli

    register_cli(sub)
    return parser


def _add_eval(sub) -> None:
    p = sub.add_parser("eval", help="score one model on the evaluation suites")
    p.add_argument("--model", required=True, help="Hugging Face model id")
    p.add_argument("--precision", required=True, choices=["bf16", "8bit", "4bit"])
    p.add_argument("--decoding", default="greedy", choices=["greedy", "sample"],
                   help="greedy repeats exactly (default); sample uses the model's own settings, seeded")
    p.add_argument("--thinking", action="store_true", help="let the model think before it answers (off by default)")
    p.add_argument("--parser-mode", default="strict-v1", choices=["strict-v1", "xml-pylit-v1"],
                   help="tool-call parser mode stamped into provenance (default: strict-v1)")
    p.add_argument("--norm-mode", default="bfcl-loose", choices=["bfcl-loose", "strict"],
                   help="tool-call argument normalization mode (default: bfcl-loose)")
    p.add_argument("--limit", type=int, help="score only the first N items of each suite (a fixed random sample)")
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
                args.model, args.precision, args.decoding, args.thinking, parser_mode=args.parser_mode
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
