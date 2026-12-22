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
