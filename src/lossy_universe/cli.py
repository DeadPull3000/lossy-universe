import argparse
import json
from pathlib import Path
import sys

from .artifacts import StagePaused
from .config import CONDITIONS, load
from .pipeline import FrozenRun, Study, smoke


def parser():
    cli = argparse.ArgumentParser(prog="python -m lossy_universe", description="Paired galaxy compression benchmark")
    commands = cli.add_subparsers(dest="command", required=True)
    run = commands.add_parser("smoke", help="Run the entire pipeline on generated CPU fixtures")
    run.add_argument("--config", default="configs/smoke.yaml", type=Path)
    run.add_argument("--output-root", default="artifacts/smoke", type=Path)
    for name in ("audit", "split", "pilot-codec", "train", "rehearse", "freeze"):
        run = commands.add_parser(name)
        run.add_argument("--config", required=True, type=Path)
        run.add_argument("--study", default="artifacts/development", type=Path)
        if name == "audit":
            run.add_argument("--data", required=True, type=Path)
            run.add_argument("--decisions", type=Path)
        elif name == "split":
            run.add_argument("--audit", type=Path)
        elif name in ("pilot-codec", "train", "rehearse"):
            run.add_argument("--split", type=Path)
        if name == "train":
            run.add_argument("--seed", type=int, required=True)
            budget = run.add_mutually_exclusive_group()
            budget.add_argument("--preflight-only", action="store_true")
            budget.add_argument("--through-epoch", type=int, metavar="EPOCH",
                                help="Save the validated checkpoint at this epoch boundary")
    for name in ("encode", "score", "evaluate", "benchmark", "report"):
        run = commands.add_parser(name)
        run.add_argument("--protocol", type=Path, required=name != "benchmark")
        if name in ("encode", "score"):
            run.add_argument("--condition", required=True, choices=CONDITIONS)
            run.add_argument("--resume", action="store_true", help="Verify and reuse a matching committed partition")
        if name == "score":
            run.add_argument("--seed", type=int, required=True)
        if name == "evaluate":
            run.add_argument("--check-only", action="store_true")
            run.add_argument("--labels", type=Path)
        if name == "benchmark":
            run.add_argument("--config", type=Path)
            run.add_argument("--study", default="artifacts/development", type=Path)
            run.add_argument("--split", type=Path)
            run.add_argument("--profile", choices=("codec",))
        if name == "report":
            run.add_argument("--verify-case", type=int, metavar="INDEX")
    return cli


def _expected_index(path, study, name):
    if path and path.resolve() != (study.root / "index" / f"{name}.json"):
        raise ValueError(f"--{name} must reference the {name} index in --study")


def dispatch(args):
    command = args.command
    if command == "smoke":
        return smoke(load(args.config), args.output_root)
    if protocol := getattr(args, "protocol", None):
        run = FrozenRun(protocol)
        if command == "encode":
            return run.encode(args.condition)
        if command == "score":
            return run.score_partition(args.condition, args.seed)
        if command == "evaluate":
            if args.labels and args.labels.resolve() != run.directory / "pool.parquet":
                raise ValueError("--labels must reference the frozen custody pool")
            return run.evaluate(args.check_only)
        if command == "benchmark":
            return run.benchmark()
        if args.verify_case is not None:
            return run.verify_case(args.verify_case)
        return run.report()

    if not args.config:
        raise ValueError("A development benchmark requires --config and --profile codec")
    config = load(args.config)
    study = Study(args.study, "synthetic" if config.profile == "synthetic" else "development")
    if command == "audit":
        return study.audit(config, args.data, args.decisions)
    if command == "split":
        _expected_index(args.audit, study, "audit")
        return study.split(config)
    _expected_index(getattr(args, "split", None), study, "split")
    if command == "pilot-codec":
        return study.pilot(config)
    if command == "train":
        if args.seed < 0:
            raise ValueError("--seed must be nonnegative")
        return study.train(config, args.seed, args.preflight_only, through_epoch=args.through_epoch)
    if command == "rehearse":
        return study.rehearse(config)
    if command == "freeze":
        return study.freeze(config) / "protocol.json"
    if args.profile != "codec":
        raise ValueError("Development benchmark requires --profile codec")
    return study.development_benchmark(config)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
    except StagePaused as pause:
        result = {"status": "paused", "receipt": str(pause.receipt)} | pause.progress
    except (OSError, KeyError, ValueError, RuntimeError, TypeError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True) if isinstance(result, dict) else result)
    return 0
