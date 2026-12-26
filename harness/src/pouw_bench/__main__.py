"""Command-line entry point for the Pearl PoUW cost harness."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .report import validate_run, write_report
from .runner import DEFAULT_SHAPES_PATH, ROOT, run_experiment
from .timing import gpu_identity

DEFAULT_CONFIG_PATH = ROOT / "harness" / "configs" / "experiment.json"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pouw_bench")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run the configured benchmark sweep")
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH
    )
    run_parser.add_argument("--shapes", type=Path, default=None)
    run_parser.add_argument("--resume", action="store_true")

    report_parser = sub.add_parser("report", help="write summary.csv and summary.md")
    report_parser.add_argument("--run", required=True, type=Path)

    validate_parser = sub.add_parser("validate", help="validate a run directory")
    validate_parser.add_argument("--run", required=True, type=Path)
    return parser


def _preflight_gpu() -> dict:
    identity = gpu_identity()
    name = identity.get("name") if isinstance(identity, dict) else None
    if not isinstance(name, str) or "H100 NVL" not in name:
        raise RuntimeError(f"run requires an NVIDIA H100 NVL, got GPU identity {name!r}")
    processes = identity.get("compute_processes")
    if processes is None:
        processes = []
    if not isinstance(processes, list):
        raise RuntimeError("could not determine current GPU compute processes")
    own_pids = {os.getpid(), os.getppid()}
    others = [
        process
        for process in processes
        if not (isinstance(process, dict) and process.get("pid") in own_pids)
    ]
    if others:
        raise RuntimeError(
            "another compute process is using the GPU; aborting before timing: "
            f"{others}"
        )
    return identity


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            _preflight_gpu()
            kwargs = {"resume": bool(args.resume)}
            if args.shapes is not None:
                kwargs["shapes_path"] = args.shapes
            run_experiment(args.config, args.out, **kwargs)
            return 0
        if args.command == "report":
            csv_path, md_path = write_report(args.run)
            print(f"wrote {csv_path}")
            print(f"wrote {md_path}")
            return 0
        if args.command == "validate":
            issues = validate_run(args.run)
            if issues:
                for issue in issues:
                    print(f"INVALID: {issue}")
                return 1
            print("VALID")
            return 0
    except Exception as exc:  # keep CLI failures concise and non-accepted
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
