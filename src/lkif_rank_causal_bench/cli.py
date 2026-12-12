"""Command line: run a config, make the report figures, or compute the report numbers."""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from lkif_rank_causal_bench.causal_algorithms.ccc import IncompleteRunError
from lkif_rank_causal_bench.config import load_run_config


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with the run, figures and numbers sub-commands."""
    parser = argparse.ArgumentParser(prog="python -m lkif_rank_causal_bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run one or more YAML configs in order")
    run.add_argument("configs", nargs="+", help="paths to configs/*.yaml")
    for name, what in (("figures", "docs/figures/*.png"), ("numbers", "docs/report_numbers.json")):
        p = sub.add_parser(name, help=f"write {what} from a results folder")
        p.add_argument("--results", default="results", help="results folder (default: results)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch a sub-command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "run":
        from lkif_rank_causal_bench.experiments import run_experiment

        for path in args.configs:
            cfg = load_run_config(path)
            t0 = time.time()
            print(f"=== {cfg.name} ({cfg.experiment}) -> {cfg.output}", flush=True)
            try:
                out = run_experiment(cfg)
            except IncompleteRunError as e:
                print(f"INCOMPLETE: {e}")
                return 0
            print(f"=== {cfg.name}: wrote {out} in {(time.time() - t0) / 60:.1f} min", flush=True)
    elif args.command == "figures":
        from lkif_rank_causal_bench.plotting.report_figures import make_all_figures

        make_all_figures(Path(args.results))
    elif args.command == "numbers":
        from lkif_rank_causal_bench.analysis.report_numbers import write_report_numbers

        print(f"wrote {write_report_numbers(Path(args.results))}")
    return 0
