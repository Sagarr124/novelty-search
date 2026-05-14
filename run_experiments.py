"""
run_experiments.py
==================
Main entry point.  Runs the complete experiment suite sequentially.

Experiment plan
---------------
  Main experiment (3 strategies × 2 benchmarks × 10 runs  =  60 runs)
    fitness_only  on koza1   (10 runs)
    novelty_only  on koza1   (10 runs)
    hybrid        on koza1   (10 runs)
    fitness_only  on nguyen7 (10 runs)
    novelty_only  on nguyen7 (10 runs)
    hybrid        on nguyen7 (10 runs)

  Ablation study (3 BC modes × 10 runs  =  30 runs)
    structural-only BC on koza1  (10 runs)
    semantic-only   BC on koza1  (10 runs)
    dual-layer      BC on koza1  (10 runs)

Total: 90 independent evolutionary runs.

Each completed run is saved immediately to results/raw/.
If the script is interrupted and restarted, completed runs are skipped.

Usage
-----
  python run_experiments.py               # run everything
  python run_experiments.py --force       # overwrite existing results
"""

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))
import config
from src.experiment import run_condition, run_ablation


def parse_args():
    parser = argparse.ArgumentParser(description="Run novelty-search GP experiments.")
    parser.add_argument(
        "--force", action="store_true",
        help="Re-run and overwrite already completed runs.",
    )
    parser.add_argument(
        "--strategy", type=str, default=None,
        choices=config.STRATEGIES,
        help="Run only a specific strategy (default: all).",
    )
    parser.add_argument(
        "--benchmark", type=str, default=None,
        choices=config.BENCHMARKS,
        help="Run only a specific benchmark (default: all).",
    )
    parser.add_argument(
        "--ablation-only", action="store_true",
        help="Run only the ablation study.",
    )
    parser.add_argument(
        "--no-ablation", action="store_true",
        help="Skip the ablation study.",
    )
    return parser.parse_args()


def main():
    args      = parse_args()
    force     = args.force
    t_global  = time.time()

    os.makedirs(config.RESULTS_RAW_DIR,     exist_ok=True)
    os.makedirs(config.RESULTS_FIGURES_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_SUMMARY_DIR, exist_ok=True)

    strategies = [args.strategy] if args.strategy else config.STRATEGIES
    benchmarks = [args.benchmark] if args.benchmark else config.BENCHMARKS

    # ------------------------------------------------------------------
    # Main experiment
    # ------------------------------------------------------------------
    if not args.ablation_only:
        print("\n" + "=" * 60)
        print("  MAIN EXPERIMENT")
        print("=" * 60)

        for benchmark_name in benchmarks:
            for strategy in strategies:
                print(f"\n→ {strategy}  /  {benchmark_name}")
                run_condition(
                    strategy       = strategy,
                    benchmark_name = benchmark_name,
                    n_runs         = config.N_RUNS,
                    force_rerun    = force,
                )

    # ------------------------------------------------------------------
    # Ablation study
    # ------------------------------------------------------------------
    if not args.no_ablation:
        print("\n" + "=" * 60)
        print("  ABLATION STUDY  (BC mode comparison on Koza-1)")
        print("=" * 60)

        for bc_mode in config.BC_MODES:
            print(f"\n→ BC mode: {bc_mode}")
            run_ablation(
                bc_mode     = bc_mode,
                n_runs      = config.N_RUNS_ABLATION,
                force_rerun = force,
            )

    elapsed = time.time() - t_global
    print(f"\n{'=' * 60}")
    print(f"  All experiments complete.  Total time: {elapsed / 60:.1f} min")
    print(f"  Results saved in: {config.RESULTS_RAW_DIR}/")
    print(f"{'=' * 60}")
    print("\nNext step: run  python analyze_results.py  to generate figures.\n")


if __name__ == "__main__":
    main()
