"""
analyze_results.py
==================
Post-hoc analysis and figure generation.

Loads all saved run results from results/raw/, computes summary statistics,
and generates every figure used in the report.

Optionally performs Kruskal-Wallis + Dunn post-hoc tests to assess whether
differences in test MSE between strategies are statistically significant.

Usage
-----
  python analyze_results.py
  python analyze_results.py --no-stats     # skip significance tests
"""

import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import config
from src.experiment    import load_condition, load_ablation
from src.visualization import generate_all_figures, compute_summary_table


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def run_significance_tests(all_results: dict) -> None:
    """
    Kruskal-Wallis H-test across strategies for each benchmark.
    If significant (p < 0.05), reports pairwise Wilcoxon rank-sum p-values.
    """
    try:
        from scipy import stats
        from itertools import combinations
    except ImportError:
        print("  scipy not available; skipping statistical tests.")
        return

    print("\n=== Statistical Significance Tests ===")
    for bname, bench_data in all_results.items():
        print(f"\n  Benchmark: {bname}")
        groups = {}
        for strategy, runs in bench_data.items():
            if not runs:
                continue
            vals = [r["best_mse_test"] for r in runs if np.isfinite(r["best_mse_test"])]
            if vals:
                groups[strategy] = vals

        if len(groups) < 2:
            print("    Not enough groups for testing.")
            continue

        # Kruskal-Wallis
        h_stat, p_val = stats.kruskal(*groups.values())
        print(f"    Kruskal-Wallis H = {h_stat:.3f},  p = {p_val:.4f}")

        if p_val < 0.05:
            print("    Pairwise Wilcoxon rank-sum tests (best_mse_test):")
            for (s1, v1), (s2, v2) in combinations(groups.items(), 2):
                _, p_pair = stats.mannwhitneyu(v1, v2, alternative="two-sided")
                sig = "**" if p_pair < 0.01 else ("*" if p_pair < 0.05 else "ns")
                print(f"      {s1:15s} vs {s2:15s}  p = {p_pair:.4f}  {sig}")
        else:
            print("    No significant difference (p >= 0.05).")

    # Ablation significance
    print("\n  Ablation (BC modes on Koza-1):")
    ablation_groups = {}
    for mode in config.BC_MODES:
        runs = load_ablation(mode)
        vals = [r["best_mse_test"] for r in runs if np.isfinite(r["best_mse_test"])]
        if vals:
            ablation_groups[mode] = vals

    if len(ablation_groups) >= 2:
        h_stat, p_val = stats.kruskal(*ablation_groups.values())
        print(f"    Kruskal-Wallis H = {h_stat:.3f},  p = {p_val:.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-stats", action="store_true",
                        help="Skip significance testing.")
    args = parser.parse_args()

    print("\n=== Loading results ===")

    # Build all_results structure
    all_results = {}
    for bname in config.BENCHMARKS:
        all_results[bname] = {}
        for strategy in config.STRATEGIES:
            runs = load_condition(strategy, bname, config.N_RUNS)
            all_results[bname][strategy] = runs
            n = len(runs)
            print(f"  {bname:8s}  {strategy:15s}  {n} run(s) loaded")

    # Build ablation results
    ablation_results = {}
    for bc_mode in config.BC_MODES:
        runs = load_ablation(bc_mode, config.N_RUNS_ABLATION)
        ablation_results[bc_mode] = runs
        print(f"  ablation  {bc_mode:12s}  {len(runs)} run(s) loaded")

    # Summary table
    print("\n=== Summary Statistics ===")
    compute_summary_table(all_results)

    # Statistical tests
    if not args.no_stats:
        run_significance_tests(all_results)

    # Figures
    generate_all_figures(all_results, ablation_results)


if __name__ == "__main__":
    main()
