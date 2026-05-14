"""
analyze_expressions.py
======================
Extract and format best expressions from all completed runs for the
"Best recovered expression" table in the report.

Generates a CSV with all expressions and test MSE values, suitable for
manual insertion into report.tex.

Usage
-----
  python analyze_expressions.py
"""

import os
import csv
import pickle
from collections import defaultdict

import sys
sys.path.insert(0, os.path.dirname(__file__))
import config
from src.experiment import load_condition, load_ablation


def extract_expressions():
    """
    Extract best expressions from all completed runs.
    
    Returns a nested dict:
      {benchmark_name: {strategy: [(run_idx, expression, test_mse), ...]}}
    """
    results = defaultdict(lambda: defaultdict(list))
    
    # Main experiments (fitness_only, novelty_only, hybrid on koza1, nguyen7, nguyen5)
    for benchmark in config.BENCHMARKS:
        for strategy in config.STRATEGIES:
            runs = load_condition(strategy, benchmark, n_runs=config.N_RUNS)
            for run in runs:
                run_idx = run.get("run_idx", "?")
                expr = run.get("best_expression", "N/A")
                mse_test = run.get("best_mse_test", float("nan"))
                results[benchmark][strategy].append((run_idx, expr, mse_test))
    
    return results


def format_expressions_for_latex(results):
    """
    Format extracted expressions as LaTeX-compatible output.
    
    Each expression row shows:
      - Best expression from the highest-performing run (lowest test MSE)
      - Corresponding test MSE value
    """
    output_lines = []
    
    for benchmark in sorted(results.keys()):
        strategies_data = results[benchmark]
        
        output_lines.append(f"\n% ===== {benchmark.upper()} =====")
        
        for strategy in config.STRATEGIES:
            if strategy not in strategies_data or not strategies_data[strategy]:
                output_lines.append(
                    f"% {strategy}: No completed runs"
                )
                continue
            
            runs = strategies_data[strategy]
            best_run = min(runs, key=lambda x: x[2])  # lowest test MSE
            run_idx, expr, mse_test = best_run
            
            # Clean up expression for LaTeX
            expr_clean = expr.replace("_", "\\_")  # escape underscores
            
            # Format MSE in scientific notation
            mse_str = f"{mse_test:.3e}" if mse_test < float("inf") else "N/A"
            
            output_lines.append(
                f"{benchmark:10s} & {strategy:12s} & {expr_clean:50s} & {mse_str}"
            )
    
    return "\n".join(output_lines)


def save_expression_csv(results):
    """Save all expressions to a CSV for reference."""
    csv_path = os.path.join(config.RESULTS_SUMMARY_DIR, "best_expressions.csv")
    
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Benchmark", "Strategy", "Run", "Best Expression", "Test MSE"])
        
        for benchmark in sorted(results.keys()):
            for strategy in config.STRATEGIES:
                if strategy in results[benchmark]:
                    for run_idx, expr, mse_test in sorted(results[benchmark][strategy]):
                        writer.writerow([benchmark, strategy, run_idx, expr, f"{mse_test:.6e}"])
    
    print(f"Saved expressions to {csv_path}")


def main():
    print("Extracting best expressions from all completed runs...")
    results = extract_expressions()
    
    if not results:
        print("No completed runs found. Run experiments first with: python run_experiments.py")
        return
    
    # Print summary for each benchmark and strategy
    for benchmark in sorted(results.keys()):
        print(f"\n{benchmark.upper()}:")
        for strategy in config.STRATEGIES:
            if strategy in results[benchmark] and results[benchmark][strategy]:
                runs = results[benchmark][strategy]
                best_run = min(runs, key=lambda x: x[2])
                run_idx, expr, mse_test = best_run
                print(f"  {strategy:15s} (run {run_idx}): MSE={mse_test:.4e}")
                print(f"    Expr: {expr}")
            else:
                print(f"  {strategy:15s}: No completed runs")
    
    # Save to CSV
    save_expression_csv(results)
    
    # Print LaTeX-formatted output
    print("\n" + "="*70)
    print("LaTeX-ready output for manual insertion into report.tex:")
    print("="*70)
    print(format_expressions_for_latex(results))


if __name__ == "__main__":
    main()
