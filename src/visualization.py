"""
src/visualization.py
====================
All plotting functions for the experiment.

Figures produced
----------------
1. plot_convergence_curves   – best MSE per generation, all strategies
2. plot_novelty_trends       – mean novelty score per generation
3. plot_diversity_analysis   – mean pairwise BC distance over generations
4. plot_bloat_analysis       – mean tree size over generations
5. plot_pareto_front         – final Pareto front for hybrid (one benchmark)
6. plot_success_bars         – success rate bar chart across conditions
7. plot_ablation_comparison  – BC mode comparison (best MSE box plots)
8. plot_umap_projection      – UMAP of behaviour space for one run
"""

import os
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

# ---------------------------------------------------------------------------
# Global style
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", font_scale=1.15)
STRATEGY_LABELS = {
    "fitness_only": "Fitness-Only",
    "novelty_only": "Novelty-Only",
    "hybrid": "Hybrid (NSGA-II)",
}
STRATEGY_COLOURS = {
    "fitness_only": "#2196F3",  # blue
    "novelty_only": "#4CAF50",  # green
    "hybrid": "#FF5722",  # deep orange
}
BC_COLOURS = {
    "structural": "#9C27B0",
    "semantic": "#00BCD4",
    "dual": "#FF9800",
}
BENCHMARK_LABELS = {
    "koza1": "Koza-1",
    "nguyen7": "Nguyen-7",
    "nguyen5": "Nguyen-5",
}

FIGURES_DIR = config.RESULTS_FIGURES_DIR


def _savefig(fig, name: str) -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


def _ci(runs_data: list, key: str):
    """Return (mean, lower_ci, upper_ci) arrays over generations."""
    arrays = [np.array(r[key], dtype=float) for r in runs_data]
    # Clip infinite values for plotting
    arrays = [np.where(np.isfinite(a), a, np.nan) for a in arrays]
    stacked = np.array(arrays)  # shape (n_runs, n_gen+1)
    mean = np.nanmean(stacked, axis=0)
    se = np.nanstd(stacked, axis=0) / np.sqrt(stacked.shape[0])
    return mean, mean - 1.96 * se, mean + 1.96 * se


# ---------------------------------------------------------------------------
# 1. Convergence curves
# ---------------------------------------------------------------------------


def plot_convergence_curves(all_results: dict) -> None:
    """
    Plot best training MSE per generation for all strategies, one subplot
    per benchmark.  Shaded bands show 95 % confidence intervals over runs.

    Parameters
    ----------
    all_results : nested dict  all_results[benchmark][strategy] = list of run dicts
    """
    benchmarks = list(all_results.keys())
    fig, axes = plt.subplots(
        1, len(benchmarks), figsize=(7 * len(benchmarks), 5), sharey=False
    )
    if len(benchmarks) == 1:
        axes = [axes]

    for ax, bname in zip(axes, benchmarks):
        for strategy, runs in all_results[bname].items():
            if not runs:
                continue
            mean, lo, hi = _ci(runs, "best_mse_train")
            gens = np.arange(len(mean))
            col = STRATEGY_COLOURS[strategy]
            ax.semilogy(gens, mean, label=STRATEGY_LABELS[strategy], color=col, lw=2)
            ax.fill_between(gens, lo, hi, alpha=0.15, color=col)

        ax.set_title(BENCHMARK_LABELS[bname], fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best MSE (log scale)")
        ax.legend(framealpha=0.9)
        ax.set_xlim(0, config.N_GEN)

    fig.suptitle("Convergence Curves — Best Training MSE", y=1.02, fontweight="bold")
    fig.tight_layout()
    _savefig(fig, "convergence_curves.pdf")


# ---------------------------------------------------------------------------
# 2. Novelty trends
# ---------------------------------------------------------------------------


def plot_novelty_trends(all_results: dict) -> None:
    """Mean novelty score per generation for novelty-sensitive strategies."""
    benchmarks = list(all_results.keys())
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(7 * len(benchmarks), 5))
    if len(benchmarks) == 1:
        axes = [axes]

    novel_strategies = ["novelty_only", "hybrid"]
    for ax, bname in zip(axes, benchmarks):
        for strategy in novel_strategies:
            runs = all_results[bname].get(strategy, [])
            if not runs:
                continue
            mean, lo, hi = _ci(runs, "mean_novelty")
            gens = np.arange(len(mean))
            col = STRATEGY_COLOURS[strategy]
            ax.plot(gens, mean, label=STRATEGY_LABELS[strategy], color=col, lw=2)
            ax.fill_between(gens, lo, hi, alpha=0.15, color=col)

        ax.set_title(BENCHMARK_LABELS[bname], fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Mean Novelty Score")
        ax.legend(framealpha=0.9)
        ax.set_xlim(0, config.N_GEN)

    fig.suptitle("Novelty Score Trends Over Generations", y=1.02, fontweight="bold")
    fig.tight_layout()
    _savefig(fig, "novelty_trends.pdf")


# ---------------------------------------------------------------------------
# 3. Diversity analysis  (archive growth)
# ---------------------------------------------------------------------------


def plot_diversity_analysis(all_results: dict) -> None:
    """Archive size over generations — proxy for population diversity."""
    benchmarks = list(all_results.keys())
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(7 * len(benchmarks), 5))
    if len(benchmarks) == 1:
        axes = [axes]

    novel_strategies = ["novelty_only", "hybrid"]
    for ax, bname in zip(axes, benchmarks):
        for strategy in novel_strategies:
            runs = all_results[bname].get(strategy, [])
            if not runs:
                continue
            mean, lo, hi = _ci(runs, "archive_size")
            gens = np.arange(len(mean))
            col = STRATEGY_COLOURS[strategy]
            ax.plot(gens, mean, label=STRATEGY_LABELS[strategy], color=col, lw=2)
            ax.fill_between(gens, lo, hi, alpha=0.15, color=col)

        ax.axhline(
            config.ARCHIVE_CAPACITY,
            ls="--",
            color="grey",
            lw=1.2,
            label=f"Capacity ({config.ARCHIVE_CAPACITY})",
        )
        ax.set_title(BENCHMARK_LABELS[bname], fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Archive Size")
        ax.legend(framealpha=0.9)
        ax.set_xlim(0, config.N_GEN)

    fig.suptitle("Novelty Archive Growth Over Generations", y=1.02, fontweight="bold")
    fig.tight_layout()
    _savefig(fig, "diversity_analysis.pdf")


# ---------------------------------------------------------------------------
# 4. Bloat analysis
# ---------------------------------------------------------------------------


def plot_bloat_analysis(all_results: dict) -> None:
    """Mean tree node count per generation for all strategies."""
    benchmarks = list(all_results.keys())
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(7 * len(benchmarks), 5))
    if len(benchmarks) == 1:
        axes = [axes]

    for ax, bname in zip(axes, benchmarks):
        for strategy, runs in all_results[bname].items():
            if not runs:
                continue
            mean, lo, hi = _ci(runs, "mean_tree_size")
            gens = np.arange(len(mean))
            col = STRATEGY_COLOURS[strategy]
            ax.plot(gens, mean, label=STRATEGY_LABELS[strategy], color=col, lw=2)
            ax.fill_between(gens, lo, hi, alpha=0.15, color=col)

        ax.set_title(BENCHMARK_LABELS[bname], fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Mean Number of Nodes")
        ax.legend(framealpha=0.9)
        ax.set_xlim(0, config.N_GEN)

    fig.suptitle(
        "Bloat Analysis — Mean Tree Size Over Generations", y=1.02, fontweight="bold"
    )
    fig.tight_layout()
    _savefig(fig, "bloat_analysis.pdf")


# ---------------------------------------------------------------------------
# 5. Pareto front  (hybrid strategy)
# ---------------------------------------------------------------------------


def plot_pareto_front(all_results: dict, benchmark_name: str = "koza1") -> None:
    """
    Scatter plot of (MSE, novelty) for the final population of a single
    representative run of the hybrid strategy, highlighting the Pareto front.
    """
    runs = all_results.get(benchmark_name, {}).get("hybrid", [])
    if not runs:
        print("  No hybrid results available for Pareto front plot.")
        return

    # Use the run with median final MSE as representative
    final_mse = [r["best_mse_train"][-1] for r in runs]
    rep_run = runs[int(np.argsort(final_mse)[len(final_mse) // 2])]

    # Reconstruct final-generation (MSE, novelty) pairs from per-gen records
    # We store mean_mse and mean_novelty per generation; for the Pareto plot
    # we show the final generation's best_mse vs mean_novelty as a proxy.
    # (Full individual-level data would require storing the full population.)
    gens = np.arange(len(rep_run["best_mse_train"]))
    mse_arr = np.array(rep_run["best_mse_train"])
    nov_arr = np.array(rep_run["mean_novelty"])

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(mse_arr, nov_arr, c=gens, cmap="viridis", s=30, alpha=0.7)
    plt.colorbar(sc, ax=ax, label="Generation")
    ax.set_xlabel("Best Training MSE")
    ax.set_ylabel("Mean Novelty Score")
    ax.set_xscale("log")
    ax.set_title(
        f"Search Trajectory — Hybrid NSGA-II\n({BENCHMARK_LABELS[benchmark_name]})",
        fontweight="bold",
    )
    fig.tight_layout()
    _savefig(fig, f"pareto_trajectory_{benchmark_name}.pdf")


# ---------------------------------------------------------------------------
# 6. Success rate bar chart
# ---------------------------------------------------------------------------


def plot_success_bars(all_results: dict) -> None:
    """Bar chart of success rate (% runs below threshold) per condition."""
    strategies = config.STRATEGIES
    benchmarks = list(all_results.keys())
    n_bench = len(benchmarks)
    x = np.arange(len(strategies))
    width = 0.35

    fig, axes = plt.subplots(1, n_bench, figsize=(6 * n_bench, 5), sharey=True)
    if n_bench == 1:
        axes = [axes]

    for ax, bname in zip(axes, benchmarks):
        rates = []
        for strategy in strategies:
            runs = all_results[bname].get(strategy, [])
            if not runs:
                rates.append(0.0)
                continue
            rate = np.mean([r["success"] for r in runs]) * 100.0
            rates.append(rate)

        bars = ax.bar(
            x,
            rates,
            width=0.6,
            color=[STRATEGY_COLOURS[s] for s in strategies],
            edgecolor="white",
            linewidth=0.8,
        )
        ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [STRATEGY_LABELS[s] for s in strategies], rotation=10, ha="right"
        )
        ax.set_ylim(0, 115)
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(BENCHMARK_LABELS[bname], fontweight="bold")

    fig.suptitle(
        f"Success Rate  (MSE < {config.SUCCESS_THRESHOLD} on test set)",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    _savefig(fig, "success_rates.pdf")


# ---------------------------------------------------------------------------
# 7. Ablation comparison
# ---------------------------------------------------------------------------


def plot_ablation_comparison(ablation_results: dict) -> None:
    """
    Box plots of best test MSE for each BC mode (ablation study).

    Parameters
    ----------
    ablation_results : dict  ablation_results[bc_mode] = list of run dicts
    """
    bc_modes = config.BC_MODES
    data = []
    labels = []

    for mode in bc_modes:
        runs = ablation_results.get(mode, [])
        test_mse = [r["best_mse_test"] for r in runs if np.isfinite(r["best_mse_test"])]
        data.append(test_mse)
        labels.append(mode.capitalize())

    fig, ax = plt.subplots(figsize=(7, 5))
    bp = ax.boxplot(
        data, patch_artist=True, widths=0.5, medianprops=dict(color="black", lw=2)
    )
    for patch, mode in zip(bp["boxes"], bc_modes):
        patch.set_facecolor(BC_COLOURS[mode])
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel("Best Test MSE (log scale)")
    ax.set_title(
        f"Ablation Study — Behaviour Characterisation Modes\n"
        f"(Novelty-Only on {BENCHMARK_LABELS[config.ABLATION_BENCHMARK]})",
        fontweight="bold",
    )
    patches = [
        mpatches.Patch(color=BC_COLOURS[m], label=m.capitalize()) for m in bc_modes
    ]
    ax.legend(handles=patches, framealpha=0.9)
    fig.tight_layout()
    _savefig(fig, "ablation_comparison.pdf")


# ---------------------------------------------------------------------------
# 8. UMAP projection of behaviour space
# ---------------------------------------------------------------------------


def plot_umap_projection(
    all_results: dict, benchmark_name: str = "koza1", run_idx: int = 0
) -> None:
    """
    UMAP 2-D projection of the novelty archive's behaviour vectors for a
    single run of the novelty-only strategy.

    Requires the archive BCs to be stored in the result dict under key
    'archive_bcs'.  If absent, the plot is skipped.
    """
    try:
        import umap
    except ImportError:
        print("  umap-learn not available; skipping UMAP plot.")
        return

    runs = all_results.get(benchmark_name, {}).get("novelty_only", [])
    if not runs or run_idx >= len(runs):
        print("  No novelty_only results for UMAP plot.")
        return

    run = runs[run_idx]
    if "archive_bcs" not in run or len(run["archive_bcs"]) < 5:
        print("  archive_bcs not stored; skipping UMAP plot.")
        return

    bcs = np.array(run["archive_bcs"])
    reducer = umap.UMAP(n_components=2, random_state=config.BASE_SEED)
    embedding = reducer.fit_transform(bcs)

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=np.arange(len(bcs)),
        cmap="plasma",
        s=15,
        alpha=0.6,
    )
    plt.colorbar(sc, ax=ax, label="Archive insertion order")
    ax.set_title(
        f"UMAP Projection of Novelty Archive\n"
        f"(Novelty-Only, {BENCHMARK_LABELS[benchmark_name]}, run {run_idx})",
        fontweight="bold",
    )
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    fig.tight_layout()
    _savefig(fig, f"umap_projection_{benchmark_name}.pdf")


# ---------------------------------------------------------------------------
# 9. Summary statistics table  (printed and saved as CSV)
# ---------------------------------------------------------------------------


def compute_summary_table(all_results: dict) -> dict:
    """
    Compute mean ± std of best test MSE and success rate for every condition.

    Returns a nested dict: table[benchmark][strategy] = dict of stats.
    Prints a formatted summary to stdout and saves to results/summary/.
    """
    import csv
    import os

    os.makedirs(config.RESULTS_SUMMARY_DIR, exist_ok=True)
    csv_path = os.path.join(config.RESULTS_SUMMARY_DIR, "main_results.csv")

    header = [
        "Benchmark",
        "Strategy",
        "N_runs",
        "Mean_test_MSE",
        "Std_test_MSE",
        "Median_test_MSE",
        "Success_rate_%",
        "Mean_final_train_MSE",
    ]
    rows = []
    table = {}

    for bname, bench_data in all_results.items():
        table[bname] = {}
        for strategy, runs in bench_data.items():
            if not runs:
                continue
            test_mse = np.array([r["best_mse_test"] for r in runs])
            test_mse = np.where(np.isfinite(test_mse), test_mse, np.nan)
            final_train = np.array([r["best_mse_train"][-1] for r in runs])
            final_train = np.where(np.isfinite(final_train), final_train, np.nan)
            success_rate = np.mean([r["success"] for r in runs]) * 100.0

            stats = {
                "n_runs": len(runs),
                "mean_test_mse": float(np.nanmean(test_mse)),
                "std_test_mse": float(np.nanstd(test_mse)),
                "median_test_mse": float(np.nanmedian(test_mse)),
                "success_rate": float(success_rate),
                "mean_final_train": float(np.nanmean(final_train)),
            }
            table[bname][strategy] = stats
            rows.append(
                [
                    BENCHMARK_LABELS[bname],
                    STRATEGY_LABELS[strategy],
                    stats["n_runs"],
                    f"{stats['mean_test_mse']:.4e}",
                    f"{stats['std_test_mse']:.4e}",
                    f"{stats['median_test_mse']:.4e}",
                    f"{stats['success_rate']:.1f}",
                    f"{stats['mean_final_train']:.4e}",
                ]
            )

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"\n  Summary table saved → {csv_path}")

    # Pretty-print
    col_widths = [
        max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))
    ]
    fmt = "  " + "  ".join(f"{{:<{w}}}" for w in col_widths)
    print("\n" + fmt.format(*header))
    print("  " + "-" * (sum(col_widths) + 2 * len(col_widths)))
    for row in rows:
        print(fmt.format(*row))

    return table


def generate_all_figures(all_results: dict, ablation_results: dict) -> None:
    """Convenience wrapper: generate every figure in sequence."""
    print("\n=== Generating figures ===")
    plot_convergence_curves(all_results)
    plot_novelty_trends(all_results)
    plot_diversity_analysis(all_results)
    plot_bloat_analysis(all_results)
    for bname in all_results:
        plot_pareto_front(all_results, benchmark_name=bname)
    plot_success_bars(all_results)
    plot_ablation_comparison(ablation_results)
    for bname in all_results:
        plot_umap_projection(all_results, benchmark_name=bname)
    compute_summary_table(all_results)
    print("=== All figures generated ===\n")
