"""
src/experiment.py
=================
Multi-run experiment harness with per-run checkpointing.

Functions
---------
run_condition(strategy, benchmark_name, n_runs, bc_mode)
    Run N independent replicates of one (strategy, benchmark) condition
    and save each result as a pickle file in results/raw/.

run_ablation(bc_mode, n_runs)
    Run N replicates of novelty-only on Koza-1 with a specific BC mode.

load_condition(strategy, benchmark_name, n_runs)
    Load all saved pickle files for a condition and return a list of dicts.

load_ablation(bc_mode, n_runs)
    Load all saved pickle files for an ablation condition.
"""

import os
import pickle
import time

from tqdm import tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from src.benchmarks import BENCHMARKS
from src.gp_core    import build_pset, build_toolbox
from src.strategies import run_strategy


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_filepath(strategy: str, benchmark_name: str, run_idx: int) -> str:
    return os.path.join(
        config.RESULTS_RAW_DIR,
        f"{benchmark_name}_{strategy}_run{run_idx:02d}.pkl",
    )


def _ablation_filepath(bc_mode: str, run_idx: int) -> str:
    return os.path.join(
        config.RESULTS_RAW_DIR,
        f"ablation_{bc_mode}_run{run_idx:02d}.pkl",
    )


def _save(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def _load(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------

def run_condition(
    strategy:        str,
    benchmark_name:  str,
    n_runs:          int  = config.N_RUNS,
    bc_mode:         str  = "dual",
    force_rerun:     bool = False,
) -> None:
    """
    Run *n_runs* independent replicates for one (strategy, benchmark) pair.

    Each completed run is saved immediately so that the experiment can be
    interrupted and resumed without losing work.  If the result file already
    exists and *force_rerun* is False, that run is skipped.

    Parameters
    ----------
    strategy       : 'fitness_only' | 'novelty_only' | 'hybrid'
    benchmark_name : 'koza1' | 'nguyen7'
    n_runs         : number of independent replicates
    bc_mode        : behaviour characterisation mode (novelty_only only)
    force_rerun    : if True, overwrite existing result files
    """
    benchmark = BENCHMARKS[benchmark_name]
    pset      = build_pset()
    toolbox   = build_toolbox(pset, strategy)

    desc = f"{strategy} / {benchmark_name}"
    for run_idx in tqdm(range(n_runs), desc=desc, unit="run"):
        path = _run_filepath(strategy, benchmark_name, run_idx)

        if os.path.exists(path) and not force_rerun:
            continue  # Resume from checkpoint

        seed = config.BASE_SEED + run_idx
        t0   = time.time()

        result = run_strategy(
            strategy  = strategy,
            toolbox   = toolbox,
            benchmark = benchmark,
            seed      = seed,
            bc_mode   = bc_mode,
        )
        result["elapsed_seconds"] = time.time() - t0
        result["run_idx"]         = run_idx
        result["strategy"]        = strategy
        result["benchmark"]       = benchmark_name
        result["bc_mode"]         = bc_mode

        _save(path, result)


def run_ablation(
    bc_mode:     str,
    n_runs:      int  = config.N_RUNS_ABLATION,
    force_rerun: bool = False,
) -> None:
    """
    Run *n_runs* replicates of novelty-only on Koza-1 for a given BC mode.
    """
    benchmark_name = config.ABLATION_BENCHMARK
    benchmark      = BENCHMARKS[benchmark_name]
    pset           = build_pset()
    toolbox        = build_toolbox(pset, "novelty_only")

    desc = f"ablation / {bc_mode}"
    for run_idx in tqdm(range(n_runs), desc=desc, unit="run"):
        path = _ablation_filepath(bc_mode, run_idx)

        if os.path.exists(path) and not force_rerun:
            continue

        seed   = config.BASE_SEED + run_idx
        t0     = time.time()
        result = run_strategy("novelty_only", toolbox, benchmark, seed,
                              bc_mode=bc_mode)
        result["elapsed_seconds"] = time.time() - t0
        result["run_idx"]         = run_idx
        result["bc_mode"]         = bc_mode

        _save(path, result)


# ---------------------------------------------------------------------------
# Result loaders
# ---------------------------------------------------------------------------

def load_condition(strategy: str, benchmark_name: str,
                   n_runs: int = config.N_RUNS) -> list:
    """Return a list of result dicts for a (strategy, benchmark) condition."""
    results = []
    for run_idx in range(n_runs):
        path = _run_filepath(strategy, benchmark_name, run_idx)
        if os.path.exists(path):
            results.append(_load(path))
    return results


def load_ablation(bc_mode: str,
                  n_runs: int = config.N_RUNS_ABLATION) -> list:
    """Return a list of result dicts for an ablation condition."""
    results = []
    for run_idx in range(n_runs):
        path = _ablation_filepath(bc_mode, run_idx)
        if os.path.exists(path):
            results.append(_load(path))
    return results
