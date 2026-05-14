"""
src/strategies.py
=================
Three evolutionary strategies for Novelty Search in Symbolic Regression.

Strategy 1 – fitness_only
    Standard GP with tournament selection and MSE as the sole objective.
    Uses DEAP's eaSimple algorithm.

Strategy 2 – novelty_only
    Custom loop.  No MSE signal used for selection.  Individuals are
    selected purely on novelty score (mean k-NN distance in BC space).
    MSE is computed at every generation only for analysis purposes.

Strategy 3 – hybrid  (NSGA-II)
    Custom (mu + mu) NSGA-II loop.  Two objectives:
        • Minimise MSE        (weight = -1)
        • Maximise novelty    (weight = +1)
    Selection via DEAP's selNSGA2.

All three strategies return an identical RunResult dict so that the
experiment harness and visualisation code can treat them uniformly.
"""

import copy
import os
import random
import sys

import numpy as np
from deap import algorithms, gp, tools

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config
from src.behavior import compute_behavior_matrix, evaluate_mse
from src.novelty_archive import NoveltyArchive

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _make_stats_record() -> dict:
    """Initialise a per-generation statistics dictionary."""
    return {
        "best_mse_train": [],  # best MSE seen in population this generation
        "mean_mse_train": [],  # mean MSE across population
        "mean_novelty": [],  # mean novelty score (only meaningful for NO/hybrid)
        "mean_tree_size": [],  # mean number of nodes
        "archive_size": [],  # archive size after update
        "pareto_size": [],  # Pareto-front size (hybrid only, else 0)
    }


def _record_gen(stats, pop, mse_list, novelty_list, archive_len, pareto_size=0):
    finite_mse = [m for m in mse_list if np.isfinite(m)]
    stats["best_mse_train"].append(min(finite_mse) if finite_mse else float("inf"))
    stats["mean_mse_train"].append(np.mean(finite_mse) if finite_mse else float("inf"))
    stats["mean_novelty"].append(
        float(np.mean(novelty_list)) if len(novelty_list) else 0.0
    )
    stats["mean_tree_size"].append(float(np.mean([len(ind) for ind in pop])))
    stats["archive_size"].append(archive_len)
    stats["pareto_size"].append(pareto_size)


def _best_individual_by_mse(pop, toolbox, x_train, y_train):
    """Return (individual, mse) for the individual with lowest training MSE."""
    best_ind, best_mse = None, float("inf")
    for ind in pop:
        m = evaluate_mse(ind, toolbox, x_train, y_train)
        if m < best_mse:
            best_mse = m
            best_ind = ind
    return best_ind, best_mse


def _init_archive() -> NoveltyArchive:
    return NoveltyArchive()


# ---------------------------------------------------------------------------
# Strategy 1: fitness_only
# ---------------------------------------------------------------------------


def run_fitness_only(toolbox, benchmark, seed: int) -> dict:
    """
    Standard GP with MSE fitness and tournament selection.

    Returns
    -------
    dict with keys described in _make_stats_record(), plus
    'best_mse_test', 'success', 'best_expression'.
    """
    random.seed(seed)
    np.random.seed(seed)

    stats_record = _make_stats_record()
    archive = _init_archive()  # kept for uniform interface; never updated

    pop = toolbox.population(n=config.POP_SIZE)

    # Evaluate initial population
    mse_list = [
        evaluate_mse(ind, toolbox, benchmark.x_train, benchmark.y_train) for ind in pop
    ]
    for ind, mse in zip(pop, mse_list):
        ind.fitness.values = (mse,)

    best_ever, best_mse_ever = _best_individual_by_mse(
        pop, toolbox, benchmark.x_train, benchmark.y_train
    )

    _record_gen(
        stats_record, pop, mse_list, novelty_list=np.zeros(len(pop)), archive_len=0
    )

    for gen in range(1, config.N_GEN + 1):
        # Tournament selection + variation
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        offspring = algorithms.varAnd(offspring, toolbox, config.CXPB, config.MUTPB)

        # Evaluate offspring
        mse_list = []
        for ind in offspring:
            if not ind.fitness.valid:
                m = evaluate_mse(ind, toolbox, benchmark.x_train, benchmark.y_train)
                ind.fitness.values = (m,)
            else:
                m = ind.fitness.values[0]
            mse_list.append(m)

        pop[:] = offspring

        # Track best ever
        bst, bst_m = _best_individual_by_mse(
            pop, toolbox, benchmark.x_train, benchmark.y_train
        )
        if bst_m < best_mse_ever:
            best_ever, best_mse_ever = toolbox.clone(bst), bst_m

        _record_gen(
            stats_record, pop, mse_list, novelty_list=np.zeros(len(pop)), archive_len=0
        )

    # Final evaluation on test set
    best_mse_test = evaluate_mse(best_ever, toolbox, benchmark.x_test, benchmark.y_test)

    return {
        **stats_record,
        "best_mse_test": best_mse_test,
        "success": best_mse_test < config.SUCCESS_THRESHOLD,
        "best_expression": str(best_ever),
    }


# ---------------------------------------------------------------------------
# Strategy 2: novelty_only
# ---------------------------------------------------------------------------


def run_novelty_only(toolbox, benchmark, seed: int, bc_mode: str = "dual") -> dict:
    """
    Novelty-only GP: selection driven entirely by behavioural novelty.

    MSE is computed every generation for monitoring but is NOT used
    for selection.  The best individual reported is the one with the
    lowest MSE observed across all generations.

    Parameters
    ----------
    bc_mode : 'dual' | 'structural' | 'semantic'  (for ablation study)
    """
    random.seed(seed)
    np.random.seed(seed)

    stats_record = _make_stats_record()
    archive = _init_archive()

    pop = toolbox.population(n=config.POP_SIZE)

    best_ever, best_mse_ever = None, float("inf")

    for gen in range(config.N_GEN + 1):
        # ------------------------------------------------------------------
        # 1. Compute BCs for the whole population
        # ------------------------------------------------------------------
        bcs = compute_behavior_matrix(
            pop, toolbox, benchmark.anchor_points, mode=bc_mode
        )

        # ------------------------------------------------------------------
        # 2. Compute novelty scores  (population + archive as reference pool)
        # ------------------------------------------------------------------
        novelty_scores = archive.compute_novelty_scores(bcs)

        # ------------------------------------------------------------------
        # 3. Update archive
        # ------------------------------------------------------------------
        archive.update(bcs, novelty_scores)

        # ------------------------------------------------------------------
        # 4. Assign novelty as fitness
        # ------------------------------------------------------------------
        for ind, nov in zip(pop, novelty_scores):
            ind.fitness.values = (float(nov),)

        # ------------------------------------------------------------------
        # 5. MSE computation for monitoring / best tracking
        # ------------------------------------------------------------------
        mse_list = [
            evaluate_mse(ind, toolbox, benchmark.x_train, benchmark.y_train)
            for ind in pop
        ]

        bst, bst_m = _best_individual_by_mse(
            pop, toolbox, benchmark.x_train, benchmark.y_train
        )
        if bst_m < best_mse_ever:
            best_ever, best_mse_ever = toolbox.clone(bst), bst_m

        _record_gen(
            stats_record, pop, mse_list, novelty_scores, archive_len=len(archive)
        )

        if gen == config.N_GEN:
            break  # don't generate offspring after last stats recording

        # ------------------------------------------------------------------
        # 6. Tournament selection + variation  (on novelty fitness)
        # ------------------------------------------------------------------
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))
        offspring = algorithms.varAnd(offspring, toolbox, config.CXPB, config.MUTPB)
        pop[:] = offspring

    best_mse_test = evaluate_mse(best_ever, toolbox, benchmark.x_test, benchmark.y_test)

    # Store archive BCs for downstream UMAP analysis
    archive_bcs = archive.get_all_bcs()

    return {
        **stats_record,
        "best_mse_test": best_mse_test,
        "success": best_mse_test < config.SUCCESS_THRESHOLD,
        "best_expression": str(best_ever),
        "archive_bcs": archive_bcs.tolist() if archive_bcs.ndim > 1 else [],
    }


# ---------------------------------------------------------------------------
# Strategy 3: hybrid  (NSGA-II)
# ---------------------------------------------------------------------------


def run_hybrid(toolbox, benchmark, seed: int) -> dict:
    """
    Multi-objective NSGA-II: minimise MSE and maximise novelty simultaneously.

    Uses a (mu + mu) generational strategy:
      1. Generate mu offspring from the current population.
      2. Evaluate MSE and novelty for ALL individuals in the combined pool
         (parents + offspring).
      3. Select mu survivors with NSGA-II (non-dominated sort + crowding).
    """
    random.seed(seed)
    np.random.seed(seed)

    stats_record = _make_stats_record()
    archive = _init_archive()

    pop = toolbox.population(n=config.POP_SIZE)

    best_ever, best_mse_ever = None, float("inf")

    def _evaluate_combined(combined):
        """Compute (MSE, novelty) and set fitness for all in combined pool."""
        bcs = compute_behavior_matrix(
            combined, toolbox, benchmark.anchor_points, mode="dual"
        )
        novelty_scores = archive.compute_novelty_scores(bcs)
        archive.update(bcs, novelty_scores)
        mse_list = [
            evaluate_mse(ind, toolbox, benchmark.x_train, benchmark.y_train)
            for ind in combined
        ]
        for ind, mse, nov in zip(combined, mse_list, novelty_scores):
            ind.fitness.values = (float(mse), float(nov))
        return mse_list, novelty_scores, bcs

    # Initial evaluation
    mse_list, novelty_scores, _ = _evaluate_combined(pop)

    # Assign crowding distance for initial NSGA-II sort
    pop = toolbox.select(pop, len(pop))

    bst, bst_m = _best_individual_by_mse(
        pop, toolbox, benchmark.x_train, benchmark.y_train
    )
    if bst_m < best_mse_ever:
        best_ever, best_mse_ever = toolbox.clone(bst), bst_m

    pareto = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    _record_gen(
        stats_record,
        pop,
        mse_list,
        novelty_scores,
        archive_len=len(archive),
        pareto_size=len(pareto),
    )

    for gen in range(1, config.N_GEN + 1):
        # Variation: (mu) offspring from (mu) parents
        offspring = algorithms.varOr(
            pop, toolbox, lambda_=config.POP_SIZE, cxpb=config.CXPB, mutpb=config.MUTPB
        )

        combined = pop + offspring
        mse_list_comb, novelty_comb, _ = _evaluate_combined(combined)

        # NSGA-II selection from combined pool → mu survivors
        pop[:] = toolbox.select(combined, config.POP_SIZE)

        # Track stats on the SELECTED population
        mse_sel = [
            evaluate_mse(ind, toolbox, benchmark.x_train, benchmark.y_train)
            for ind in pop
        ]
        novelty_sel = [ind.fitness.values[1] for ind in pop]

        bst, bst_m = _best_individual_by_mse(
            pop, toolbox, benchmark.x_train, benchmark.y_train
        )
        if bst_m < best_mse_ever:
            best_ever, best_mse_ever = toolbox.clone(bst), bst_m

        pareto = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
        _record_gen(
            stats_record,
            pop,
            mse_sel,
            novelty_sel,
            archive_len=len(archive),
            pareto_size=len(pareto),
        )

    best_mse_test = evaluate_mse(best_ever, toolbox, benchmark.x_test, benchmark.y_test)

    return {
        **stats_record,
        "best_mse_test": best_mse_test,
        "success": best_mse_test < config.SUCCESS_THRESHOLD,
        "best_expression": str(best_ever),
    }


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------


def run_strategy(
    strategy: str, toolbox, benchmark, seed: int, bc_mode: str = "dual"
) -> dict:
    """
    Dispatch to the appropriate strategy function.

    Parameters
    ----------
    strategy  : 'fitness_only' | 'novelty_only' | 'hybrid'
    toolbox   : DEAP toolbox (from gp_core.build_toolbox)
    benchmark : Benchmark instance
    seed      : integer random seed for this run
    bc_mode   : BC mode (only used for novelty_only; ignored otherwise)
    """
    if strategy == "fitness_only":
        return run_fitness_only(toolbox, benchmark, seed)
    elif strategy == "novelty_only":
        return run_novelty_only(toolbox, benchmark, seed, bc_mode=bc_mode)
    elif strategy == "hybrid":
        return run_hybrid(toolbox, benchmark, seed)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")
