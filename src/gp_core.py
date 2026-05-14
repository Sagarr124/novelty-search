"""
src/gp_core.py
==============
DEAP setup: protected operators, PrimitiveSet, creator classes, and toolbox
factory.

Creator classes are registered ONCE (with guard) so that this module may be
imported multiple times without raising DEAP's RuntimeWarning.

Three individual/fitness types are defined:
  - IndFO     / FitnessMinMSE      (fitness-only, minimise MSE)
  - IndNO     / FitnessMaxNovelty  (novelty-only, maximise novelty score)
  - IndHybrid / FitnessMulti       (NSGA-II: minimise MSE, maximise novelty)
"""

import operator as op
import os
import random
import sys
from functools import partial

import numpy as np
from deap import base, creator, gp, tools

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

# ---------------------------------------------------------------------------
# Protected primitive operators  (numpy-aware for array evaluation)
# ---------------------------------------------------------------------------


def protected_div(x, y):
    """Division protected against divide-by-zero; returns 1.0 when |y| < eps."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(
            np.abs(y) < 1e-10,
            np.ones_like(np.asarray(x, float)),
            np.asarray(x, float) / np.asarray(y, float),
        )
    return float(result) if np.ndim(result) == 0 else result


def protected_log(x):
    """Natural log protected against non-positive inputs; returns 0.0 when x <= 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(
            np.asarray(x) > 0, np.log(np.abs(np.asarray(x, float)) + 1e-10), 0.0
        )
    return float(result) if np.ndim(result) == 0 else result


def protected_exp(x):
    """Exp clipped to [-100, 100] to prevent overflow."""
    return np.exp(np.clip(np.asarray(x, float), -100.0, 100.0))


def protected_sin(x):
    return np.sin(np.asarray(x, float))


def protected_cos(x):
    return np.cos(np.asarray(x, float))


# ---------------------------------------------------------------------------
# Primitive set  (shared across all strategies)
# ---------------------------------------------------------------------------


def build_pset() -> gp.PrimitiveSet:
    """Return a PrimitiveSet with the full function and terminal set."""
    pset = gp.PrimitiveSet("MAIN", arity=1)

    # Binary operators
    pset.addPrimitive(op.add, 2, name="add")
    pset.addPrimitive(op.sub, 2, name="sub")
    pset.addPrimitive(op.mul, 2, name="mul")
    pset.addPrimitive(protected_div, 2, name="div")

    # Unary operators
    pset.addPrimitive(protected_sin, 1, name="sin")
    pset.addPrimitive(protected_cos, 1, name="cos")
    pset.addPrimitive(protected_exp, 1, name="exp")
    pset.addPrimitive(protected_log, 1, name="log")

    # Ephemeral random constants in [-5, 5]
    # Use a named function via partial to ensure picklability (avoids DEAP warning)
    def _erc():
        return round(random.uniform(config.ERC_MIN, config.ERC_MAX), 4)

    pset.addEphemeralConstant("ERC", _erc)

    # Rename the single argument from ARG0 to x
    pset.renameArguments(ARG0="x")
    return pset


# ---------------------------------------------------------------------------
# Creator classes  (registered once with guards)
# ---------------------------------------------------------------------------


def _safe_create(name: str, base_cls, **kwargs) -> None:
    """Register a creator class only if it has not been registered yet."""
    if not hasattr(creator, name):
        creator.create(name, base_cls, **kwargs)


_safe_create("FitnessMinMSE", base.Fitness, weights=(-1.0,))
_safe_create("FitnessMaxNovelty", base.Fitness, weights=(1.0,))
_safe_create("FitnessMulti", base.Fitness, weights=(-1.0, 1.0))  # (MSE↓, novelty↑)

_safe_create("IndFO", gp.PrimitiveTree, fitness=creator.FitnessMinMSE)
_safe_create("IndNO", gp.PrimitiveTree, fitness=creator.FitnessMaxNovelty)
_safe_create("IndHybrid", gp.PrimitiveTree, fitness=creator.FitnessMulti)

# Map strategy name → individual class
IND_CLASS = {
    "fitness_only": creator.IndFO,
    "novelty_only": creator.IndNO,
    "hybrid": creator.IndHybrid,
}

# ---------------------------------------------------------------------------
# Toolbox factory
# ---------------------------------------------------------------------------


def build_toolbox(pset: gp.PrimitiveSet, strategy: str) -> base.Toolbox:
    """
    Build and return a DEAP Toolbox configured for *strategy*.

    Parameters
    ----------
    pset     : PrimitiveSet (from build_pset())
    strategy : one of 'fitness_only', 'novelty_only', 'hybrid'

    The toolbox registers:
      population, compile, mate, mutate, select
    """
    ind_cls = IND_CLASS[strategy]
    toolbox = base.Toolbox()

    # Population initialisation using ramped half-and-half
    toolbox.register(
        "expr",
        gp.genHalfAndHalf,
        pset=pset,
        min_=config.MIN_DEPTH_INIT,
        max_=config.MAX_DEPTH_INIT,
    )
    toolbox.register("individual", tools.initIterate, ind_cls, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    # Compilation
    toolbox.register("compile", gp.compile, pset=pset)

    # Genetic operators
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr, pset=pset)

    # Depth constraint decorator applied to crossover and mutation
    toolbox.decorate(
        "mate", gp.staticLimit(key=op.attrgetter("height"), max_value=config.MAX_DEPTH)
    )
    toolbox.decorate(
        "mutate",
        gp.staticLimit(key=op.attrgetter("height"), max_value=config.MAX_DEPTH),
    )

    # Selection: tournament for FO/NO, NSGA-II for hybrid
    if strategy == "hybrid":
        toolbox.register("select", tools.selNSGA2)
    else:
        toolbox.register(
            "select", tools.selTournament, tournsize=config.TOURNAMENT_SIZE
        )

    return toolbox
