"""
src/behavior.py
===============
Dual-layer Behaviour Characterisation (BC) for GP individuals.

Layer 1 – Structural features
    • Normalised tree depth         (depth / MAX_DEPTH)
    • Frequency of each primitive   (count / total_nodes), 8 primitives

Layer 2 – Semantic features
    • Expression output evaluated at N_ANCHOR_POINTS fixed input points,
      then soft-normalised with tanh(output / SEMANTIC_SCALE) → [-1, 1]

Both layers are concatenated into a single flat numpy vector.  Each layer
can also be used independently for the ablation study (mode parameter).

Supported modes
---------------
  'dual'       – structural (9-d) + semantic (20-d) = 29-d vector  [default]
  'structural' – structural features only (9-d)
  'semantic'   – semantic features only (20-d)
"""

import numpy as np
from deap import gp
from typing import Callable
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config

# Ordered list of primitive names used in the structural feature vector.
# Must match exactly the names registered in gp_core.build_pset().
PRIMITIVE_NAMES = ["add", "sub", "mul", "div", "sin", "cos", "exp", "log"]

# Scale factor for tanh normalisation of semantic outputs.
SEMANTIC_SCALE = 10.0

# Sentinel value returned when an expression raises an error.
_SAFE_FILL = 0.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_evaluate(func: Callable, x: np.ndarray) -> np.ndarray:
    """
    Evaluate a compiled GP function on array *x*.

    Returns an array of the same shape as *x*; values that are not finite
    are replaced with _SAFE_FILL.
    """
    try:
        out = np.asarray(func(x), dtype=float)
        # Handle scalar output (tree with no input dependency)
        if out.ndim == 0:
            out = np.full(x.shape, float(out))
        out = np.where(np.isfinite(out), out, _SAFE_FILL)
    except Exception:
        out = np.full(x.shape, _SAFE_FILL)
    return out


def _structural_features(individual: gp.PrimitiveTree) -> np.ndarray:
    """
    Compute the 9-dimensional structural feature vector.

    Features (all in [0, 1]):
      [0]   normalised tree height  = height / MAX_DEPTH
      [1..8] frequency of each of the 8 primitives  = count / max(1, total_nodes)
    """
    height = individual.height / config.MAX_DEPTH
    total_nodes = len(individual)
    counts = np.zeros(len(PRIMITIVE_NAMES))
    for node in individual:
        if isinstance(node, gp.Primitive):
            if node.name in PRIMITIVE_NAMES:
                counts[PRIMITIVE_NAMES.index(node.name)] += 1
    freq = counts / max(1, total_nodes)
    return np.concatenate([[height], freq])  # shape (9,)


def _semantic_features(func: Callable, anchor_points: np.ndarray) -> np.ndarray:
    """
    Compute the N_ANCHOR_POINTS-dimensional semantic feature vector.

    Each element is tanh(f(x_i) / SEMANTIC_SCALE), mapping the expression
    output smoothly to [-1, 1] regardless of scale.
    """
    raw = _safe_evaluate(func, anchor_points)
    return np.tanh(raw / SEMANTIC_SCALE)  # shape (N_ANCHOR_POINTS,)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_behavior_vector(
    individual:    gp.PrimitiveTree,
    toolbox,
    anchor_points: np.ndarray,
    mode:          str = "dual",
) -> np.ndarray:
    """
    Compute the behaviour characterisation (BC) vector for *individual*.

    Parameters
    ----------
    individual    : A DEAP GP individual (PrimitiveTree).
    toolbox       : DEAP toolbox (must have `compile` registered).
    anchor_points : 1-D array of fixed evaluation points for semantic BC.
    mode          : 'dual' | 'structural' | 'semantic'

    Returns
    -------
    np.ndarray  – flat 1-D behaviour vector.
    """
    if mode == "structural":
        return _structural_features(individual)

    func = toolbox.compile(expr=individual)

    if mode == "semantic":
        return _semantic_features(func, anchor_points)

    # mode == "dual"  (default)
    struct  = _structural_features(individual)
    sem     = _semantic_features(func, anchor_points)
    return np.concatenate([struct, sem])


def compute_behavior_matrix(
    population:    list,
    toolbox,
    anchor_points: np.ndarray,
    mode:          str = "dual",
) -> np.ndarray:
    """
    Vectorised convenience wrapper: compute BC for every individual in
    *population* and return a 2-D matrix of shape (N_pop, BC_dim).
    """
    rows = [compute_behavior_vector(ind, toolbox, anchor_points, mode)
            for ind in population]
    return np.array(rows, dtype=float)


def evaluate_mse(
    individual: gp.PrimitiveTree,
    toolbox,
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Evaluate Mean Squared Error of *individual* on (x, y).

    Returns float('inf') if the expression is ill-defined.
    """
    try:
        func = toolbox.compile(expr=individual)
        y_pred = _safe_evaluate(func, x)
        mse = float(np.mean((y_pred - y) ** 2))
        return mse if np.isfinite(mse) else float("inf")
    except Exception:
        return float("inf")
