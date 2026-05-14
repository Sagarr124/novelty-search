"""
src/benchmarks.py
=================
Benchmark problem definitions for symbolic regression.

Each benchmark is a dataclass that stores:
  - name        : short identifier string
  - target_fn   : callable  f(x) -> float  (the ground-truth function)
  - x_domain    : (low, high) tuple for the input domain
  - description : human-readable expression string

Training and test points are generated with fixed seeds for reproducibility.
"""

import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


@dataclass
class Benchmark:
    """Container for a single symbolic regression benchmark problem."""

    name: str
    target_fn: Callable[[np.ndarray], np.ndarray]
    x_domain: Tuple[float, float]
    description: str

    # Generated once upon first access
    _x_train: np.ndarray = field(default=None, init=False, repr=False)
    _y_train: np.ndarray = field(default=None, init=False, repr=False)
    _x_test: np.ndarray = field(default=None, init=False, repr=False)
    _y_test: np.ndarray = field(default=None, init=False, repr=False)

    def _generate_data(self) -> None:
        """Generate reproducible training and test sets."""
        lo, hi = self.x_domain

        rng_train = np.random.RandomState(config.BASE_SEED)
        self._x_train = rng_train.uniform(lo, hi, config.N_TRAIN_POINTS)
        self._y_train = self.target_fn(self._x_train)

        rng_test = np.random.RandomState(config.BASE_SEED + 1000)
        self._x_test = rng_test.uniform(lo, hi, config.N_TEST_POINTS)
        self._y_test = self.target_fn(self._x_test)

    # ------------------------------------------------------------------
    # Properties (lazy generation)
    # ------------------------------------------------------------------

    @property
    def x_train(self) -> np.ndarray:
        if self._x_train is None:
            self._generate_data()
        return self._x_train

    @property
    def y_train(self) -> np.ndarray:
        if self._y_train is None:
            self._generate_data()
        return self._y_train

    @property
    def x_test(self) -> np.ndarray:
        if self._x_test is None:
            self._generate_data()
        return self._x_test

    @property
    def y_test(self) -> np.ndarray:
        if self._y_test is None:
            self._generate_data()
        return self._y_test

    @property
    def anchor_points(self) -> np.ndarray:
        """Fixed, evenly-spaced points used for semantic BC computation."""
        lo, hi = self.x_domain
        return np.linspace(lo, hi, config.N_ANCHOR_POINTS)


# ---------------------------------------------------------------------------
# Benchmark definitions
# ---------------------------------------------------------------------------


def _koza1(x: np.ndarray) -> np.ndarray:
    """Koza-1:  x^4 + x^3 + x^2 + x"""
    return x**4 + x**3 + x**2 + x


def _nguyen7(x: np.ndarray) -> np.ndarray:
    """Nguyen-7:  ln(x + 1) + ln(x^2 + 1)"""
    # Domain is [0, 2] so x + 1 > 0 and x^2 + 1 > 0 always
    return np.log(x + 1.0) + np.log(x**2 + 1.0)


def _nguyen5(x: np.ndarray) -> np.ndarray:
    """Nguyen-5:  sin(x^2) * cos(x) - 1"""
    # Domain is [0, 1]; highly oscillatory due to sin(x^2) — creates a
    # deceptive fitness landscape that challenges exploitation-only search.
    return np.sin(x**2) * np.cos(x) - 1.0


KOZA1 = Benchmark(
    name="koza1",
    target_fn=_koza1,
    x_domain=(-1.0, 1.0),
    description=r"$x^4 + x^3 + x^2 + x$",
)

NGUYEN7 = Benchmark(
    name="nguyen7",
    target_fn=_nguyen7,
    x_domain=(0.0, 2.0),
    description=r"$\ln(x+1) + \ln(x^2+1)$",
)

NGUYEN5 = Benchmark(
    name="nguyen5",
    target_fn=_nguyen5,
    x_domain=(0.0, 1.0),
    description=r"$\sin(x^2)\cos(x) - 1$",
)

# Convenient lookup by name
BENCHMARKS: dict = {
    "koza1": KOZA1,
    "nguyen7": NGUYEN7,
    "nguyen5": NGUYEN5,
}
