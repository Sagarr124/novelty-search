"""
src/novelty_archive.py
======================
Novelty Archive and k-NN novelty scoring.

The archive stores behaviour vectors (BCs) of behaviourally distinct
individuals encountered during evolution.

Insertion policy (adaptive threshold)
--------------------------------------
An individual is inserted if its novelty score exceeds the current
threshold.  The threshold adapts each generation:
  - If > 4 individuals were added  → threshold *= ARCHIVE_THRESH_UP
  - If 0  individuals were added   → threshold *= ARCHIVE_THRESH_DOWN

This prevents the archive from growing too fast or stagnating.

Capacity
--------
When the archive exceeds ARCHIVE_CAPACITY, the oldest entries are
removed (FIFO replacement).

Novelty score
-------------
novelty(bc) = mean Euclidean distance to the k nearest neighbours
              drawn from the union of:
                  { current population BCs }  ∪  { archive BCs }
"""

from collections import deque
import numpy as np
from scipy.spatial.distance import cdist
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import config


class NoveltyArchive:
    """
    Manages a rolling archive of behavioural descriptors and provides
    novelty score computation via k-NN distance.
    """

    def __init__(
        self,
        capacity:          int   = config.ARCHIVE_CAPACITY,
        k:                 int   = config.K_NEIGHBORS,
        threshold:         float = config.ARCHIVE_THRESHOLD,
        threshold_up:      float = config.ARCHIVE_THRESH_UP,
        threshold_down:    float = config.ARCHIVE_THRESH_DOWN,
    ) -> None:
        self._store:         deque      = deque(maxlen=capacity)
        self.k:              int        = k
        self.threshold:      float      = threshold
        self._threshold_up:  float      = threshold_up
        self._threshold_down: float     = threshold_down
        self._added_this_gen: int       = 0

    # ------------------------------------------------------------------
    # Archive access
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._store)

    def get_all_bcs(self) -> np.ndarray:
        """Return a (N_archive, BC_dim) array, or empty (0, 0) if empty."""
        if len(self._store) == 0:
            return np.empty((0,), dtype=float)
        return np.array(list(self._store), dtype=float)

    # ------------------------------------------------------------------
    # Novelty scoring
    # ------------------------------------------------------------------

    def compute_novelty_scores(
        self,
        population_bcs: np.ndarray,
    ) -> np.ndarray:
        """
        Compute novelty scores for every individual in *population_bcs*.

        Parameters
        ----------
        population_bcs : 2-D array (N_pop, BC_dim).

        Returns
        -------
        1-D array of novelty scores, shape (N_pop,).
        """
        archive_bcs = self.get_all_bcs()

        # Pool = current population + archive
        if archive_bcs.ndim == 1 and archive_bcs.size == 0:
            pool = population_bcs
        else:
            pool = np.vstack([population_bcs, archive_bcs])

        n_pool = pool.shape[0]
        k_eff  = min(self.k, n_pool - 1)   # can't have more neighbours than pool size - 1

        if k_eff <= 0:
            # Edge case: single individual in pool
            return np.zeros(len(population_bcs), dtype=float)

        # Pairwise distances between population members and the pool
        # Shape: (N_pop, N_pool)
        dist_matrix = cdist(population_bcs, pool, metric="euclidean")

        novelty_scores = np.zeros(len(population_bcs), dtype=float)
        for i in range(len(population_bcs)):
            row = dist_matrix[i].copy()
            row[i] = np.inf          # exclude self
            knn_dists = np.partition(row, k_eff)[:k_eff]
            novelty_scores[i] = float(np.mean(knn_dists))

        return novelty_scores

    # ------------------------------------------------------------------
    # Archive update
    # ------------------------------------------------------------------

    def update(self, population_bcs: np.ndarray, novelty_scores: np.ndarray) -> int:
        """
        Attempt to insert each individual into the archive.

        An individual is inserted if its novelty_score >= self.threshold.
        Afterwards, the threshold is adapted based on how many were inserted.

        Parameters
        ----------
        population_bcs  : (N_pop, BC_dim)
        novelty_scores  : (N_pop,)

        Returns
        -------
        Number of individuals added this generation.
        """
        n_added = 0
        for bc, score in zip(population_bcs, novelty_scores):
            if score >= self.threshold:
                self._store.append(bc.copy())
                n_added += 1

        # Adapt threshold
        if n_added > 4:
            self.threshold *= self._threshold_up
        elif n_added == 0:
            self.threshold *= self._threshold_down

        self._added_this_gen = n_added
        return n_added

    def reset(self) -> None:
        """Clear the archive and reset the threshold to its initial value."""
        self._store.clear()
        self.threshold      = config.ARCHIVE_THRESHOLD
        self._added_this_gen = 0
