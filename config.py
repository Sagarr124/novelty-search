"""
config.py
=========
Central configuration for all experiment hyperparameters.
Changing values here propagates to every module automatically.
"""

# ---------------------------------------------------------------------------
# Evolutionary parameters
# ---------------------------------------------------------------------------
POP_SIZE = 200  # Population size (mu)
N_GEN = 100  # Number of generations per run
N_RUNS = 10  # Independent runs per (strategy, benchmark) pair
CXPB = 0.8  # Subtree-crossover probability
MUTPB = 0.2  # Point-mutation probability
TOURNAMENT_SIZE = 7  # Tournament size for fitness-only / novelty-only

# ---------------------------------------------------------------------------
# GP tree constraints
# ---------------------------------------------------------------------------
MAX_DEPTH_INIT = (
    6  # Maximum depth of trees in initial population (ramped half-and-half)
)
MAX_DEPTH = 17  # Hard maximum depth (prevents bloat)
MIN_DEPTH_INIT = 2  # Minimum depth for initial population

# ---------------------------------------------------------------------------
# Novelty search parameters
# ---------------------------------------------------------------------------
K_NEIGHBORS = 10  # Number of nearest neighbours for novelty score
ARCHIVE_CAPACITY = 500  # Maximum archive size (FIFO replacement)
ARCHIVE_THRESHOLD = 0.05  # Initial novelty threshold for archive insertion
ARCHIVE_THRESH_UP = 1.05  # Multiplicative increase when > 4 added/gen
ARCHIVE_THRESH_DOWN = 0.95  # Multiplicative decrease when 0 added/gen
N_ANCHOR_POINTS = 20  # Fixed evaluation points for semantic features

# ---------------------------------------------------------------------------
# Ephemeral random constants
# ---------------------------------------------------------------------------
ERC_MIN = -5.0
ERC_MAX = 5.0

# ---------------------------------------------------------------------------
# Benchmark evaluation
# ---------------------------------------------------------------------------
N_TRAIN_POINTS = 20  # Training sample size
N_TEST_POINTS = 100  # Held-out test sample size
SUCCESS_THRESHOLD = 0.01  # MSE below this → success on test set

# ---------------------------------------------------------------------------
# Ablation study
# ---------------------------------------------------------------------------
# Behaviour characterisation modes to compare
BC_MODES = ["structural", "semantic", "dual"]
ABLATION_BENCHMARK = "koza1"  # Benchmark used for the ablation
N_RUNS_ABLATION = 10  # Independent runs per BC mode

# ---------------------------------------------------------------------------
# Strategies and benchmarks  (used for looping in run_experiments.py)
# ---------------------------------------------------------------------------
STRATEGIES = ["fitness_only", "novelty_only", "hybrid"]
BENCHMARKS = ["koza1", "nguyen7", "nguyen5"]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RESULTS_RAW_DIR = "results/raw"
RESULTS_FIGURES_DIR = "results/figures"
RESULTS_SUMMARY_DIR = "results/summary"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Each run uses seed = BASE_SEED + run_index  so results are reproducible
BASE_SEED = 42
