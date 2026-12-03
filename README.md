# Novelty Search for Symbolic Regression

This repository implements a genetic-programming (GP) experiment suite for
symbolic regression. It compares fitness-driven search, novelty search, and a
multi-objective hybrid, and includes an ablation study of the behavior
descriptors used by novelty search.

The experiment runner saves each completed run separately so interrupted
experiments can be resumed. Analysis scripts load those results to produce
summary tables, figures, and a CSV of the best recovered expressions.

## Methods

Individuals are expression trees evolved with DEAP. The shared primitive set
contains addition, subtraction, multiplication, protected division, sine,
cosine, protected exponential, protected logarithm, and ephemeral random
constants in `[-5, 5]`. Protected operators limit invalid values and numerical
overflow. GP tree depth is constrained during initialization and variation.

The three strategies are:

- **`fitness_only`**: tournament selection minimizes training mean squared
  error (MSE).
- **`novelty_only`**: tournament selection maximizes behavioral novelty,
  measured as the mean Euclidean distance to the nearest behavior descriptors
  in the population and archive. MSE is tracked for reporting, but does not
  guide selection.
- **`hybrid`**: NSGA-II optimizes training MSE and novelty together, minimizing
  MSE while maximizing novelty.

Novelty descriptors can represent tree structure, expression behavior, or
both. Structural descriptors contain normalized tree height and the
frequencies of the eight primitives (9 values). Semantic descriptors evaluate
the expression at 20 evenly spaced anchor points and apply `tanh(output / 10)`
(20 values). The default dual descriptor concatenates both (29 values).
The novelty archive uses an adaptive insertion threshold and FIFO capacity
limit.

## Benchmarks

All problems use one input variable, `x`.

| Identifier | Target function | Domain |
| --- | --- | --- |
| `koza1` | `x^4 + x^3 + x^2 + x` | `[-1, 1]` |
| `nguyen7` | `ln(x + 1) + ln(x^2 + 1)` | `[0, 2]` |
| `nguyen5` | `sin(x^2) * cos(x) - 1` | `[0, 1]` |

Training and held-out test inputs are generated reproducibly from fixed random
seeds, with 20 training points and 100 test points per benchmark. A run's best
individual is selected by training MSE over the search and evaluated on the
held-out test points. A run is counted as a success when its test MSE is below
`0.01`.

## Requirements

Use Python with `pip`. The repository does not currently include a dependency
manifest. Install the packages used by the experiment and analysis scripts:

```bash
python -m pip install numpy deap tqdm scipy matplotlib seaborn
```

The UMAP figure is optional and requires one additional package:

```bash
python -m pip install umap-learn
```

Run the commands below from the repository root. Result paths are relative to
the current working directory.

## Running experiments

Run the full configured suite:

```bash
python run_experiments.py
```

The default configuration runs 3 strategies across 3 benchmarks, with 10
independent runs per combination, plus 10 runs for each of the 3 behavior
characterization modes in the Koza-1 ablation: 120 runs total. Existing run
files are skipped, so rerunning the command resumes incomplete work.

Useful options:

```text
--force                 Re-run and overwrite existing result files
--strategy STRATEGY     Run one main-experiment strategy
--benchmark BENCHMARK   Run one main-experiment benchmark
--ablation-only         Run only the Koza-1 behavior-characterization ablation
--no-ablation           Skip the ablation study
```

For example, run only the hybrid strategy on Nguyen-7 and skip the ablation:

```bash
python run_experiments.py --strategy hybrid --benchmark nguyen7 --no-ablation
```

The main experiment's strategy and benchmark options do not filter the
ablation; use `--ablation-only` to run just the ablation, or `--no-ablation` to
skip it. Valid strategy names are `fitness_only`, `novelty_only`, and `hybrid`.
Valid benchmark names are `koza1`, `nguyen7`, and `nguyen5`.

The run parameters are centralized in `config.py`. They include population
size (200), generations (100), runs per condition (10), crossover and mutation
probabilities (0.8 and 0.2), archive size (500), novelty neighborhood size
(10), and the fixed seeds used for reproducibility. Edit this file to change
the experiment configuration.

## Analyzing results

After running experiments, generate summary statistics and figures:

```bash
python analyze_results.py
```

This loads available result files, prints and saves summary statistics,
generates figures, and by default runs Kruskal-Wallis tests with pairwise
Mann-Whitney U tests when the omnibus result is significant. To skip the
significance tests:

```bash
python analyze_results.py --no-stats
```

Extract the best expressions and their test MSE values to a CSV and print
LaTeX-ready rows:

```bash
python analyze_expressions.py
```

The analysis scripts use the runs that are present; they do not require every
configured run to have completed. The UMAP figure is skipped if `umap-learn`
is not installed or if suitable archive descriptors are unavailable.

## Generated files

- `results/raw/`: one pickle file per completed run. Main-run files are named
  `{benchmark}_{strategy}_runXX.pkl`; ablation files are named
  `ablation_{mode}_runXX.pkl`.
- `results/figures/`: convergence, novelty, archive-size, tree-size, search
  trajectory, success-rate, ablation, and (when available) UMAP figures.
- `results/summary/main_results.csv`: summary metrics for each benchmark and
  strategy.
- `results/summary/best_expressions.csv`: per-run best expressions and test
  MSE values.

The runner creates the results directories before starting. Pickle files
contain Python-serialized run data and are loaded by the analysis scripts.

## Repository layout

```text
config.py                 Experiment parameters and output paths
run_experiments.py        Main and ablation experiment command-line runner
analyze_results.py        Summary statistics, significance tests, and figures
analyze_expressions.py    Best-expression CSV and LaTeX-ready output
src/
  benchmarks.py           Benchmark definitions and reproducible data
  behavior.py             Structural and semantic behavior descriptors
  experiment.py           Run checkpointing and result loading
  gp_core.py              DEAP primitives, individuals, and toolboxes
  novelty_archive.py      k-nearest-neighbor novelty and archive
  strategies.py           Fitness-only, novelty-only, and hybrid search
  visualization.py        Result tables and figures
```
