---
title: Feature Selection via Genetic Algorithm in Python
description: FSGA is a Python library for feature selection with genetic algorithms, with swappable operators, baselines, statistical tests, plots and an experiment runner.
---

# Feature Selection via Genetic Algorithm (FSGA)

A university project implementing feature selection using Genetic Algorithms, with evaluation and visualization tools.

[![Tests](https://github.com/straightchlorine/fsga/workflows/Tests/badge.svg)](https://github.com/straightchlorine/fsga/actions)
[![PyPI version](https://badge.fury.io/py/fsga.svg)](https://pypi.org/project/fsga/)
[![Total Downloads](https://static.pepy.tech/badge/fsga)](https://pepy.tech/project/fsga)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/fsga)](https://pypi.org/project/fsga/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

FSGA is a modular library for feature selection using genetic algorithms.

### Key Features

- **Modular Design**: Swappable operators, selectors, and evaluators
- **Multiple Operators**: 4 crossover operators, 4 selection strategies, 4 fitness functions
- **Baseline Comparisons**: Built-in RFE, LASSO, Mutual Information, Chi², ANOVA
- **Statistical Testing**: Corrected resampled t-test, Wilcoxon, Mann-Whitney, Cohen's d, Jaccard stability
- **Visualization**: 9 plot functions for analysis and comparison
- **Experiment Framework**: `ExperimentRunner` for reproducible experiments
- **Configuration**: YAML-based configuration system

### Quick Example

```python
from fsga.core.genetic_algorithm import GeneticAlgorithm
from fsga.datasets.loader import load_dataset
from fsga.evaluators.accuracy_evaluator import AccuracyEvaluator
from fsga.ml.models import ModelWrapper

# Load data: the GA selects on the validation set, never on the test set
X_train, X_val, X_test, y_train, y_val, y_test, _ = load_dataset(
    'iris', split=True, val_size=0.2
)

# Setup
model = ModelWrapper('rf', n_estimators=50, random_state=42)
evaluator = AccuracyEvaluator(X_train, y_train, X_val, y_val, model)

# Run GA
from fsga.selectors.tournament_selector import TournamentSelector
from fsga.operators.uniform_crossover import UniformCrossover
from fsga.mutations.bitflip_mutation import BitFlipMutation

ga = GeneticAlgorithm(
    num_features=X_train.shape[1],
    evaluator=evaluator,
    selector=TournamentSelector(evaluator, tournament_size=3),
    crossover_operator=UniformCrossover(),
    mutation_operator=BitFlipMutation(probability=0.01),
    population_size=50,
    num_generations=100,
    early_stopping_patience=10
)

results = ga.evolve()
print(f"Validation accuracy: {results['best_fitness']:.2%}")
print(f"Features: {results['best_chromosome'].sum()}/{X_train.shape[1]}")

# Score the chosen features once on the test set, which the GA never saw
selected = results['best_chromosome'] == 1
model.fit(X_train[:, selected], y_train)
print(f"Test accuracy: {model.score(X_test[:, selected], y_test):.2%}")
```

### Results

Mean test accuracy over 30 random 80/20 splits with a Random Forest. Features are selected
by 5-fold cross-validation inside the training set, and the test set is used once per run.

| Dataset | GA | Features used | All features | RFE | Random, same size | GA vs all features (95% CI) |
|---------|----|---------------|--------------|-----|-------------------|-----------------------------|
| Breast Cancer | 95.8% | 14.8/30 (49%) | 95.9% | 96.0% | 95.3% | 0.0 pp (-1.1 to +1.1) |
| Iris | 94.1% | 1.8/4 (46%) | 95.2% | 96.3% | 85.6% | -1.1 pp (-3.7 to +1.5) |
| Wine | 96.5% | 8.2/13 (63%) | 98.2% | 97.7% | 96.4% | -1.8 pp (-3.9 to +0.4) |

- The GA does **not** beat the baselines. No difference is significant after correcting for
  overlapping splits and for the 15 comparisons.
- On Breast Cancer the GA drops half of the features at no measurable cost in accuracy. RFE
  does the same in seconds instead of minutes.
- On Iris and Wine the GA's mean accuracy is below using all features.

Versions up to 1.1.9 reported 98.3%, 97.7% and 100%. Those figures were measured on the same
data the GA selected on, so they were too high. See the [changelog](https://github.com/straightchlorine/fsga/blob/master/CHANGELOG.md).

## Installation

```bash
pip install fsga
```

Or install from source:

```bash
git clone https://github.com/straightchlorine/fsga.git
cd fsga
pip install -e .
```

## Documentation Structure

- **[Getting Started](getting-started/quickstart.md)** - Installation and quick start
- **[User Guide](user-guide/architecture.md)** - Detailed usage and architecture
- **[Project Plan](about/project-plan.md)** - Development roadmap and status

## Project Status

**Delivered**:
- GA framework with swappable operators
- Experiment runner with baseline comparisons
- Visualization plots
- Statistical tests
- Documentation

**Future Extensions**:
- Parallel fitness evaluation
- NSGA-II multi-objective optimization
- Regression support
- Deep learning integration

See [Project Plan](about/project-plan.md) for roadmap.

## License

MIT License (see `pyproject.toml`). A LICENSE file has not been added to the repository yet.
