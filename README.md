# Feature Selection via Genetic Algorithm (FSGA)

[![PyPI version](https://badge.fury.io/py/fsga.svg)](https://pypi.org/project/fsga/)
[![Total Downloads](https://static.pepy.tech/badge/fsga)](https://pepy.tech/project/fsga)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/fsga)](https://pypi.org/project/fsga/)

A university project implementing feature selection using Genetic Algorithms, with evaluation and visualization tools.

## Quick Start

```bash
# Installation
git clone https://github.com/straightchlorine/fsga.git
cd fsga
uv venv && source .venv/bin/activate
uv pip install -e .

# Run example
python experiments/run_experiment.py
```

## Basic Usage

```python
from fsga.core.genetic_algorithm import GeneticAlgorithm
from fsga.datasets.loader import load_dataset
from fsga.evaluators.accuracy_evaluator import AccuracyEvaluator
from fsga.ml.models import ModelWrapper

# Load data and setup: the GA selects on the validation set, never on the test set
X_train, X_val, X_test, y_train, y_val, y_test, _ = load_dataset(
    'iris', split=True, val_size=0.2
)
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

## Key Features

- **Modular Design**: Swappable operators, selectors, and evaluators
- **Multiple Operators**: 4 crossover operators, 4 selection strategies, 4 fitness functions
- **Baseline Comparisons**: Built-in RFE, LASSO, Mutual Information, Chi², ANOVA
- **Statistical Testing**: Corrected resampled t-test, Wilcoxon, Mann-Whitney, Cohen's d, Jaccard stability
- **Visualization**: 9 plot functions for analysis and comparison
- **Experiment Framework**: `ExperimentRunner` for reproducible experiments
- **Configuration**: YAML-based configuration system

## Architecture

```
fsga/
├── core/          # GA engine (genetic_algorithm, population)
├── operators/     # Crossover: uniform, single-point, two-point, multi-point
├── mutations/     # Mutation: bitflip
├── selectors/     # Selection: tournament, roulette, ranking, elitism
├── evaluators/    # Fitness: accuracy, cross-validated accuracy, F1, balanced accuracy
├── ml/            # Model wrappers (sklearn integration)
├── datasets/      # Dataset loaders (iris, wine, breast_cancer, digits)
├── analysis/      # Baselines + ExperimentRunner
├── visualization/ # 9 plot functions
└── utils/         # Config, metrics, serialization, logging
```

## Documentation

- **[Getting Started](docs/getting-started/quickstart.md)** - Installation and basic usage
- **[Tutorial](docs/getting-started/tutorial.md)** - Step-by-step guide with examples
- **[Architecture](docs/user-guide/architecture.md)** - System design and extension points
- **[Project Plan](docs/about/project-plan.md)** - Status and roadmap
- **Module READMEs** - See `fsga/*/README.md` for component details

## Example Results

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
data the GA selected on, so they were too high. See the [changelog](CHANGELOG.md).

```bash
# Reproduce
python experiments/run_experiment.py --runs 30 --output results_clean
```

## Running Experiments

```bash
# Full analysis (iris, wine, breast_cancer; 6 plots per dataset)
python experiments/run_experiment.py

# Quick test (single dataset, fewer runs)
python experiments/run_experiment.py --quick

# Specific datasets only
python experiments/run_experiment.py --datasets iris wine

# Without visualizations (faster)
python experiments/run_experiment.py --no-plots

# Results saved to: results/{mode}/{dataset}/ (change the base with --output DIR)
```

## Tests

```bash
# Run all tests
uv run pytest tests/ -v

# With coverage
uv run pytest tests/ --cov=fsga --cov-report=html

# Current: 295 tests (about 78% line coverage)
```

## Configuration

Example config (`configs/default.yaml`):

```yaml
population_size: 50
num_generations: 100
mutation_rate: 0.01
crossover_rate: 0.8
early_stopping_patience: 10

dataset:
  name: iris
  test_size: 0.2
```

Load with:

```python
from fsga.utils.config import Config
config = Config.from_file('configs/default.yaml')
```

## License

MIT License - see LICENSE file for details.

---

<div align="center">

To the only God, be honour and glory for ever and ever.

</div>
