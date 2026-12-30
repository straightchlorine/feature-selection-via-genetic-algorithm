"""Tests for ExperimentRunner: the test set must never influence selection."""

import numpy as np
import pytest
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_score

from fsga.analysis import experiment_runner
from fsga.analysis.experiment_runner import ExperimentRunner
from fsga.datasets.loader import load_dataset
from fsga.evaluators.cv_accuracy_evaluator import CVAccuracyEvaluator
from fsga.ml.models import ModelWrapper
from fsga.utils.metrics import corrected_resampled_ttest

GA_PARAMS = {"population_size": 6, "num_generations": 3}


def run_ga(n_runs: int = 2, global_seed: int = 0) -> ExperimentRunner:
    """Run a small GA experiment with a fast model."""
    np.random.seed(global_seed)
    runner = ExperimentRunner("wine", model_type="logistic", n_runs=n_runs)
    runner.run_ga_experiment(**GA_PARAMS)
    return runner


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
class TestExperimentRunner:
    def test_selection_ignores_test_set(self, monkeypatch):
        """Replacing the test set must change neither the search nor its result."""
        original = run_ga().results["GA"]

        def load_with_garbage_test_set(*args, **kwargs):
            X_train, X_test, y_train, y_test, names = load_dataset(*args, **kwargs)
            return X_train, np.zeros_like(X_test), y_train, (y_test + 1) % 3, names

        monkeypatch.setattr(
            experiment_runner, "load_dataset", load_with_garbage_test_set
        )
        garbage = run_ga().results["GA"]

        assert garbage["fitness_histories"] == original["fitness_histories"]
        np.testing.assert_array_equal(garbage["chromosomes"], original["chromosomes"])
        assert garbage["mean_accuracy"] != original["mean_accuracy"]

    def test_random_state_alone_reproduces_the_run(self):
        first = run_ga(global_seed=1).results["GA"]
        second = run_ga(global_seed=2).results["GA"]

        assert first["fitness_histories"] == second["fitness_histories"]
        np.testing.assert_array_equal(first["chromosomes"], second["chromosomes"])

    def test_random_control_matches_ga_size_per_run(self):
        runner = run_ga(n_runs=3)
        ga_sizes = runner.results["GA"]["n_features"]

        control = runner.run_baseline_experiment("random", k=ga_sizes)

        np.testing.assert_array_equal(control["n_features"], ga_sizes)
        assert "RANDOM" in runner.compare_methods(verbose=False)

    def test_runner_accepts_a_model_without_random_state(self):
        runner = ExperimentRunner("iris", model_type="knn", n_runs=2)

        runner.run_ga_experiment(**GA_PARAMS)
        runner.run_baseline_experiment("mi")
        runner.run_all_features_baseline()

        assert set(runner.compare_methods(verbose=False)) == {"MI", "All Features"}


def test_cv_evaluator_matches_sklearn_and_scores_empty_subset_zero():
    X_train, _, y_train, _, _ = load_dataset("iris", split=True)
    model = ModelWrapper("knn")
    evaluator = CVAccuracyEvaluator(X_train, y_train, model, random_state=3)
    folds = StratifiedKFold(5, shuffle=True, random_state=3)

    expected = cross_val_score(model.model, X_train[:, [0, 2]], y_train, cv=folds)

    assert evaluator.evaluate(np.array([1, 0, 1, 0])) == pytest.approx(expected.mean())
    assert evaluator.evaluate(np.zeros(4, dtype=int)) == 0.0


def test_corrected_ttest_is_stricter_than_the_paired_ttest():
    a = np.array([0.95, 0.97, 0.96, 0.99, 0.94])
    b = np.array([0.94, 0.94, 0.95, 0.95, 0.94])

    uncorrected = corrected_resampled_ttest(a, b, test_train_ratio=0)

    assert uncorrected == pytest.approx(stats.ttest_rel(a, b).pvalue)
    assert corrected_resampled_ttest(a, b) > uncorrected
    assert corrected_resampled_ttest(a, a) == 1.0
