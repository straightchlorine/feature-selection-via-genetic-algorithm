"""Cross-validated accuracy evaluator.

Fitness from the training data alone, so no validation set has to be held out.
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold

from fsga.evaluators.accuracy_evaluator import AccuracyEvaluator
from fsga.evaluators.evaluator import Evaluator


class CVAccuracyEvaluator(Evaluator):
    """Evaluates chromosome fitness as mean accuracy over stratified folds.

    The folds are fixed at construction, so all chromosomes are compared on the
    same splits, and each distinct chromosome is trained only once.

    Example:
        >>> model = ModelWrapper('rf', random_state=42)
        >>> evaluator = CVAccuracyEvaluator(X_train, y_train, model)
        >>> fitness = evaluator.evaluate(np.array([1, 0, 1, 1]))
    """

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model,
        n_splits: int = 5,
        random_state: int = 42,
    ):
        """Initialize cross-validated accuracy evaluator.

        Args:
            X_train: Training features (never pass test data here)
            y_train: Training labels
            model: sklearn-compatible classifier (e.g., ModelWrapper)
            n_splits: Number of stratified folds
            random_state: Seed for the fold assignment
        """
        folds = StratifiedKFold(n_splits, shuffle=True, random_state=random_state)
        self._folds = [
            AccuracyEvaluator(
                X_train[fit], y_train[fit], X_train[held], y_train[held], model
            )
            for fit, held in folds.split(X_train, y_train)
        ]
        self._scores: dict[bytes, float] = {}

    def evaluate(self, chromosome: np.ndarray) -> float:
        """Evaluate fitness of chromosome.

        Args:
            chromosome: Binary array (1=include feature, 0=exclude)

        Returns:
            float: Mean held-out accuracy over the folds (0.0 if no features selected)
        """
        key = chromosome.tobytes()
        if key not in self._scores:
            self._scores[key] = float(
                np.mean([fold.evaluate(chromosome) for fold in self._folds])
            )

        return self._scores[key]
