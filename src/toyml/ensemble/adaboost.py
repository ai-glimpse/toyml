import abc
import math
from dataclasses import dataclass, field
from enum import Enum
from itertools import pairwise


class BaseWeakLearner(abc.ABC):
    """A learner that fits weighted samples and predicts binary labels."""

    @abc.abstractmethod
    def fit(self, dataset: list[list[float]], weights: list[float], labels: list[int]) -> BaseWeakLearner:
        raise NotImplementedError

    @abc.abstractmethod
    def predict(self, x: list[float]) -> int:
        raise NotImplementedError

    def get_predict_labels(self) -> list[int]:
        raise NotImplementedError

    def get_error_rate(self) -> float:
        raise NotImplementedError


@dataclass
class AdaBoost:
    """The implementation of AdaBoost algorithm.

    Examples:
        >>> from toyml.ensemble.adaboost import AdaBoost, OneDimensionClassifier
        >>> dataset = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
        >>> labels = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]
        >>> ada = AdaBoost(weak_learner=OneDimensionClassifier, n_weak_learner=3).fit(dataset, labels)
        >>> print(f"Training dataset error rate: {ada.training_error_rate_}")
        Training dataset error rate: 0.0
        >>> test_sample = [1.5]
        >>> print(f"The label of {test_sample} is {ada.predict(test_sample)}")
        The label of [1.5] is 1

    References:
        1. Li Hang
        2. Zhou Zhihua
    """

    type _Ensemble = list[tuple[float, BaseWeakLearner]]

    weak_learner: type[BaseWeakLearner]
    """A no-argument learner class implementing weighted fit and binary predict."""
    n_weak_learner: int = 5
    """Maximum number of boosting rounds."""
    predict_labels_: list[int] | None = field(default=None, init=False)
    """Predictions for the training samples, in input order."""
    training_error_rate_: float | None = field(default=None, init=False)
    """Unweighted error rate of the fitted ensemble on the training samples."""

    _ensemble: _Ensemble = field(default_factory=list, init=False)
    _n_features: int = field(default=0, init=False)

    def fit(self, dataset: list[list[float]], labels: list[int]) -> AdaBoost:
        """Fit binary classifiers sequentially, preserving the previous result on failure.

        Args:
            dataset: Non-empty, equally sized rows of finite numeric features.
            labels: One binary label (-1 or +1) per row.

        Returns:
            The fitted instance.

        Raises:
            ValueError: If inputs or predictions are invalid, or the first learner
                has weighted error at least 0.5, or sample weights underflow.
        """
        self._validate_fit(dataset, labels)
        ensemble = self._boost(dataset, labels)
        predictions = [self._vote(point, ensemble) for point in dataset]
        error = sum(actual != predicted for actual, predicted in zip(labels, predictions, strict=True)) / len(labels)

        self._ensemble, self._n_features = ensemble, len(dataset[0])
        self.predict_labels_, self.training_error_rate_ = predictions, error
        return self

    def predict(self, x: list[float]) -> int:
        """Return the weighted majority label; a zero vote chooses +1.

        Raises:
            ValueError: If unfitted, or the query or a learner's prediction is invalid.
        """
        if not self._ensemble:
            msg = "The model is not fitted yet"
            raise ValueError(msg)
        _validate_point(x, self._n_features)
        return self._vote(x, self._ensemble)

    def _boost(self, dataset: list[list[float]], labels: list[int]) -> _Ensemble:
        """Train learners against the evolving sample distribution."""
        weights = [1.0 / len(labels)] * len(labels)
        ensemble: AdaBoost._Ensemble = []
        for _ in range(self.n_weak_learner):
            model = self.weak_learner().fit(dataset, weights.copy(), labels)
            predictions = [model.predict(point) for point in dataset]
            _validate_labels(predictions)
            wrong_weight = math.fsum(
                weight
                for weight, actual, predicted in zip(weights, labels, predictions, strict=True)
                if actual != predicted
            )
            error = wrong_weight / math.fsum(weights)
            if error >= 0.5 or math.isclose(error, 0.5, rel_tol=0.0, abs_tol=1e-15):
                if not ensemble:
                    msg = "Weak learner error rate must be less than 0.5 to fit AdaBoost"
                    raise ValueError(msg)
                break
            if error == 0:
                # A perfect learner's limiting vote dominates every earlier learner.
                return [(1.0, model)]
            alpha = 0.5 * (math.log1p(-error) - math.log(error))
            ensemble.append((alpha, model))
            if len(ensemble) < self.n_weak_learner:
                weights = self._update_weights(weights, labels, predictions, error)
        return ensemble

    @staticmethod
    def _update_weights(weights: list[float], labels: list[int], predictions: list[int], error: float) -> list[float]:
        """Apply the normalized exponential update: half the mass on each error group.

        Substituting alpha = log((1-error)/error)/2 gives these two factors,
        avoiding exponentials and their rounding near a repeated learner's error of 0.5.
        """
        updated = [
            weight / (2 * error if actual != predicted else 2 * (1 - error))
            for weight, actual, predicted in zip(weights, labels, predictions, strict=True)
        ]
        total = math.fsum(updated)
        normalized = [weight / total for weight in updated]
        if any(weight == 0 for weight in normalized):
            msg = "Sample weights underflowed; reduce n_weak_learner"
            raise ValueError(msg)
        return normalized

    @staticmethod
    def _vote(point: list[float], ensemble: _Ensemble) -> int:
        predictions = [model.predict(point) for _, model in ensemble]
        _validate_labels(predictions)
        score = math.fsum(alpha * predicted for (alpha, _), predicted in zip(ensemble, predictions, strict=True))
        return 1 if score >= 0 else -1

    def _validate_fit(self, dataset: list[list[float]], labels: list[int]) -> None:
        _validate_training_data(dataset, labels)
        if self.n_weak_learner < 1:
            msg = "n_weak_learner must be at least 1"
            raise ValueError(msg)


def _validate_training_data(dataset: list[list[float]], labels: list[int]) -> None:
    if not dataset or not dataset[0]:
        msg = "The dataset must contain at least one sample and one feature"
        raise ValueError(msg)
    if len(dataset) != len(labels):
        msg = "Each sample must have one label"
        raise ValueError(msg)
    for point in dataset:
        _validate_point(point, len(dataset[0]))
    _validate_labels(labels)


def _validate_point(point: list[float], dimension: int) -> None:
    if len(point) != dimension:
        msg = "All samples must have the same dimension"
        raise ValueError(msg)
    if not all(_is_finite(value) for value in point):
        msg = "Features must be finite numeric values"
        raise ValueError(msg)


def _validate_labels(labels: list[int]) -> None:
    if any(label not in (-1, 1) for label in labels):
        msg = "Labels and predictions must be -1 or +1"
        raise ValueError(msg)


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except TypeError, OverflowError:  # Non-numeric or an integer too large for a float.
        return False


@dataclass
class OneDimensionClassifier(BaseWeakLearner):
    """Binary classifier with one dimension feature.

    Ref: Li Hang, 1 ed, E8.1.3
    """

    # Keep Enum's existing string representation for compatibility.
    class SignMode(str, Enum):  # noqa: D106, UP042
        POS_NEG = "POS_NEG"
        NEG_POS = "NEG_POS"

    _sign_mode: SignMode = field(default=SignMode.POS_NEG, init=False)
    _best_cut: float | None = field(default=None, init=False)
    error_rate_: float = field(default=math.inf, init=False)
    predict_labels_: list[int] | None = field(default=None, init=False)

    def fit(
        self,
        dataset: list[list[float]],
        weights: list[float],
        labels: list[int],
    ) -> OneDimensionClassifier:
        """Minimize weighted binary error using only the first feature.

        Weights must be finite, non-negative and have positive total mass; they
        are normalized internally. Failed fits preserve the previous result.
        """
        sign_mode, cut, error = self.get_best_cut(dataset, weights, labels)
        predictions = [self._classify(point[0], cut, sign_mode) for point in dataset]
        self._sign_mode, self._best_cut = sign_mode, cut
        self.error_rate_, self.predict_labels_ = error, predictions
        return self

    def predict(self, x: list[float]) -> int:
        """Classify by the first feature; equality with the threshold goes left."""
        if self._best_cut is None:
            msg = "The model is not fitted yet"
            raise ValueError(msg)
        if not x:
            msg = "A sample must have at least one feature"
            raise ValueError(msg)
        _validate_point(x, len(x))
        return self._classify(x[0], self._best_cut, self._sign_mode)

    @staticmethod
    def _classify(value: float, cut: float, sign_mode: SignMode) -> int:
        left_label = 1 if sign_mode == OneDimensionClassifier.SignMode.POS_NEG else -1
        return left_label if value <= cut else -left_label

    def get_error_rate(self) -> float:
        """Get the error rate of the training dataset."""
        if self.predict_labels_ is None:
            msg = "The model is not fitted yet!"
            raise ValueError(msg)
        return self.error_rate_

    def get_predict_labels(self) -> list[int]:
        """Get the prediction labels of the training dataset."""
        if self.predict_labels_ is None:
            msg = "The model is not fitted yet!"
            raise ValueError(msg)
        return self.predict_labels_.copy()

    @staticmethod
    def _get_candidate_cuts(points: list[float]) -> list[float]:
        """Split adjacent distinct values, then consider both constant predictions."""
        cuts = []
        for left, right in pairwise(sorted(set(points))):
            midpoint = left / 2 + right / 2
            # Rounding must not move the right observation onto the left side.
            cuts.append(midpoint if left <= midpoint < right else left)
        return [*cuts, math.inf]

    def get_best_cut(
        self,
        dataset: list[list[float]],
        weights: list[float],
        labels: list[int],
    ) -> tuple[SignMode, float, float]:
        """Return direction, threshold and minimum normalized weighted error.

        Ties choose the first candidate: increasing internal thresholds, then
        the constant threshold; POS_NEG precedes NEG_POS at each threshold.
        """
        _validate_training_data(dataset, labels)
        weights = self._normalized_weights(weights, len(labels))
        points = [point[0] for point in dataset]
        # shortcut: enumerate O(n²) predictions; use a sorted weight scan for large datasets.
        candidates = (
            (mode, cut, self._get_cut_error_rate(cut, points, weights, labels, mode))
            for cut in self._get_candidate_cuts(points)
            for mode in self.SignMode
        )
        return min(candidates, key=lambda candidate: candidate[2])

    def _get_cut_error_rate(
        self,
        cut: float,
        points: list[float],
        weights: list[float],
        labels: list[int],
        sign_mode: SignMode,
    ) -> float:
        return math.fsum(
            weight
            for value, weight, label in zip(points, weights, labels, strict=True)
            if self._classify(value, cut, sign_mode) != label
        )

    @staticmethod
    def _normalized_weights(weights: list[float], sample_count: int) -> list[float]:
        if len(weights) != sample_count or not all(_is_finite(weight) and weight >= 0 for weight in weights):
            msg = "Each sample must have one finite, non-negative weight"
            raise ValueError(msg)
        scale = max(weights)
        if scale == 0:
            msg = "Weights must have positive total mass"
            raise ValueError(msg)
        scaled = [weight / scale for weight in weights]
        total = math.fsum(scaled)
        return [weight / total for weight in scaled]


if __name__ == "__main__":
    dataset_demo: list[list[float]] = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
    labels_demo: list[int] = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]
    ada = AdaBoost(weak_learner=OneDimensionClassifier, n_weak_learner=3).fit(dataset_demo, labels_demo)
    print(f"Training dataset prediction labels: {ada.predict_labels_}")
    print(f"Training dataset error rate: {ada.training_error_rate_}")
    test_sample = [1.5]
    print(f"The label of {test_sample} is {ada.predict(test_sample)}")
