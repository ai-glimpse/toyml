import abc
import math
from dataclasses import dataclass, field
from enum import Enum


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
                has weighted error at least 0.5.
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
            error = sum(
                weight
                for weight, actual, predicted in zip(weights, labels, predictions, strict=True)
                if actual != predicted
            )
            if error >= 0.5:
                if not ensemble:
                    msg = "Weak learner error rate must be less than 0.5 to fit AdaBoost"
                    raise ValueError(msg)
                break
            if error == 0:
                ensemble.append((1.0, model))
                break
            alpha = 0.5 * math.log((1 - error) / error)
            ensemble.append((alpha, model))
            weights = self._update_weights(weights, labels, predictions, alpha)
        return ensemble

    @staticmethod
    def _update_weights(weights: list[float], labels: list[int], predictions: list[int], alpha: float) -> list[float]:
        updated = [
            weight * math.exp(-alpha * actual * predicted)
            for weight, actual, predicted in zip(weights, labels, predictions, strict=True)
        ]
        total = sum(updated)
        return [weight / total for weight in updated]

    @staticmethod
    def _vote(point: list[float], ensemble: _Ensemble) -> int:
        predictions = [model.predict(point) for _, model in ensemble]
        _validate_labels(predictions)
        score = sum(alpha * predicted for (alpha, _), predicted in zip(ensemble, predictions, strict=True))
        return 1 if score >= 0 else -1

    def _validate_fit(self, dataset: list[list[float]], labels: list[int]) -> None:
        _validate_training_data(dataset, labels)
        if isinstance(self.n_weak_learner, bool) or not isinstance(self.n_weak_learner, int) or self.n_weak_learner < 1:
            msg = "n_weak_learner must be a positive integer"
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
        msg = "All samples must have the fitted feature dimension"
        raise ValueError(msg)
    if not all(_finite_number(value) for value in point):
        msg = "Features must be finite numeric values"
        raise ValueError(msg)


def _validate_labels(labels: list[int]) -> None:
    if any(isinstance(label, bool) or label not in (-1, 1) for label in labels):
        msg = "Labels and predictions must be -1 or +1"
        raise ValueError(msg)


def _finite_number(value: object) -> bool:
    try:
        return isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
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
        """Fit the one-dimension classifier."""
        # search for the best cut point
        sign_mode, best_cut, best_error_rate = self.get_best_cut(dataset, weights, labels)
        self.error_rate_ = best_error_rate
        self._best_cut = best_cut
        self._sign_mode = sign_mode
        # get labels
        self.predict_labels_ = [0] * len(labels)
        for i, x in enumerate(dataset):
            self.predict_labels_[i] = self.predict(x)
        return self

    def predict(self, x: list[float]) -> int:
        """Predict the label of the input sample."""
        if self._best_cut is None:
            msg = "The model is not fitted yet!"
            raise ValueError(msg)
        if self._sign_mode == "POS_NEG":
            if x[0] <= self._best_cut:
                return 1
            return -1
        if x[0] <= self._best_cut:
            return -1
        return 1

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
        """Get the candidate cuts of the training dataset."""
        min_x_int = math.floor(min(points))
        max_x_int = math.ceil(max(points))
        return [i + 0.5 for i in range(min_x_int, max_x_int)]

    def get_best_cut(
        self,
        dataset: list[list[float]],
        weights: list[float],
        labels: list[int],
    ) -> tuple[SignMode, float, float]:
        """Get the best cut of the training dataset."""
        points = [x[0] for x in dataset]
        candidate_cuts = self._get_candidate_cuts(points)
        # (func_mode, cut, error_rate)
        candidate_cuts_result = []
        for cut in candidate_cuts:
            pos_neg_error_rate = self._get_cut_error_rate(cut, points, weights, labels, self.SignMode.POS_NEG)
            neg_pos_error_rate = self._get_cut_error_rate(cut, points, weights, labels, self.SignMode.NEG_POS)
            candidate_cuts_result.extend(
                [(self.SignMode.POS_NEG, cut, pos_neg_error_rate), (self.SignMode.NEG_POS, cut, neg_pos_error_rate)],
            )

        # sorted by error rate
        best_cut_result = sorted(candidate_cuts_result, key=lambda x: x[2])[0]
        sign_mode, best_cut, best_error_rate = best_cut_result
        return sign_mode, best_cut, best_error_rate

    def _get_cut_error_rate(
        self,
        cut: float,
        points: list[float],
        weights: list[float],
        labels: list[int],
        sign_mode: SignMode,
    ) -> float:
        """Get the error rate of the training dataset."""
        if sign_mode == self.SignMode.POS_NEG:
            error_rate = sum(
                weights[i]
                for i, x in enumerate(points)
                if (x <= cut and labels[i] != 1) or (x > cut and labels[i] != -1)
            )
        else:
            error_rate = sum(
                weights[i]
                for i, x in enumerate(points)
                if (x <= cut and labels[i] != -1) or (x > cut and labels[i] != 1)
            )
        return error_rate


if __name__ == "__main__":
    dataset_demo: list[list[float]] = [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]
    labels_demo: list[int] = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]
    ada = AdaBoost(weak_learner=OneDimensionClassifier, n_weak_learner=3).fit(dataset_demo, labels_demo)
    print(f"Training dataset prediction labels: {ada.predict_labels_}")
    print(f"Training dataset error rate: {ada.training_error_rate_}")
    test_sample = [1.5]
    print(f"The label of {test_sample} is {ada.predict(test_sample)}")
