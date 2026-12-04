import math
import statistics
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field


@dataclass
class BaseNaiveBayes(ABC):
    """Base class for Naive Bayes classifiers."""

    labels_: list[int] = field(default_factory=list, init=False)
    """Sorted unique class labels observed during training."""
    class_count_: int = field(default=0, init=False)
    """Number of unique classes observed during training."""
    class_prior_: dict[int, float] = field(default_factory=dict, init=False)
    """Class prior probabilities estimated from training label frequencies."""
    _n_features: int = field(default=0, init=False)

    @abstractmethod
    def fit(self, dataset: list[list[float]], labels: list[int]) -> BaseNaiveBayes:
        """Fit the classifier on labeled training samples."""
        raise NotImplementedError

    def predict(self, sample: list[float]) -> int:
        """Predict the most probable class label for a single sample.

        Args:
            sample: Finite numeric features with the same width as a training row.

        Returns:
            The class label with the highest log posterior probability. Ties
            choose the smallest class label.

        Raises:
            ValueError: If the model is unfitted, the sample is invalid, or all
                classes assign zero probability to the sample.
        """
        class_log_posteriors = self.predict_log_proba(sample, normalization=True)
        return max(class_log_posteriors, key=class_log_posteriors.__getitem__)

    def predict_proba(self, sample: list[float], normalization: bool = True) -> dict[int, float]:
        """Predict class probabilities for a single sample.

        Args:
            sample: Finite numeric features with the same width as a training row.
            normalization: Whether to normalize into posterior probabilities.
                If False, return unnormalized joint probabilities (or densities
                for Gaussian features).

        Returns:
            Posterior probabilities by class label when normalized; otherwise,
            unnormalized joint probabilities or densities.

        Raises:
            ValueError: If the model is unfitted, the sample is invalid, or
                normalization cannot divide by zero total evidence.
        """
        class_log_probs = self.predict_log_proba(sample, normalization)
        return {label: math.exp(log_prob) for label, log_prob in class_log_probs.items()}

    def predict_log_proba(self, sample: list[float], normalization: bool = True) -> dict[int, float]:
        """Predict log probabilities for a single sample.

        Args:
            sample: Finite numeric features with the same width as a training row.
            normalization: Whether to normalize into log posterior probabilities.
                If False, return unnormalized joint log probabilities (or log
                densities for Gaussian features).

        Returns:
            Log posterior probabilities by class label when normalized;
            otherwise, unnormalized joint log probabilities or log densities.

        Raises:
            ValueError: If the model is unfitted, the sample is invalid, or
                normalization cannot divide by zero total evidence.
        """
        if not self.class_prior_:
            msg = "The model is not fitted yet"
            raise ValueError(msg)
        self._validate_sample(sample)
        class_log_likelihoods = self._log_likelihood(sample)
        class_log_joint_probs = {
            label: class_log_likelihoods[label] + math.log(self.class_prior_[label]) for label in self.labels_
        }
        if not normalization:
            return class_log_joint_probs
        # Log-sum-exp normalization avoids underflow in the evidence sum.
        max_log_joint = max(class_log_joint_probs.values())
        if math.isinf(max_log_joint):
            msg = "All classes have zero probability for the given sample"
            raise ValueError(msg)
        log_evidence = max_log_joint + math.log(
            math.fsum(math.exp(log_joint - max_log_joint) for log_joint in class_log_joint_probs.values()),
        )
        return {label: log_joint - log_evidence for label, log_joint in class_log_joint_probs.items()}

    @abstractmethod
    def _log_likelihood(self, sample: list[float]) -> dict[int, float]:
        raise NotImplementedError

    def _validate_sample(self, sample: list[float]) -> None:
        _validate_point(sample, self._n_features)

    @staticmethod
    def _fit_priors(
        dataset: list[list[float]],
        labels: list[int],
    ) -> tuple[list[int], dict[int, float], dict[int, list[list[float]]]]:
        """Validate training inputs and group rows by sorted class label."""
        _validate_training_data(dataset, labels)
        counts = Counter(labels)
        sorted_labels = sorted(counts)
        n_samples = len(dataset)
        priors = {label: counts[label] / n_samples for label in sorted_labels}
        grouped: dict[int, list[list[float]]] = {label: [] for label in sorted_labels}
        for sample, label in zip(dataset, labels, strict=True):
            grouped[label].append(sample)
        return sorted_labels, priors, grouped

    def _publish_base_state(self, labels: list[int], priors: dict[int, float], n_features: int) -> None:
        self.labels_ = labels
        self.class_count_ = len(labels)
        self.class_prior_ = priors
        self._n_features = n_features


@dataclass
class GaussianNaiveBayes(BaseNaiveBayes):
    """Gaussian Naive Bayes classification algorithm implementation.

    Examples:
        >>> from toyml.classification import GaussianNaiveBayes
        >>> labels = [0, 0, 0, 0, 1, 1, 1, 1]
        >>> dataset = [
        ...     [6.00, 180, 12],
        ...     [5.92, 190, 11],
        ...     [5.58, 170, 12],
        ...     [5.92, 165, 10],
        ...     [5.00, 100, 6],
        ...     [5.50, 150, 8],
        ...     [5.42, 130, 7],
        ...     [5.75, 150, 9],
        ... ]
        >>> clf = GaussianNaiveBayes().fit(dataset, labels)
        >>> clf.predict([6.00, 130, 8])
        1
    """

    unbiased_variance: bool = True
    """Whether to use the unbiased sample variance (ddof=1) or population variance (ddof=0)."""
    var_smoothing: float = 1e-9
    """Portion of the largest feature variance added to all class variances for numerical stability."""
    means_: dict[int, list[float]] = field(default_factory=dict, init=False)
    """Feature means per class."""
    variances_: dict[int, list[float]] = field(default_factory=dict, init=False)
    """Smoothed feature variances per class."""
    epsilon_: float = field(default=0.0, init=False)
    """Additive variance smoothing term computed during training."""

    def fit(self, dataset: list[list[float]], labels: list[int]) -> GaussianNaiveBayes:
        """Fit class priors, means, and smoothed variances.

        A failed fit preserves the previous fitted result.

        Args:
            dataset: Non-empty, equally sized rows of finite numeric features.
            labels: One integer class label per row.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If inputs or hyperparameters are invalid, or any smoothed
                feature variance is non-positive or exceeds the floating-point range.
        """
        if not _is_finite(self.var_smoothing) or self.var_smoothing < 0:
            msg = "var_smoothing must be finite and non-negative"
            raise ValueError(msg)
        sorted_labels, priors, grouped = self._fit_priors(dataset, labels)

        max_variance = max(self._variance(column) for column in zip(*dataset, strict=True))
        epsilon = self.var_smoothing * max_variance
        if not math.isfinite(epsilon):
            msg = "Variance exceeds the floating-point range"
            raise ValueError(msg)

        means: dict[int, list[float]] = {}
        variances: dict[int, list[float]] = {}
        for label in sorted_labels:
            class_samples = grouped[label]
            means[label] = [float(statistics.mean(column)) for column in zip(*class_samples, strict=True)]
            class_variances = [self._variance(column) + epsilon for column in zip(*class_samples, strict=True)]
            if any(not math.isfinite(variance) for variance in class_variances):
                msg = "Variance exceeds the floating-point range"
                raise ValueError(msg)
            if any(variance <= 0.0 for variance in class_variances):
                msg = "Feature variance must be positive; increase var_smoothing or provide varying samples"
                raise ValueError(msg)
            variances[label] = class_variances

        self._publish_base_state(sorted_labels, priors, len(dataset[0]))
        self.epsilon_, self.means_, self.variances_ = epsilon, means, variances
        return self

    def _log_likelihood(self, sample: list[float]) -> dict[int, float]:
        log_2pi = math.log(2 * math.pi)
        class_log_likelihoods: dict[int, float] = {}
        for label in self.labels_:
            terms = []
            for value, mean, variance in zip(sample, self.means_[label], self.variances_[label], strict=True):
                # Scale before squaring to avoid premature overflow or underflow.
                z = (value - mean) / math.sqrt(variance)
                terms.append(-0.5 * (log_2pi + math.log(variance) + z * z))
            class_log_likelihoods[label] = math.fsum(terms)
        return class_log_likelihoods

    def _variance(self, values: tuple[float, ...]) -> float:
        try:
            if self.unbiased_variance:
                return float(statistics.variance(values)) if len(values) > 1 else 0.0
            return float(statistics.pvariance(values))
        except OverflowError as exc:
            msg = "Variance exceeds the floating-point range"
            raise ValueError(msg) from exc


@dataclass
class MultinomialNaiveBayes(BaseNaiveBayes):
    """Multinomial Naive Bayes classifier for non-negative count features.

    Examples:
        >>> import random
        >>> from toyml.classification import MultinomialNaiveBayes
        >>> rng = random.Random(0)
        >>> dataset = [[rng.randint(0, 5) for _ in range(100)] for _ in range(6)]
        >>> labels = [1, 2, 3, 4, 5, 6]
        >>> clf = MultinomialNaiveBayes().fit(dataset, labels)
        >>> clf.predict(dataset[2])
        3
    """

    alpha: float = 1.0
    """Additive (Laplace/Lidstone) smoothing parameter."""
    class_feature_count_: dict[int, list[float]] = field(default_factory=dict, init=False)
    """Smoothed feature counts per class."""
    class_feature_log_prob_: dict[int, list[float]] = field(default_factory=dict, init=False)
    """Feature conditional log probabilities per class."""

    def fit(self, dataset: list[list[float]], labels: list[int]) -> MultinomialNaiveBayes:
        """Fit class priors and smoothed multinomial feature log probabilities.

        A failed fit preserves the previous fitted result.

        Args:
            dataset: Non-empty, equally sized rows of finite non-negative counts.
            labels: One integer class label per row.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If `alpha` is negative or non-finite, features are invalid
                or negative, or smoothed counts for a class sum to zero or overflow.
        """
        if not _is_finite(self.alpha) or self.alpha < 0:
            msg = "alpha must be finite and non-negative"
            raise ValueError(msg)
        sorted_labels, priors, grouped = self._fit_priors(dataset, labels)
        if any(value < 0 for row in dataset for value in row):
            msg = "Multinomial features must be non-negative"
            raise ValueError(msg)

        feature_counts: dict[int, list[float]] = {}
        feature_log_probs: dict[int, list[float]] = {}
        for label in sorted_labels:
            counts = [
                _finite_sum((*column, self.alpha), "Feature counts exceed the floating-point range")
                for column in zip(*grouped[label], strict=True)
            ]
            total = _finite_sum(counts, "Feature counts exceed the floating-point range")
            if total <= 0.0:
                msg = "Total smoothed feature count for each class must be positive"
                raise ValueError(msg)
            log_total = math.log(total)
            feature_counts[label] = counts
            feature_log_probs[label] = [math.log(count) - log_total if count > 0.0 else -math.inf for count in counts]

        self._publish_base_state(sorted_labels, priors, len(dataset[0]))
        self.class_feature_count_, self.class_feature_log_prob_ = feature_counts, feature_log_probs
        return self

    def _validate_sample(self, sample: list[float]) -> None:
        super()._validate_sample(sample)
        if any(value < 0 for value in sample):
            msg = "Multinomial features must be non-negative"
            raise ValueError(msg)

    def _log_likelihood(self, sample: list[float]) -> dict[int, float]:
        class_log_likelihoods: dict[int, float] = {}
        for label in self.labels_:
            # Skip zero-count features so 0 * (-inf) never turns into NaN when alpha=0.
            terms = [
                value * log_prob
                for value, log_prob in zip(sample, self.class_feature_log_prob_[label], strict=True)
                if value != 0
            ]
            class_log_likelihoods[label] = math.fsum(terms)
        return class_log_likelihoods


@dataclass
class CategoricalNaiveBayes(BaseNaiveBayes):
    """Categorical Naive Bayes classifier for discrete numeric feature values.

    Examples:
        >>> import random
        >>> from toyml.classification import CategoricalNaiveBayes
        >>> rng = random.Random(0)
        >>> dataset = [[rng.randint(0, 5) for _ in range(100)] for _ in range(6)]
        >>> labels = [1, 2, 3, 4, 5, 6]
        >>> clf = CategoricalNaiveBayes().fit(dataset, labels)
        >>> clf.predict(dataset[2])
        3
    """

    alpha: float = 1.0
    """Additive (Laplace/Lidstone) smoothing parameter."""
    class_feature_count_: dict[int, dict[int, dict[float, float]]] = field(default_factory=dict, init=False)
    """Smoothed counts indexed by class label, feature index, then feature value."""
    class_feature_log_prob_: dict[int, dict[int, dict[float, float]]] = field(default_factory=dict, init=False)
    """Conditional log probabilities indexed by class label, feature index, then feature value."""

    def fit(self, dataset: list[list[float]], labels: list[int]) -> CategoricalNaiveBayes:
        """Fit class priors and smoothed per-category conditional log probabilities.

        A failed fit preserves the previous fitted result.

        Args:
            dataset: Non-empty, equally sized rows of finite discrete numeric values.
            labels: One integer class label per row.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If `alpha` is negative or non-finite, features are invalid,
                or smoothed counts overflow the floating-point range.
        """
        if not _is_finite(self.alpha) or self.alpha < 0:
            msg = "alpha must be finite and non-negative"
            raise ValueError(msg)
        sorted_labels, priors, grouped = self._fit_priors(dataset, labels)

        template = {
            feature_index: dict.fromkeys(set(column), self.alpha)
            for feature_index, column in enumerate(zip(*dataset, strict=True))
        }
        feature_counts: dict[int, dict[int, dict[float, float]]] = {}
        feature_log_probs: dict[int, dict[int, dict[float, float]]] = {}
        for label in sorted_labels:
            counts = self._dataset_feature_counts(grouped[label], template)
            class_log_probs: dict[int, dict[float, float]] = {}
            for feature_index, value_counts in counts.items():
                total = _finite_sum(value_counts.values(), "Feature counts exceed the floating-point range")
                log_total = math.log(total)
                class_log_probs[feature_index] = {
                    value: math.log(count) - log_total if count > 0.0 else -math.inf
                    for value, count in value_counts.items()
                }
            feature_counts[label] = counts
            feature_log_probs[label] = class_log_probs

        self._publish_base_state(sorted_labels, priors, len(dataset[0]))
        self.class_feature_count_, self.class_feature_log_prob_ = feature_counts, feature_log_probs
        return self

    def _log_likelihood(self, sample: list[float]) -> dict[int, float]:
        class_log_likelihoods: dict[int, float] = {}
        for label in self.labels_:
            # Unseen feature values outside the training vocabulary contribute 0 across all classes.
            terms = [
                self.class_feature_log_prob_[label][feature_index].get(value, 0.0)
                for feature_index, value in enumerate(sample)
            ]
            class_log_likelihoods[label] = math.fsum(terms)
        return class_log_likelihoods

    @staticmethod
    def _dataset_feature_counts(
        dataset: list[list[float]],
        smoothed_feature_counts: dict[int, dict[float, float]],
    ) -> dict[int, dict[float, float]]:
        """Calculate feature counts with additive smoothing."""
        # Each class owns its per-feature counts; numeric keys and counts can be shared.
        feature_value_count = {
            feature_index: counts.copy() for feature_index, counts in smoothed_feature_counts.items()
        }
        for feature_index, column in enumerate(zip(*dataset, strict=True)):
            for value, count in Counter(column).items():
                feature_value_count[feature_index][value] += count
        return feature_value_count


def _validate_training_data(dataset: list[list[float]], labels: list[int]) -> None:
    if not dataset or not dataset[0]:
        msg = "The dataset must contain at least one sample and one feature"
        raise ValueError(msg)
    if len(dataset) != len(labels):
        msg = "Each sample must have one label"
        raise ValueError(msg)
    dimension = len(dataset[0])
    for point in dataset:
        _validate_point(point, dimension)


def _validate_point(point: list[float], dimension: int) -> None:
    if len(point) != dimension:
        msg = "All samples must have the same dimension"
        raise ValueError(msg)
    if not all(_is_finite(value) for value in point):
        msg = "Features must be finite numeric values"
        raise ValueError(msg)


def _finite_sum(values: Iterable[float], message: str) -> float:
    try:
        return math.fsum(values)
    except OverflowError as exc:
        raise ValueError(message) from exc


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except TypeError, OverflowError:  # Non-numeric or an integer too large for a float.
        return False
