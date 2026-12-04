import math
import random
from dataclasses import dataclass, field


def bst_expect_length(n: int) -> float:
    if n <= 1:
        return 0
    if n == 2:
        return 1
    return 2 * (math.log(n - 1) + 0.5772156649) - (2 * (n - 1) / n)


@dataclass
class IsolationTree:
    """The isolation tree.

    Note:
        The isolation tree is a proper(full) binary tree, which has either 0 or 2 children.
    """

    max_height: int
    """The maximum height of the tree."""
    random_seed: int | None = None
    """Controls feature selection, split values, and derived child seeds."""
    sample_size_: int | None = field(default=None, init=False)
    """The sample size."""
    feature_num_: int | None = field(default=None, init=False)
    """The number of features at each sample."""
    left_: IsolationTree | None = field(default=None, init=False)
    """The left child of the tree."""
    right_: IsolationTree | None = field(default=None, init=False)
    """The right child of the tree."""
    split_at_: int | None = field(default=None, init=False)
    """The index of feature which is used to split the tree's samples into children."""
    split_value_: float | None = field(default=None, init=False)
    """The value of split_at feature that use to split samples"""

    def __post_init__(self) -> None:
        if self.max_height < 0:
            msg = f"The max height of {self.__class__.__name__} must >= 0, got {self.max_height}"
            raise ValueError(msg)

    def fit(self, samples: list[list[float]]) -> IsolationTree:
        """Fit the isolation tree, preserving the previous result on failure.

        Args:
            samples: Non-empty, equally sized rows of finite numeric features.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If `max_height` is negative or `samples` is invalid.
        """
        if self.max_height < 0:
            msg = f"The max height of {self.__class__.__name__} must >= 0, got {self.max_height}"
            raise ValueError(msg)
        _validate_dataset(samples)
        return self._fit_validated(samples, random.Random(self.random_seed))

    def get_sample_path_length(self, sample: list[float]) -> float:
        """Get the sample's path length to the external(leaf) node.

        Args:
            sample: A sample with finite numeric values and the fitted feature dimension.

        Returns:
            The path length of the sample.

        Raises:
            ValueError: If the model is unfitted or `sample` is invalid.
        """
        if self.sample_size_ is None or self.feature_num_ is None:
            msg = "The model is not fitted yet"
            raise ValueError(msg)
        _validate_point(sample, self.feature_num_)
        return self._path_length(sample)

    def is_external_node(self) -> bool:
        """The tree node is external(leaf) node or not."""
        return bool(self.left_ is None and self.right_ is None)

    def _fit_validated(self, samples: list[list[float]], rng: random.Random) -> IsolationTree:
        sample_size = len(samples)
        feature_num = len(samples[0])
        if self.max_height == 0 or sample_size == 1:
            left_itree, right_itree, split_at, split_value = None, None, None, None
        else:
            left_itree, right_itree, split_at, split_value = self._build_children(samples, feature_num, rng)
        self.sample_size_ = sample_size
        self.feature_num_ = feature_num
        self.left_, self.right_ = left_itree, right_itree
        self.split_at_, self.split_value_ = split_at, split_value
        return self

    def _path_length(self, sample: list[float]) -> float:
        if self.is_external_node():
            assert self.sample_size_ is not None
            return bst_expect_length(self.sample_size_)

        assert self.split_at_ is not None
        assert self.split_value_ is not None
        if sample[self.split_at_] < self.split_value_:
            assert self.left_ is not None
            return 1 + self.left_._path_length(sample)
        assert self.right_ is not None
        return 1 + self.right_._path_length(sample)

    def _build_children(
        self,
        samples: list[list[float]],
        feature_num: int,
        rng: random.Random,
    ) -> tuple[IsolationTree | None, IsolationTree | None, int | None, float | None]:
        split_at_list = list(range(feature_num))
        rng.shuffle(split_at_list)
        for split_at in split_at_list:
            split_at_feature_values = [sample[split_at] for sample in samples]
            split_at_min, split_at_max = min(split_at_feature_values), max(split_at_feature_values)
            if split_at_min == split_at_max:
                continue
            split_value = self._sample_split_value(split_at_min, split_at_max, rng)
            left_samples, right_samples = self._get_sub_samples_by_split(samples, split_at, split_value)
            # Keep proper binary tree property: every internal node has exactly two children.
            if len(left_samples) > 0 and len(right_samples) > 0:
                # Derive separate child streams so the root seed controls every split,
                # without sharing mutable RNG state or falling back to system entropy.
                left_seed = rng.getrandbits(64)
                right_seed = rng.getrandbits(64)
                left_itree = IsolationTree(max_height=self.max_height - 1, random_seed=left_seed)._fit_validated(
                    left_samples, random.Random(left_seed)
                )
                right_itree = IsolationTree(max_height=self.max_height - 1, random_seed=right_seed)._fit_validated(
                    right_samples, random.Random(right_seed)
                )
                return left_itree, right_itree, split_at, split_value
        # Cannot split the samples by any feature.
        return None, None, None, None

    @staticmethod
    def _sample_split_value(low: float, high: float, rng: random.Random) -> float:
        """Draw a uniform split threshold in `[low, high]` without overflowing wide spans."""
        u = rng.random()
        span = high - low
        if math.isfinite(span):
            return low + span * u
        return low * (1.0 - u) + high * u

    @staticmethod
    def _get_sub_samples_by_split(
        samples: list[list[float]],
        split_at: int,
        split_value: float,
    ) -> tuple[list[list[float]], list[list[float]]]:
        left_samples: list[list[float]] = []
        right_samples: list[list[float]] = []
        for sample in samples:
            if sample[split_at] < split_value:
                left_samples.append(sample)
            else:
                right_samples.append(sample)
        return left_samples, right_samples


@dataclass
class IsolationForest:
    """Isolation Forest.

    Examples:
        >>> from toyml.ensemble import IsolationForest
        >>> dataset = [[-1.1], [0.3], [0.5], [100.0]]
        >>> IsolationForest(n_itree=100, max_samples=4, random_seed=42).fit_predict(dataset)
        [1, 1, 1, -1]

    References:
        Liu, Fei Tony, Kai Ming Ting, and Zhi-Hua Zhou. "Isolation forest."
        2008 eighth ieee international conference on data mining. IEEE, 2008.
    """

    n_itree: int = 100
    """The number of isolation trees in the ensemble."""
    max_samples: int | None = None
    """The number of samples to draw from X to train each base estimator."""
    score_threshold: float = 0.5
    """The score threshold that is used to define outlier:
    If sample's anomaly score > score_threshold, then the sample is detected as outlier(predict return -1);
    otherwise, the sample is normal(predict return 1)"""
    random_seed: int | None = None
    """Each fit uses a fresh generator. An integer seed reproduces the forest."""
    max_samples_: int | None = field(default=None, init=False)
    """The actual sample count used by each fitted tree."""
    itrees_: list[IsolationTree] = field(default_factory=list, init=False)
    """The isolation trees in the forest."""

    def fit(self, dataset: list[list[float]]) -> IsolationForest:
        """Fit the isolation forest model.

        A failed fit preserves the previous fitted result.

        Args:
            dataset: One sample per row, with at least two rows. Each row must have
                the same positive number of features, all with finite numeric values.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If the dataset or model parameters are invalid.
        """
        self._validate_fit(dataset)
        max_samples = len(dataset) if self.max_samples is None else min(self.max_samples, len(dataset))
        itrees = self._fit_itrees(dataset, max_samples, random.Random(self.random_seed))
        self.max_samples_, self.itrees_ = max_samples, itrees
        return self

    def score(self, sample: list[float]) -> float:
        """Predict the sample's anomaly score.

        Args:
            sample: A sample with finite numeric values and the same number of
                features as the training samples.

        Returns:
            The anomaly score.

        Raises:
            ValueError: If the model is unfitted or `sample` is invalid.
        """
        if self.max_samples_ is None or not self.itrees_:
            msg = "The model is not fitted yet"
            raise ValueError(msg)
        dimension = self.itrees_[0].feature_num_
        assert dimension is not None
        _validate_point(sample, dimension)
        itree_path_lengths = [itree._path_length(sample) for itree in self.itrees_]
        expect_path_length = sum(itree_path_lengths) / len(itree_path_lengths)
        score: float = 2 ** (-expect_path_length / bst_expect_length(self.max_samples_))
        return score

    def predict(self, sample: list[float]) -> int:
        """Predict whether the sample is an outlier.

        Args:
            sample: A sample with finite numeric values and the same number of
                features as the training samples.

        Returns:
            Outlier: -1; Normal: 1.

        Raises:
            ValueError: If the model is unfitted, `sample` is invalid, or
                `score_threshold` is not finite.
        """
        score = self.score(sample)
        if not _is_finite(self.score_threshold):
            msg = "score_threshold must be a finite numeric value"
            raise ValueError(msg)
        if score > self.score_threshold:
            return -1
        return 1

    def fit_predict(self, dataset: list[list[float]]) -> list[int]:
        """Fit the model and predict outlier labels for each training sample."""
        self.fit(dataset)
        return [self.predict(sample) for sample in dataset]

    def _fit_itrees(self, dataset: list[list[float]], max_samples: int, rng: random.Random) -> list[IsolationTree]:
        return [self._fit_itree(dataset, max_samples, rng) for _ in range(self.n_itree)]

    def _fit_itree(self, dataset: list[list[float]], max_samples: int, rng: random.Random) -> IsolationTree:
        samples = rng.sample(dataset, max_samples)
        itree_max_height = math.ceil(math.log2(len(samples)))
        # Reusing the forest seed for every tree repeats split decisions on a full sample.
        # Derived seeds preserve both reproducibility and diversity between trees.
        tree_seed = rng.getrandbits(64)
        return IsolationTree(max_height=itree_max_height, random_seed=tree_seed)._fit_validated(
            samples, random.Random(tree_seed)
        )

    def _validate_fit(self, dataset: list[list[float]]) -> None:
        if self.n_itree < 1:
            msg = "n_itree must be at least 1"
            raise ValueError(msg)
        if self.max_samples is not None and self.max_samples < 2:
            msg = "max_samples must be at least 2"
            raise ValueError(msg)
        if not _is_finite(self.score_threshold):
            msg = "score_threshold must be a finite numeric value"
            raise ValueError(msg)
        if len(dataset) < 2:
            msg = "IsolationForest requires at least two samples to fit"
            raise ValueError(msg)
        _validate_dataset(dataset)


def _validate_dataset(dataset: list[list[float]]) -> None:
    if not dataset or not dataset[0]:
        msg = "The dataset must contain at least one sample and one feature"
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


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except TypeError, OverflowError:  # Non-numeric or an integer too large for a float.
        return False
