import logging
import math
import random
import statistics
from dataclasses import dataclass, field
from typing import Literal

from toyml.clustering.kmeans import KMeans

logger = logging.getLogger(__name__)


@dataclass
class ClusterTree:
    """Binary cluster tree node storing sample indices and the cluster centroid.

    The root node represents the whole dataset. Each split attaches two child nodes
    whose sample indices partition their parent's cluster, so the leaf nodes in
    left-to-right order form the final clusters.
    """

    parent: ClusterTree | None = None
    """Parent node."""
    left: ClusterTree | None = None
    """Left child node."""
    right: ClusterTree | None = None
    """Right child node."""
    cluster: list[int] = field(default_factory=list)
    """Dataset sample indices belonging to this node."""
    centroid: list[float] | None = None
    """Mean feature vector of the samples in this node."""

    def is_root(self) -> bool:
        """Return whether this node has no parent."""
        return self.parent is None

    def is_leaf(self) -> bool:
        """Return whether this node has no children."""
        return self.left is None and self.right is None

    def leaf_cluster_nodes(self) -> list[ClusterTree]:
        """Return all leaf nodes in left-to-right order."""
        leaves: list[ClusterTree] = []

        def dfs(node: ClusterTree) -> None:
            if node.is_leaf():
                leaves.append(node)
                return
            if node.left is not None:
                dfs(node.left)
            if node.right is not None:
                dfs(node.right)

        dfs(self)
        return leaves

    def get_clusters(self) -> list[list[int]]:
        """Return copies of all leaf clusters in left-to-right order."""
        return [node.cluster.copy() for node in self.leaf_cluster_nodes()]

    def add_left_child(self, node: ClusterTree) -> ClusterTree:
        """Attach a left child node and link its parent pointer."""
        self.left = node
        node.parent = self
        return self

    def add_right_child(self, node: ClusterTree) -> ClusterTree:
        """Attach a right child node and link its parent pointer."""
        self.right = node
        node.parent = self
        return self


@dataclass
class BisectingKMeans:
    """Bisecting K-means algorithm.

    A divisive hierarchical clustering algorithm that starts with all samples in one
    cluster and repeatedly splits the leaf whose two-way K-means split yields the
    largest reduction in sum of squared errors.

    Examples:
        >>> from toyml.clustering import BisectingKMeans
        >>> dataset = [[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [10.0, 1.0], [10.0, 2.0], [11.0, 1.0]]
        >>> model = BisectingKMeans(k=2, random_seed=42).fit(dataset)
        >>> model.labels_
        [0, 0, 0, 1, 1, 1]
        >>> model.predict([0.0, 1.0])
        0

    There is a `fit_predict` method that can be used to fit and predict.

    Examples:
        >>> from toyml.clustering import BisectingKMeans
        >>> dataset = [[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [10.0, 1.0], [10.0, 2.0], [11.0, 1.0]]
        >>> BisectingKMeans(k=2, random_seed=42).fit_predict(dataset)
        [0, 0, 0, 1, 1, 1]

    Tip: References
        1. Harrington
        2. Tan

    See Also:
      - K-means algorithm: [toyml.clustering.kmeans][kmeans-simple]
    """

    type _SplitCandidate = tuple[float, list[int], list[float], list[int], list[float]]

    k: int
    """The number of clusters, specified by user."""
    max_iter: int = 500
    """The maximum number of Lloyd iterations for each two-way K-means split."""
    tol: float = 1e-5
    """Stop each two-way K-means split when every centroid coordinate moves by at most this amount."""
    centroids_init_method: Literal["random", "kmeans++"] = "random"
    """The initialization method used for each two-way K-means split."""
    random_seed: int | None = None
    """Each fit uses a fresh generator. An integer seed reproduces all two-way splits."""
    distance_metric: Literal["euclidean"] = "euclidean"
    """The distance metric to use. (For now we only support euclidean)."""
    cluster_tree_: ClusterTree | None = field(default=None, init=False)
    """The fitted binary cluster tree."""
    labels_: list[int] = field(default_factory=list, init=False)
    """The cluster labels of the dataset."""

    def fit(self, dataset: list[list[float]]) -> BisectingKMeans:
        """Fit the binary cluster tree and assign each sample to its leaf cluster.

        A failed fit preserves the previous fitted result.

        Args:
            dataset: One sample per row, with at least `k` rows. Each row must have
                the same positive number of features, all with finite numeric values.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If the dataset or model parameters are invalid, or a
                distance exceeds the floating-point range.
        """
        self._validate_fit(dataset)
        root = self._build_tree(dataset, random.Random(self.random_seed))
        labels = self._labels_from_tree(root, len(dataset))
        self.cluster_tree_, self.labels_ = root, labels
        n_clusters = len(root.leaf_cluster_nodes())
        if n_clusters < self.k:
            logger.warning("Found %d clusters, fewer than requested k=%d", n_clusters, self.k)
        return self

    def fit_predict(self, dataset: list[list[float]]) -> list[int]:
        """Fit the model and return the cluster label for each training sample.

        Args:
            dataset: Training samples satisfying the same requirements as
                [`fit`][toyml.clustering.bisecting_kmeans.BisectingKMeans.fit].

        Returns:
            A copy of `labels_` in input row order.

        Raises:
            ValueError: If the dataset or model parameters are invalid, or a
                distance exceeds the floating-point range.
        """
        return self.fit(dataset).labels_.copy()

    def predict(self, point: list[float]) -> int:
        """Assign one sample by traversing the fitted cluster tree to a leaf.

        Args:
            point: A sample with finite numeric values and the same number of
                features as the training samples.

        Returns:
            The leaf cluster's label. If computed floating-point distances to
            a node's two child centroids tie, the left child wins.

        Raises:
            ValueError: If the model is unfitted, the cluster tree is invalid,
                the point is invalid, the distance metric is unsupported, or a
                distance exceeds the floating-point range.
        """
        if self.cluster_tree_ is None or self.cluster_tree_.centroid is None:
            msg = "The model is not fitted yet"
            raise ValueError(msg)
        self._validate_distance_metric()
        self._validate_point(point, len(self.cluster_tree_.centroid))

        node = self.cluster_tree_
        while not node.is_leaf():
            if node.left is None or node.right is None or node.left.centroid is None or node.right.centroid is None:
                msg = "Invalid cluster tree structure"
                raise ValueError(msg)
            dist_left = self._distance(point, node.left.centroid)
            dist_right = self._distance(point, node.right.centroid)
            node = node.left if dist_left <= dist_right else node.right

        return next(label for label, leaf in enumerate(self.cluster_tree_.leaf_cluster_nodes()) if leaf is node)

    def _build_tree(self, dataset: list[list[float]], rng: random.Random) -> ClusterTree:
        """Repeatedly bisect the leaf with the largest SSE reduction until k leaves exist."""
        indices = list(range(len(dataset)))
        root = ClusterTree(cluster=indices, centroid=self._centroid(dataset, indices))

        while len(root.leaf_cluster_nodes()) < self.k:
            best = self._choose_split(dataset, root.leaf_cluster_nodes(), rng)
            if best is None:
                break
            target, left_indices, left_centroid, right_indices, right_centroid = best
            target.add_left_child(ClusterTree(cluster=left_indices, centroid=left_centroid))
            target.add_right_child(ClusterTree(cluster=right_indices, centroid=right_centroid))

        return root

    def _choose_split(
        self,
        dataset: list[list[float]],
        leaves: list[ClusterTree],
        rng: random.Random,
    ) -> tuple[ClusterTree, list[int], list[float], list[int], list[float]] | None:
        """Score each splittable leaf and return the split with the largest positive SSE reduction."""
        best_gain = 0.0
        best_split: tuple[ClusterTree, list[int], list[float], list[int], list[float]] | None = None
        for leaf in leaves:
            if len(leaf.cluster) < 2:
                continue
            candidate = self._bisect(dataset, leaf, rng)
            if candidate is None:
                continue
            gain, left_indices, left_centroid, right_indices, right_centroid = candidate
            if gain > best_gain:
                best_gain = gain
                best_split = (leaf, left_indices, left_centroid, right_indices, right_centroid)
        return best_split

    def _bisect(
        self,
        dataset: list[list[float]],
        node: ClusterTree,
        rng: random.Random,
    ) -> _SplitCandidate | None:
        """Run two-way K-means on one leaf and return its gain and child clusters when valid."""
        cluster_data = [dataset[i] for i in node.cluster]
        kmeans = KMeans(
            k=2,
            max_iter=self.max_iter,
            tol=self.tol,
            centroids_init_method=self.centroids_init_method,
            random_seed=rng.getrandbits(64),
            distance_metric=self.distance_metric,
        ).fit(cluster_data)
        left_local, right_local = kmeans.clusters_[0], kmeans.clusters_[1]
        if not left_local or not right_local:
            return None

        left_indices = [node.cluster[i] for i in left_local]
        right_indices = [node.cluster[i] for i in right_local]
        left_centroid = self._centroid(dataset, left_indices)
        right_centroid = self._centroid(dataset, right_indices)
        centroid_distance = self._distance(left_centroid, right_centroid)
        gain = self._split_gain(len(left_indices), len(right_indices), centroid_distance)
        return gain, left_indices, left_centroid, right_indices, right_centroid

    @staticmethod
    def _split_gain(left_size: int, right_size: int, centroid_distance: float) -> float:
        """Compute sqrt of the SSE reduction without squaring distances.

        By the parallel axis theorem, splitting a cluster into two non-empty subsets
        reduces SSE by `(n1 * n2 / (n1 + n2)) * ||mu1 - mu2||^2`. Taking the square
        root preserves the split ranking across extreme coordinate scales.
        """
        return math.sqrt((left_size * right_size) / (left_size + right_size)) * centroid_distance

    @staticmethod
    def _labels_from_tree(root: ClusterTree, n_samples: int) -> list[int]:
        labels = [-1] * n_samples
        for cluster_label, leaf in enumerate(root.leaf_cluster_nodes()):
            for index in leaf.cluster:
                labels[index] = cluster_label
        return labels

    @classmethod
    def _centroid(cls, dataset: list[list[float]], indices: list[int]) -> list[float]:
        return [cls._mean(column) for column in zip(*(dataset[i] for i in indices), strict=True)]

    @staticmethod
    def _mean(values: tuple[float, ...]) -> float:
        return float(statistics.mean(values))

    def _distance(self, x: list[float], y: list[float]) -> float:
        self._validate_distance_metric()
        distance = self._euclidean_distance(x, y)
        if not math.isfinite(distance):
            msg = "Distance exceeds the floating-point range"
            raise ValueError(msg)
        return distance

    def _validate_distance_metric(self) -> None:
        if self.distance_metric != "euclidean":
            msg = f"Distance metric {self.distance_metric} not supported!"
            raise ValueError(msg)

    def _validate_fit(self, dataset: list[list[float]]) -> None:
        if not dataset or not dataset[0]:
            msg = "The dataset must contain at least one sample and one feature"
            raise ValueError(msg)
        if not 1 <= self.k <= len(dataset):
            msg = "k must be between 1 and the sample count"
            raise ValueError(msg)
        if self.max_iter < 1:
            msg = "max_iter must be at least 1"
            raise ValueError(msg)
        if not self._is_finite(self.tol) or self.tol < 0:
            msg = "tol must be finite and non-negative"
            raise ValueError(msg)
        if self.centroids_init_method not in ("random", "kmeans++"):
            msg = f"Invalid centroids initialization method: {self.centroids_init_method}"
            raise ValueError(msg)
        self._validate_distance_metric()
        dimension = len(dataset[0])
        for point in dataset:
            self._validate_point(point, dimension)

    def _validate_point(self, point: list[float], dimension: int) -> None:
        if len(point) != dimension:
            msg = "All samples must have the same dimension"
            raise ValueError(msg)
        if not all(self._is_finite(value) for value in point):
            msg = "Features must be finite numeric values"
            raise ValueError(msg)

    @staticmethod
    def _is_finite(value: float) -> bool:
        try:
            return math.isfinite(value)
        except TypeError, OverflowError:  # Non-numeric or an integer too large for a float.
            return False

    @staticmethod
    def _euclidean_distance(x: list[float], y: list[float]) -> float:
        """Compute the floating-point Euclidean norm of the coordinate differences."""
        return math.hypot(*(a - b for a, b in zip(x, y, strict=True)))
