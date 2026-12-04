import math
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ClusterTree:
    """Node in the agglomerative clustering tree.

    Leaf nodes represent individual training samples, while internal nodes
    represent merged clusters. When `n_cluster > 1`, the top-level root node
    uses `cluster_index=-1` to group the remaining clusters.
    """

    cluster_index: int
    """Unique identifier of this cluster node (`0..n-1` for leaves, `>= n` for merges)."""
    parent: ClusterTree | None = None
    """Parent node."""
    children: list[ClusterTree] = field(default_factory=list)
    """Direct child nodes."""
    sample_indices: list[int] = field(default_factory=list)
    """Sorted dataset sample indices belonging to this cluster."""
    children_cluster_distance: float | None = None
    """Linkage distance at which this node's children were merged."""

    def add_child(self, child: ClusterTree) -> None:
        """Attach a child node and link its parent pointer."""
        child.parent = self
        self.children.append(child)

    def __repr__(self) -> str:
        return f"CT({self.cluster_index}): {self.sample_indices}"


@dataclass
class AGNES:
    """Agglomerative clustering algorithm (Bottom-up Hierarchical Clustering).

    Examples:
        >>> from toyml.clustering import AGNES
        >>> dataset = [[1, 0], [1, 1], [1, 2], [10, 0], [10, 1], [10, 2]]
        >>> agnes = AGNES(n_cluster=2).fit(dataset)
        >>> agnes.labels_
        [0, 0, 0, 1, 1, 1]
        >>> AGNES(n_cluster=2, linkage="complete").fit_predict(dataset)
        [0, 0, 0, 1, 1, 1]

    Tip: References
        1. Zhou Zhihua
        2. Tan
    """

    n_cluster: int
    """The number of clusters, specified by user."""
    linkage: Literal["single", "complete", "average"] = "single"
    """The linkage criterion used to compute inter-cluster distances."""
    distance_metric: Literal["euclidean"] = "euclidean"
    """The distance metric to use. (For now we only support euclidean)."""
    distance_matrix_: list[list[float]] = field(default_factory=list, init=False)
    """Symmetric pairwise distance matrix among the final clusters, with zero diagonal."""
    clusters_: list[ClusterTree] = field(default_factory=list, init=False)
    """The final cluster nodes remaining after agglomerative merging."""
    labels_: list[int] = field(default_factory=list, init=False)
    """The cluster labels of the dataset in input row order."""
    cluster_tree_: ClusterTree | None = field(default=None, init=False)
    """The root of the fitted cluster hierarchy."""
    linkage_matrix_: list[list[float]] = field(default_factory=list, init=False)
    """Merge history rows `[left_id, right_id, distance, cluster_size]`."""

    def fit(self, dataset: list[list[float]]) -> AGNES:
        """Fit the agglomerative hierarchy and assign cluster labels.

        A failed fit preserves the previous fitted result.

        Args:
            dataset: One sample per row, with at least `n_cluster` rows. Each row
                must have the same positive number of features, all with finite
                numeric values.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If the dataset or model parameters are invalid, or a
                distance exceeds the floating-point range.
        """
        self._validate_fit(dataset)
        n = len(dataset)
        clusters, distance_matrix, linkage_matrix = self._agglomerate(dataset)
        cluster_tree = self._build_cluster_tree(clusters, n)
        labels = self._labels_from_clusters(clusters, n)

        self.clusters_ = clusters
        self.distance_matrix_ = distance_matrix
        self.linkage_matrix_ = linkage_matrix
        self.cluster_tree_ = cluster_tree
        self.labels_ = labels
        return self

    def fit_predict(self, dataset: list[list[float]]) -> list[int]:
        """Fit the model and return the cluster label for each training sample.

        Args:
            dataset: Training samples satisfying the same requirements as
                [`fit`][toyml.clustering.agnes.AGNES.fit].

        Returns:
            A copy of `labels_` in input row order.

        Raises:
            ValueError: If the dataset or model parameters are invalid, or a
                distance exceeds the floating-point range.
        """
        return self.fit(dataset).labels_.copy()

    def _agglomerate(
        self,
        dataset: list[list[float]],
    ) -> tuple[list[ClusterTree], list[list[float]], list[list[float]]]:
        n = len(dataset)
        clusters = [ClusterTree(cluster_index=i, sample_indices=[i]) for i in range(n)]
        distance_matrix = self._initial_distance_matrix(dataset)
        linkage_matrix: list[list[float]] = []
        next_cluster_index = n

        while len(clusters) > self.n_cluster:
            (i, j), merge_distance = self._closest_clusters(distance_matrix)
            left, right = clusters[i], clusters[j]
            left_size, right_size = len(left.sample_indices), len(right.sample_indices)

            merged = ClusterTree(
                cluster_index=next_cluster_index,
                sample_indices=sorted(left.sample_indices + right.sample_indices),
                children_cluster_distance=merge_distance,
            )
            merged.add_child(left)
            merged.add_child(right)
            next_cluster_index += 1

            clusters[i] = merged
            clusters.pop(j)
            linkage_matrix.append([left.cluster_index, right.cluster_index, merge_distance, len(merged.sample_indices)])
            self._update_distance_matrix(distance_matrix, i, j, left_size, right_size)

        return clusters, distance_matrix, linkage_matrix

    def _initial_distance_matrix(self, dataset: list[list[float]]) -> list[list[float]]:
        """Build the symmetric pairwise distance matrix among individual samples."""
        n = len(dataset)
        distance_matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                distance = self._distance(dataset[i], dataset[j])
                distance_matrix[i][j] = distance
                distance_matrix[j][i] = distance
        return distance_matrix

    @staticmethod
    def _closest_clusters(distance_matrix: list[list[float]]) -> tuple[tuple[int, int], float]:
        """Return the lexicographically smallest `(i, j)` pair with minimum distance."""
        min_distance = math.inf
        closest = (0, 1)
        n = len(distance_matrix)
        for i in range(n - 1):
            for j in range(i + 1, n):
                distance = distance_matrix[i][j]
                if distance < min_distance:
                    min_distance = distance
                    closest = (i, j)
        return closest, min_distance

    def _update_distance_matrix(
        self,
        distance_matrix: list[list[float]],
        i: int,
        j: int,
        size_i: int,
        size_j: int,
    ) -> None:
        """Update cluster distances after merging `(i, j)` into `i` using Lance-Williams recurrence."""
        # Compute updated distances against every remaining cluster before deleting row/column j.
        total_size = size_i + size_j
        updated: list[float] = []
        for other in range(len(distance_matrix)):
            if other == j:
                continue
            if other == i:
                updated.append(0.0)
                continue
            d_i = distance_matrix[i][other]
            d_j = distance_matrix[j][other]
            match self.linkage:
                case "single":
                    distance = min(d_i, d_j)
                case "complete":
                    distance = max(d_i, d_j)
                case "average":
                    # Weight each term before summing to avoid overflow at extreme coordinate scales.
                    distance = (size_i / total_size) * d_i + (size_j / total_size) * d_j
            updated.append(distance)

        distance_matrix.pop(j)
        for row in distance_matrix:
            row.pop(j)
        for other, distance in enumerate(updated):
            distance_matrix[i][other] = distance
            distance_matrix[other][i] = distance

    @staticmethod
    def _build_cluster_tree(clusters: list[ClusterTree], n_samples: int) -> ClusterTree:
        if len(clusters) == 1:
            return clusters[0]
        root = ClusterTree(cluster_index=-1, sample_indices=list(range(n_samples)))
        for cluster in clusters:
            root.add_child(cluster)
        return root

    @staticmethod
    def _labels_from_clusters(clusters: list[ClusterTree], n_samples: int) -> list[int]:
        labels = [-1] * n_samples
        for cluster_label, cluster in enumerate(clusters):
            for sample_index in cluster.sample_indices:
                labels[sample_index] = cluster_label
        return labels

    def _distance(self, x: list[float], y: list[float]) -> float:
        distance = self._euclidean_distance(x, y)
        if not math.isfinite(distance):
            msg = "Distance exceeds the floating-point range"
            raise ValueError(msg)
        return distance

    def _validate_fit(self, dataset: list[list[float]]) -> None:
        if not dataset or not dataset[0]:
            msg = "The dataset must contain at least one sample and one feature"
            raise ValueError(msg)
        if not 1 <= self.n_cluster <= len(dataset):
            msg = "n_cluster must be between 1 and the sample count"
            raise ValueError(msg)
        if self.linkage not in ("single", "complete", "average"):
            msg = f"Invalid linkage method: {self.linkage}"
            raise ValueError(msg)
        if self.distance_metric != "euclidean":
            msg = f"Distance metric {self.distance_metric} not supported!"
            raise ValueError(msg)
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
        try:
            return math.hypot(*(a - b for a, b in zip(x, y, strict=True)))
        except OverflowError:
            # A difference between two valid integers can be too large to convert to float.
            return math.inf
