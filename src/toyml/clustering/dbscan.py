import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import ClassVar

logger = logging.getLogger(__name__)


@dataclass
class DBSCAN:
    """DBSCAN algorithm.

    Examples:
        >>> from toyml.clustering import DBSCAN
        >>> dataset = [[1, 2], [2, 2], [2, 3], [8, 7], [8, 8], [25, 80]]
        >>> dbscan = DBSCAN(eps=3, min_samples=2).fit(dataset)
        >>> dbscan.clusters_
        [[0, 1, 2], [3, 4]]
        >>> dbscan.noises_
        [5]
        >>> dbscan.labels_
        [0, 0, 0, 1, 1, -1]

    Tip: References
        1. [Wikipedia: DBSCAN](https://en.wikipedia.org/wiki/DBSCAN)
    """

    _NOISE: ClassVar[int] = -1

    eps: float = 0.5
    """The maximum distance between two samples for one to be considered as in the neighborhood of the other.
    This is not a maximum bound on the distances of points within a cluster.
    This is the most important DBSCAN parameter to choose appropriately for your data set and distance function.
    (same as sklearn)
    """
    min_samples: int = 5
    """The number of samples (or total weight) in a neighborhood for a point to be considered as a core point.
    This includes the point itself. If min_samples is set to a higher value,
    DBSCAN will find denser clusters, whereas if it is set to a lower value, the found clusters will be more sparse.
    (same as sklearn)
    """
    clusters_: list[list[int]] = field(default_factory=list, init=False)
    """The clusters found by the DBSCAN algorithm."""
    core_objects_: set[int] = field(default_factory=set, init=False)
    """The core objects found by the DBSCAN algorithm."""
    noises_: list[int] = field(default_factory=list, init=False)
    """The noises found by the DBSCAN algorithm."""
    labels_: list[int] = field(default_factory=list, init=False)
    """The cluster labels found by the DBSCAN algorithm."""

    def fit(self, data: list[list[float]]) -> DBSCAN:
        """Fit the DBSCAN model.

        A failed fit preserves the previous fitted result.

        Args:
            data: One sample per row, with at least one row. Each row must have
                the same positive number of features, all with finite numeric values.

        Returns:
            The fitted instance (`self`).

        Raises:
            ValueError: If the dataset or model parameters are invalid, or a
                distance exceeds the floating-point range.
        """
        self._validate_fit(data)
        n = len(data)

        # 1. Compute neighbors of each point and identify core points
        neighborhoods = [self._range_query(data, i) for i in range(n)]
        core_objects = {i for i, neighbors in enumerate(neighborhoods) if len(neighbors) >= self.min_samples}

        # 2. Join neighboring core points into clusters
        labels = [self._NOISE] * n
        cluster_id = 0
        for p in range(n):
            if p in core_objects and labels[p] == self._NOISE:
                self._assign_core_cluster(p, cluster_id, core_objects, neighborhoods, labels)
                cluster_id += 1

        # 3. Assign non-core points to a neighboring core point's cluster, or leave as noise
        for p in range(n):
            if p in core_objects:
                continue
            for neighbor in neighborhoods[p]:
                if neighbor in core_objects:
                    labels[p] = labels[neighbor]
                    break

        clusters: list[list[int]] = [[] for _ in range(cluster_id)]
        noises: list[int] = []
        for idx, label in enumerate(labels):
            if label == self._NOISE:
                noises.append(idx)
            else:
                clusters[label].append(idx)

        self.core_objects_ = core_objects
        self.labels_ = labels
        self.clusters_ = clusters
        self.noises_ = noises

        if not self.core_objects_:
            logger.warning("No core objects found, all data points are noise. Try to adjust the hyperparameters.")

        return self

    def fit_predict(self, data: list[list[float]]) -> list[int]:
        """Fit the DBSCAN model and return the cluster labels.

        Args:
            data: Training samples satisfying the same requirements as
                [`fit`][toyml.clustering.dbscan.DBSCAN.fit].

        Returns:
            A copy of `labels_` in input row order.

        Raises:
            ValueError: If the dataset or model parameters are invalid, or a
                distance exceeds the floating-point range.
        """
        return self.fit(data).labels_.copy()

    def _assign_core_cluster(
        self,
        seed: int,
        cluster_id: int,
        core_objects: set[int],
        neighborhoods: list[list[int]],
        labels: list[int],
    ) -> None:
        labels[seed] = cluster_id
        queue = deque([seed])
        while queue:
            q = queue.popleft()
            for neighbor in neighborhoods[q]:
                if neighbor in core_objects and labels[neighbor] == self._NOISE:
                    labels[neighbor] = cluster_id
                    queue.append(neighbor)

    def _range_query(self, data: list[list[float]], point_index: int) -> list[int]:
        point = data[point_index]
        return [j for j, other in enumerate(data) if self._distance(point, other) <= self.eps]

    def _distance(self, x: list[float], y: list[float]) -> float:
        distance = self._euclidean_distance(x, y)
        if not math.isfinite(distance):
            msg = "Distance exceeds the floating-point range"
            raise ValueError(msg)
        return distance

    def _validate_fit(self, data: list[list[float]]) -> None:
        if not data or not data[0]:
            msg = "The dataset must contain at least one sample and one feature"
            raise ValueError(msg)
        if not self._is_finite(self.eps) or self.eps <= 0:
            msg = "eps must be finite and positive"
            raise ValueError(msg)
        if self.min_samples < 1:
            msg = "min_samples must be at least 1"
            raise ValueError(msg)
        dimension = len(data[0])
        for point in data:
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
