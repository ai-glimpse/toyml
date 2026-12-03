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

        Args:
            data: The dataset.

        Returns:
            self: The fitted DBSCAN model.
        """
        n = len(data)

        # 1. Compute neighbors of each point and identify core points
        neighborhoods = [self._range_query(data, i) for i in range(n)]
        self.core_objects_ = {i for i, neighbors in enumerate(neighborhoods) if len(neighbors) >= self.min_samples}

        # 2. Join neighboring core points into clusters
        labels = [self._NOISE] * n
        cluster_id = 0
        for p in range(n):
            if p in self.core_objects_ and labels[p] == self._NOISE:
                self._assign_core_cluster(p, cluster_id, neighborhoods, labels)
                cluster_id += 1

        # 3. Assign non-core points to a neighboring core point's cluster, or leave as noise
        for p in range(n):
            if p in self.core_objects_:
                continue
            for neighbor in neighborhoods[p]:
                if neighbor in self.core_objects_:
                    labels[p] = labels[neighbor]
                    break

        self.labels_ = labels
        self.clusters_ = [[] for _ in range(cluster_id)]
        self.noises_ = []
        for idx, label in enumerate(self.labels_):
            if label == self._NOISE:
                self.noises_.append(idx)
            else:
                self.clusters_[label].append(idx)

        if not self.core_objects_:
            logger.warning("No core objects found, all data points are noise. Try to adjust the hyperparameters.")

        return self

    def fit_predict(self, data: list[list[float]]) -> list[int]:
        """Fit the DBSCAN model and return the cluster labels.

        Args:
            data: The dataset.

        Returns:
            The cluster labels.
        """
        return self.fit(data).labels_.copy()

    def _assign_core_cluster(
        self,
        seed: int,
        cluster_id: int,
        neighborhoods: list[list[int]],
        labels: list[int],
    ) -> None:
        labels[seed] = cluster_id
        queue = deque([seed])
        while queue:
            q = queue.popleft()
            for neighbor in neighborhoods[q]:
                if neighbor in self.core_objects_ and labels[neighbor] == self._NOISE:
                    labels[neighbor] = cluster_id
                    queue.append(neighbor)

    def _range_query(self, data: list[list[float]], point_index: int) -> list[int]:
        point = data[point_index]
        return [j for j, other in enumerate(data) if math.dist(point, other) <= self.eps]


if __name__ == "__main__":
    dataset: list[list[float]] = [[1.0, 2], [2, 2], [2, 3], [8, 7], [8, 8], [25, 80]]
    dbscan = DBSCAN(eps=3, min_samples=2).fit(dataset)
    for i, cluster in enumerate(dbscan.clusters_):
        print(f"cluster {i}: {[dataset[i] for i in cluster]}")
    print("noise: ", [dataset[i] for i in dbscan.noises_])
