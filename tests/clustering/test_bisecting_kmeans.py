"""BisectingKMeans contracts, from input validation through numerical limits."""

import math
import random
import statistics
import sys
from inspect import signature
from typing import Literal

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from toyml.clustering import BisectingKMeans
from toyml.clustering.bisecting_kmeans import ClusterTree

type Initialization = Literal["random", "kmeans++"]

PROPERTY = settings(max_examples=50, derandomize=True, database=None, deadline=None)
SAMPLES = st.lists(st.tuples(st.integers(-5, 5), st.integers(-5, 5)), min_size=1, max_size=10).map(
    lambda rows: [[float(x), float(y)] for x, y in rows]
)


def tree_snapshot(node: ClusterTree | None) -> object:
    """Capture a tree's clusters and centroids without following parent links into cycles."""
    if node is None:
        return None
    return (
        node.cluster.copy(),
        None if node.centroid is None else node.centroid.copy(),
        tree_snapshot(node.left),
        tree_snapshot(node.right),
    )


def fitted_state(model: BisectingKMeans) -> tuple[object, list[int]]:
    """Snapshot the public fit result so a later mutation cannot change the reference."""
    return tree_snapshot(model.cluster_tree_), model.labels_.copy()


class TestInputValidation:
    @pytest.mark.parametrize("k", [0, -1])
    def test_rejects_invalid_cluster_counts(self, k: int) -> None:
        """Require a positive cluster count."""
        with pytest.raises(ValueError, match="k"):
            BisectingKMeans(k=k).fit([[0.0]])

    def test_rejects_more_clusters_than_samples(self) -> None:
        """Reject k just above the sample count."""
        with pytest.raises(ValueError, match="k"):
            BisectingKMeans(k=3).fit([[0.0], [1.0]])

    @pytest.mark.parametrize("max_iter", [0, -1])
    def test_rejects_invalid_iteration_limits(self, max_iter: int) -> None:
        """Require at least one iteration per two-way split."""
        with pytest.raises(ValueError, match="max_iter"):
            BisectingKMeans(k=1, max_iter=max_iter).fit([[0.0]])

    @pytest.mark.parametrize("tol", [-1.0, math.nan, math.inf, 10**400])
    def test_rejects_invalid_tolerances(self, tol: float) -> None:
        """Reject negative or unrepresentable stopping tolerances."""
        with pytest.raises(ValueError, match="tol"):
            BisectingKMeans(k=1, tol=tol).fit([[0.0]])

    @pytest.mark.parametrize("samples", [[], [[]], [[0.0], [1.0, 2.0]], [[math.nan]], [[math.inf]], [[10**400]]])
    def test_rejects_invalid_feature_matrices(self, samples: list[list[float]]) -> None:
        """Reject empty, ragged, or nonfinite training data before tree construction."""
        with pytest.raises(ValueError, match="sample|feature|dimension|numeric"):
            BisectingKMeans(k=1).fit(samples)

    @pytest.mark.parametrize(
        ("model", "message"),
        [
            (BisectingKMeans(k=1, centroids_init_method="other"), "initialization"),  # ty: ignore[invalid-argument-type]
            (BisectingKMeans(k=1, distance_metric="other"), "Distance metric"),  # ty: ignore[invalid-argument-type]
        ],
    )
    def test_fit_rejects_unsupported_configuration(self, model: BisectingKMeans, message: str) -> None:
        """Report which initializer or distance setting is invalid."""
        with pytest.raises(ValueError, match=message):
            model.fit([[0.0]])

    @pytest.mark.parametrize("point", [[], [1.0, 2.0], [math.nan], [math.inf], [10**400]])
    def test_predict_validates_point(self, point: list[float]) -> None:
        """Require a finite query with the fitted feature dimension."""
        model = BisectingKMeans(k=1).fit([[0.0]])
        with pytest.raises(ValueError, match="dimension|numeric"):
            model.predict(point)

    @pytest.mark.parametrize("k", [1, 2])
    def test_predict_rejects_unsupported_distance_metric_after_fit(self, k: int) -> None:
        """Recheck the active distance metric when predicting, even on a single-leaf tree."""
        model = BisectingKMeans(k=k, random_seed=0).fit([[0.0], [10.0]])
        model.distance_metric = "other"  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError, match="Distance metric other not supported"):
            model.predict([0.0])

    @pytest.mark.parametrize("missing", ["left", "right", "left-centroid", "right-centroid"])
    def test_predict_rejects_incomplete_tree(self, missing: str) -> None:
        """Reject corrupted internal nodes missing a child or child centroid."""
        model = BisectingKMeans(k=2)
        left = ClusterTree(cluster=[0], centroid=[0.0])
        right = ClusterTree(cluster=[1], centroid=[1.0])
        root = ClusterTree(cluster=[0, 1], centroid=[0.5])
        if missing != "left":
            root.add_left_child(left)
        if missing != "right":
            root.add_right_child(right)
        if missing == "left-centroid":
            left.centroid = None
        if missing == "right-centroid":
            right.centroid = None
        model.cluster_tree_ = root
        with pytest.raises(ValueError, match="Invalid cluster tree structure"):
            model.predict([0.0])


class TestClusterTree:
    def test_tree_links_and_leaf_order(self) -> None:
        """Maintain parent pointers and collect leaf clusters in left-to-right order."""
        root = ClusterTree(cluster=[0, 1, 2, 3, 4])
        assert root.is_root()
        assert root.is_leaf()
        assert root.get_clusters() == [[0, 1, 2, 3, 4]]

        left = ClusterTree(cluster=[0, 1, 2])
        right = ClusterTree(cluster=[3, 4])
        root.add_left_child(left).add_right_child(right)
        assert not root.is_leaf()
        assert left.parent is root
        assert right.parent is root
        assert not left.is_root()

        left.add_left_child(ClusterTree(cluster=[0, 1])).add_right_child(ClusterTree(cluster=[2]))
        clusters = root.get_clusters()
        assert clusters == [[0, 1], [2], [3, 4]]
        clusters[0].clear()
        assert root.get_clusters() == [[0, 1], [2], [3, 4]]


class TestBisectingSelection:
    @pytest.mark.parametrize(
        "samples",
        [
            [[0.0], [10.0], [100.0], [102.0]],
            [[100.0], [102.0], [0.0], [10.0]],
        ],
        ids=["wide-first", "narrow-first"],
    )
    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_splits_leaf_with_largest_sse_reduction(self, samples: list[list[float]], seed: int) -> None:
        """Split the wider pair (SSE reduction 50) rather than the narrower pair (SSE reduction 2)."""
        model = BisectingKMeans(k=3, random_seed=seed).fit(samples)
        assert model.cluster_tree_ is not None
        groups = {frozenset(samples[i][0] for i in cluster) for cluster in model.cluster_tree_.get_clusters()}
        assert groups == {frozenset({0.0}), frozenset({10.0}), frozenset({100.0, 102.0})}

    @PROPERTY
    @given(
        left=st.lists(st.tuples(st.integers(-20, 20), st.integers(-20, 20)), min_size=1, max_size=6),
        right=st.lists(st.tuples(st.integers(-20, 20), st.integers(-20, 20)), min_size=1, max_size=6),
    )
    def test_split_gain_squared_equals_sse_reduction(
        self, left: list[tuple[int, int]], right: list[tuple[int, int]]
    ) -> None:
        """The parallel-axis split gain matches direct SSE subtraction."""
        left_points = [[float(x), float(y)] for x, y in left]
        right_points = [[float(x), float(y)] for x, y in right]

        def sse(points: list[list[float]]) -> float:
            center = [statistics.mean(col) for col in zip(*points, strict=True)]
            return sum(math.dist(point, center) ** 2 for point in points)

        mu_left = [statistics.mean(col) for col in zip(*left_points, strict=True)]
        mu_right = [statistics.mean(col) for col in zip(*right_points, strict=True)]
        gain = BisectingKMeans._split_gain(len(left_points), len(right_points), math.dist(mu_left, mu_right))
        expected = sse(left_points + right_points) - sse(left_points) - sse(right_points)
        assert gain**2 == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_identical_samples_remain_in_one_leaf(self, caplog: pytest.LogCaptureFixture) -> None:
        """An empty child leaves the parent intact and warns when fewer than k clusters form."""
        samples = [[1.0], [1.0]]
        model = BisectingKMeans(k=2, random_seed=0)
        assert model.fit_predict(samples) == [0, 0]
        assert model.cluster_tree_ is not None
        assert model.cluster_tree_.is_leaf()
        assert [model.predict(point) for point in samples] == [0, 0]
        assert "Found 1 clusters" in caplog.text

    def test_unsplittable_leaf_does_not_block_other_splits(self, caplog: pytest.LogCaptureFixture) -> None:
        """Keep the duplicate pair together and continue splitting the distinct pair."""
        samples = [[0.0], [0.0], [10.0], [11.0]]
        model = BisectingKMeans(k=4, random_seed=0).fit(samples)
        assert model.cluster_tree_ is not None
        assert sorted(model.cluster_tree_.get_clusters()) == [[0, 1], [2], [3]]
        assert [model.predict(point) for point in samples] == model.labels_
        assert "Found 3 clusters" in caplog.text


class TestRandomness:
    @pytest.mark.parametrize("initialization", ["random", "kmeans++"])
    def test_same_seed_reproduces_fit(self, initialization: Initialization) -> None:
        """Refitting and fitting a fresh instance with the same seed reproduce the public result."""
        samples = [[0.0], [4.0], [5.0], [9.0], [14.0]]
        model = BisectingKMeans(k=3, random_seed=42, centroids_init_method=initialization)
        expected = fitted_state(model.fit(samples))
        fresh = BisectingKMeans(k=3, random_seed=42, centroids_init_method=initialization)
        assert fitted_state(model.fit(samples)) == expected
        assert fitted_state(fresh.fit(samples)) == expected

    @pytest.mark.parametrize("initialization", ["random", "kmeans++"])
    def test_seed_can_change_partition(self, initialization: Initialization) -> None:
        """Different seeds can yield different partitions even after ignoring label numbers."""
        samples = [[0.0], [4.0], [5.0], [9.0]]
        partitions = set()
        for seed in range(32):
            model = BisectingKMeans(k=2, random_seed=seed, centroids_init_method=initialization).fit(samples)
            assert model.cluster_tree_ is not None
            partitions.add(frozenset(frozenset(members) for members in model.cluster_tree_.get_clusters()))
            if len(partitions) > 1:
                break
        assert len(partitions) > 1

    @pytest.mark.parametrize("initialization", ["random", "kmeans++"])
    @pytest.mark.parametrize("seed", [None, -42])
    def test_fit_preserves_global_random_state(self, initialization: Initialization, seed: int | None) -> None:
        """Seeded and unseeded fits must leave the caller's global random stream untouched."""
        before = random.getstate()
        try:
            BisectingKMeans(k=2, centroids_init_method=initialization, random_seed=seed).fit([[0.0], [1.0], [4.0]])
            assert random.getstate() == before
        finally:
            random.setstate(before)

    def test_two_instances_fit_independently(self) -> None:
        """Fitting or refitting one model leaves the other model's fitted result intact."""
        first = BisectingKMeans(k=1, random_seed=42).fit([[1.0], [3.0]])
        first_result = fitted_state(first)
        second = BisectingKMeans(k=2, random_seed=0).fit([[10.0], [20.0]])
        assert fitted_state(first) == first_result
        second_result = fitted_state(second)
        first.fit([[-5.0]])
        assert fitted_state(second) == second_result


class TestFitAndPredict:
    @pytest.mark.parametrize("exponent", [-1000, 0, 1000])
    def test_equal_distances_to_child_centroids_choose_left_child(self, exponent: int) -> None:
        """Equal distances to both child centroids route left, matching KMeans lowest-label tie-breaking."""
        model = BisectingKMeans(k=2)
        left = ClusterTree(cluster=[0], centroid=[math.ldexp(2, exponent), math.ldexp(9, exponent)])
        right = ClusterTree(cluster=[1], centroid=[math.ldexp(6, exponent), math.ldexp(7, exponent)])
        root = ClusterTree(cluster=[0, 1], centroid=[0.0, 0.0])
        model.cluster_tree_ = root.add_left_child(left).add_right_child(right)
        assert model.predict([0.0, 0.0]) == 0

    def test_one_ulp_difference_selects_nearer_child(self) -> None:
        """The nearer child wins even when the distances are adjacent floats."""
        model = BisectingKMeans(k=2)
        left = ClusterTree(cluster=[0], centroid=[math.nextafter(1.0, math.inf)])
        right = ClusterTree(cluster=[1], centroid=[1.0])
        model.cluster_tree_ = ClusterTree(cluster=[0, 1], centroid=[1.0]).add_left_child(left).add_right_child(right)
        assert model.predict([0.0]) == 1

    @pytest.mark.parametrize("initialization", ["random", "kmeans++"])
    def test_fit_separates_two_groups(self, initialization: Initialization, simple_dataset: list[list[float]]) -> None:
        """Both initializers separate the two known groups and classify a nearby query."""
        model = BisectingKMeans(2, 10, 1e-5, initialization, random_seed=0).fit(simple_dataset)
        assert model.cluster_tree_ is not None
        left, right = model.predict(simple_dataset[0]), model.predict(simple_dataset[-1])
        assert left != right
        assert sorted(model.cluster_tree_.get_clusters()) == [[0, 1, 2], [3, 4, 5]]
        assert model.predict([0.0, 0.0]) == left
        assert [model.predict(point) for point in simple_dataset] == model.labels_

    @PROPERTY
    @given(samples=SAMPLES)
    def test_one_cluster_is_the_dataset_mean(self, samples: list[list[float]]) -> None:
        """With k=1, every observation belongs to the root leaf whose centroid is the dataset mean."""
        model = BisectingKMeans(k=1, random_seed=0).fit(samples)
        assert model.cluster_tree_ is not None
        assert model.cluster_tree_.is_leaf()
        assert model.cluster_tree_.centroid == [sum(column) / len(samples) for column in zip(*samples, strict=True)]
        assert model.cluster_tree_.get_clusters() == [list(range(len(samples)))]
        assert model.labels_ == [0] * len(samples)

    @pytest.mark.parametrize("initialization", ["random", "kmeans++"])
    @PROPERTY
    @given(samples=SAMPLES, requested_k=st.integers(1, 10), seed=st.integers(0, 1000))
    def test_fitted_tree_and_labels_satisfy_partition_invariants(
        self, initialization: Initialization, samples: list[list[float]], requested_k: int, seed: int
    ) -> None:
        """Every fitted tree is a proper binary tree whose leaves partition all indices with valid centroids."""
        k = min(requested_k, len(samples))
        model = BisectingKMeans(k=k, centroids_init_method=initialization, random_seed=seed, max_iter=20).fit(samples)
        root = model.cluster_tree_
        assert root is not None
        assert root.is_root()

        leaves = root.leaf_cluster_nodes()
        assert 1 <= len(leaves) <= k
        assert sorted(i for leaf in leaves for i in leaf.cluster) == list(range(len(samples)))
        assert all(0 <= label < len(leaves) for label in model.labels_)
        for label, leaf in enumerate(leaves):
            assert leaf.cluster
            assert leaf.centroid is not None
            assert len(leaf.centroid) == 2
            assert all(math.isfinite(x) for x in leaf.centroid)
            assert leaf.cluster == [i for i, assigned in enumerate(model.labels_) if assigned == label]

        def check_node(node: ClusterTree) -> None:
            if node.is_leaf():
                return
            assert node.left is not None
            assert node.right is not None
            assert node.left.parent is node
            assert node.right.parent is node
            assert sorted(node.left.cluster + node.right.cluster) == sorted(node.cluster)
            check_node(node.left)
            check_node(node.right)

        check_node(root)

    @pytest.mark.parametrize("initialization", ["random", "kmeans++"])
    @PROPERTY
    @given(value=st.integers(-10, 10), count=st.integers(2, 8))
    def test_identical_samples_stop_at_one_leaf(self, initialization: Initialization, value: int, count: int) -> None:
        """Coincident observations cannot reduce SSE, so the tree stays a single leaf."""
        samples = [[float(value)]] * count
        model = BisectingKMeans(k=count, centroids_init_method=initialization, random_seed=0).fit(samples)
        assert model.cluster_tree_ is not None
        assert model.cluster_tree_.is_leaf()
        assert model.cluster_tree_.centroid == [float(value)]
        assert model.labels_ == [0] * count


class TestModelLifecycle:
    def test_constructor_excludes_training_state(self) -> None:
        """Fitted attributes start empty and cannot be supplied to the constructor."""
        model = BisectingKMeans(k=2)
        assert {"cluster_tree_", "labels_"}.isdisjoint(signature(BisectingKMeans).parameters)
        assert model.cluster_tree_ is None
        assert model.labels_ == []

    def test_predict_before_fit_fails(self) -> None:
        """Prediction needs a fitted model even when the query itself is valid."""
        with pytest.raises(ValueError, match="not.*fitted"):
            BisectingKMeans(k=2).predict([0.0])

    @PROPERTY
    @given(first=SAMPLES, second=SAMPLES)
    def test_refit_replaces_state_and_preserves_configuration(
        self, first: list[list[float]], second: list[list[float]]
    ) -> None:
        """A successful refit keeps its configuration and replaces all previous fitted attributes."""
        k = min(2, len(first), len(second))
        model = BisectingKMeans(k=k, centroids_init_method="kmeans++", random_seed=42, max_iter=5, tol=0.25)
        fresh = BisectingKMeans(k=k, centroids_init_method="kmeans++", random_seed=42, max_iter=5, tol=0.25)
        model.fit(first).fit(second)
        for name in signature(BisectingKMeans).parameters:
            assert getattr(model, name) == getattr(fresh, name)
        assert fitted_state(model) == fitted_state(fresh.fit(second))

    @pytest.mark.parametrize("samples", [[[math.nan], [0.0]], [[-1.7e308], [1.7e308]]])
    def test_failed_refit_preserves_previous_result(self, samples: list[list[float]]) -> None:
        """Validation and numerical failures must leave the previous fit usable."""
        model = BisectingKMeans(k=2, random_seed=0).fit([[0.0], [10.0]])
        previous = fitted_state(model)
        with pytest.raises(ValueError, match="numeric|floating-point range"):
            model.fit(samples)
        assert fitted_state(model) == previous
        assert model.predict([10.0]) == model.labels_[1]

    @PROPERTY
    @given(samples=SAMPLES)
    @example(samples=[[0.0], [0.1], [4.0], [4.1]])
    def test_fit_owns_its_result(self, samples: list[list[float]]) -> None:
        """Training leaves caller-owned rows intact and later input mutations cannot change the fit."""
        original = [row.copy() for row in samples]
        model = BisectingKMeans(k=min(2, len(samples)), random_seed=42).fit(samples)
        assert samples == original
        fitted = fitted_state(model)
        samples[0][0] += 100
        samples.clear()
        assert fitted_state(model) == fitted

    def test_fit_predict_returns_independent_labels(self) -> None:
        """Mutating the returned list must leave training labels intact."""
        model = BisectingKMeans(k=1)
        labels = model.fit_predict([[1.0], [2.0]])
        assert labels == [0, 0]
        labels.clear()
        assert model.labels_ == [0, 0]


class TestNumericalStability:
    @pytest.mark.parametrize(
        ("first", "second"),
        [([-1e308], [1e308]), ([-(10**308)], [10**308]), ([0.0, 0.0], [1.5e308, 1.5e308])],
    )
    def test_fit_rejects_unrepresentable_distances(self, first: list[float], second: list[float]) -> None:
        """Report overflow in either a coordinate difference or the final Euclidean norm."""
        with pytest.raises(ValueError, match="floating-point range"):
            BisectingKMeans(k=2, random_seed=0).fit([first, second])

    @pytest.mark.parametrize("query", [[1e308], [10**308]])
    def test_predict_rejects_unrepresentable_distance(self, query: list[float]) -> None:
        """Reject queries whose distance to a child centroid overflows float."""
        model = BisectingKMeans(k=2, random_seed=0).fit([[-1e308], [0.0]])
        with pytest.raises(ValueError, match="floating-point range"):
            model.predict(query)

    @pytest.mark.parametrize("exponent", [-250, 0, 250])
    def test_splitting_preserves_small_and_large_scales(self, exponent: int) -> None:
        """Scaling coordinates keeps the split choice invariant without underflow or overflow."""
        scale = 10.0**exponent
        samples = [[x * scale] for x in (0, 10, 100, 102)]
        model = BisectingKMeans(k=3, random_seed=0).fit(samples)
        assert model.cluster_tree_ is not None
        assert sorted(model.cluster_tree_.get_clusters()) == [[0], [1], [2, 3]]

    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            ([2**53 + 1, -(2**53)], 0.5),
            ([2**53 + 1, -float(2**53), 0.5], 0.5),
            ([8.5e307] * 3 + [-8.5e307] * 3 + [1e-100], 1e-100 / 7),
        ],
    )
    def test_centroid_mean_preserves_cancellation_remainder(self, column: list[float], expected: float) -> None:
        """The single cluster centroid retains the small remainder after large coordinates cancel."""
        model = BisectingKMeans(k=1, random_seed=0).fit([[value] for value in column])
        assert model.cluster_tree_ is not None
        assert model.cluster_tree_.centroid == [expected]

    @pytest.mark.parametrize("value", [1e308, -1e308, sys.float_info.max, -sys.float_info.max, 5e-324, -5e-324])
    def test_duplicate_extreme_coordinates_keep_their_mean(self, value: float) -> None:
        """A constant column keeps its exact value even near the limits of float."""
        model = BisectingKMeans(k=2, centroids_init_method="kmeans++", random_seed=0).fit([[value]] * 3)
        assert model.cluster_tree_ is not None
        assert model.cluster_tree_.centroid == [value]
