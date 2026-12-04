"""AGNES contracts, from input validation through linkage and numerical limits."""

import math
from dataclasses import fields, is_dataclass
from inspect import signature
from typing import Literal

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from toyml.clustering import AGNES
from toyml.clustering.agnes import ClusterTree

type Linkage = Literal["single", "complete", "average"]

LINKAGES: tuple[Linkage, ...] = ("single", "complete", "average")
PROPERTY = settings(max_examples=40, derandomize=True, database=None, deadline=None)
SAMPLES = st.lists(st.tuples(st.integers(-5, 5), st.integers(-5, 5)), min_size=2, max_size=8).map(
    lambda rows: [[float(x), float(y)] for x, y in rows]
)


def tree_state(value: object) -> object:
    """Snapshot fitted trees and matrices without following parent links into cycles."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: tree_state(getattr(value, f.name)) for f in fields(value) if f.name != "parent"}
    if isinstance(value, list):
        return [tree_state(item) for item in value]
    if isinstance(value, dict):
        return {key: tree_state(item) for key, item in value.items()}
    return value


def direct_linkage_distance(dataset: list[list[float]], left: list[int], right: list[int], linkage: Linkage) -> float:
    """Reference pairwise linkage distance computed directly from sample indices."""
    distances = [math.dist(dataset[i], dataset[j]) for i in left for j in right]
    if linkage == "single":
        return min(distances)
    if linkage == "complete":
        return max(distances)
    return math.fsum(distances) / len(distances)


class TestInputValidation:
    @pytest.mark.parametrize("n_cluster", [0, -1])
    def test_rejects_invalid_cluster_counts(self, n_cluster: int) -> None:
        """Require a positive cluster count."""
        with pytest.raises(ValueError, match="n_cluster"):
            AGNES(n_cluster=n_cluster).fit([[0.0]])

    def test_rejects_more_clusters_than_samples(self) -> None:
        """Reject n_cluster just above the sample count."""
        with pytest.raises(ValueError, match="n_cluster"):
            AGNES(n_cluster=3).fit([[0.0], [1.0]])

    @pytest.mark.parametrize("samples", [[], [[]], [[0.0], [1.0, 2.0]], [[math.nan]], [[math.inf]], [[10**400]]])
    def test_rejects_invalid_feature_matrices(self, samples: list[list[float]]) -> None:
        """Reject empty, ragged, or nonfinite training data before building distances."""
        with pytest.raises(ValueError, match="sample|feature|dimension|numeric"):
            AGNES(n_cluster=1).fit(samples)

    @pytest.mark.parametrize(
        ("model", "message"),
        [
            (AGNES(n_cluster=1, linkage="ward"), "Invalid linkage method"),  # ty: ignore[invalid-argument-type]
            (AGNES(n_cluster=1, distance_metric="other"), "Distance metric"),  # ty: ignore[invalid-argument-type]
        ],
    )
    def test_fit_rejects_unsupported_configuration(self, model: AGNES, message: str) -> None:
        """Report which linkage or distance setting is unsupported."""
        with pytest.raises(ValueError, match=message):
            model.fit([[0.0]])


class TestClustering:
    @pytest.mark.parametrize("linkage", LINKAGES)
    def test_separates_two_groups_for_all_linkages(self, simple_dataset: list[list[float]], linkage: Linkage) -> None:
        """All three linkages separate two well-spaced groups."""
        labels = AGNES(n_cluster=2, linkage=linkage).fit_predict(simple_dataset)
        assert len(labels) == len(simple_dataset)
        assert set(labels) == {0, 1}
        assert len(set(labels[:3])) == 1
        assert len(set(labels[3:])) == 1
        assert labels[0] != labels[3]

    @pytest.mark.parametrize(
        ("linkage", "expected_final_distance"), [("single", 3.0), ("complete", 6.0), ("average", 4.5)]
    )
    def test_linkage_methods_compute_distinct_merge_distances(
        self, linkage: Linkage, expected_final_distance: float
    ) -> None:
        """Single, complete, and average linkages produce min, max, and mean inter-cluster distances."""
        samples = [[0.0], [2.0], [5.0], [6.0]]
        model = AGNES(n_cluster=1, linkage=linkage).fit(samples)
        assert model.linkage_matrix_[-1][2] == pytest.approx(expected_final_distance)

    def test_single_and_complete_linkage_produce_different_partitions_on_chain(self) -> None:
        """Single linkage chains point 4.5 onto {0, 2}, whereas complete/average pair it with 7.5."""
        samples = [[0.0], [2.0], [4.5], [7.5]]
        single = AGNES(n_cluster=2, linkage="single").fit(samples)
        complete = AGNES(n_cluster=2, linkage="complete").fit(samples)
        average = AGNES(n_cluster=2, linkage="average").fit(samples)

        assert sorted(c.sample_indices for c in single.clusters_) == [[0, 1, 2], [3]]
        assert sorted(c.sample_indices for c in complete.clusters_) == [[0, 1], [2, 3]]
        assert sorted(c.sample_indices for c in average.clusters_) == [[0, 1], [2, 3]]

    @pytest.mark.parametrize("linkage", LINKAGES)
    @pytest.mark.parametrize("n_cluster", [1, 2, 3, 4])
    def test_matches_sklearn_across_linkages(self, linkage: Linkage, n_cluster: int) -> None:
        """Partitions match scikit-learn AgglomerativeClustering for every linkage."""
        samples = [[0.0, 0.0], [0.5, 0.2], [2.2, 0.0], [5.0, 4.0], [5.5, 4.5], [8.0, 1.0]]
        labels = AGNES(n_cluster=n_cluster, linkage=linkage).fit_predict(samples)
        expected = AgglomerativeClustering(n_clusters=n_cluster, linkage=linkage).fit_predict(samples).tolist()
        assert adjusted_rand_score(expected, labels) == 1.0

    @pytest.mark.parametrize("linkage", LINKAGES)
    @pytest.mark.parametrize("n_cluster", [1, 2, 3, 4, 5])
    def test_distance_matrix_is_symmetric_with_zero_diagonal(
        self, simple_dataset: list[list[float]], linkage: Linkage, n_cluster: int
    ) -> None:
        """The final cluster distance matrix stays symmetric, has zero diagonal, and matches direct linkage."""
        model = AGNES(n_cluster=n_cluster, linkage=linkage).fit(simple_dataset)
        matrix = model.distance_matrix_
        assert len(matrix) == n_cluster
        assert all(len(row) == n_cluster for row in matrix)
        for i in range(n_cluster):
            assert matrix[i][i] == 0.0
            for j in range(i + 1, n_cluster):
                expected = direct_linkage_distance(
                    simple_dataset, model.clusters_[i].sample_indices, model.clusters_[j].sample_indices, linkage
                )
                assert matrix[i][j] == pytest.approx(expected)
                assert matrix[j][i] == matrix[i][j]

    def test_single_sample_produces_one_cluster_and_no_merges(self) -> None:
        """One observation produces a single leaf root, zero distance matrix, and empty linkage history."""
        model = AGNES(n_cluster=1).fit([[1.0, 2.0]])
        assert model.labels_ == [0]
        assert model.distance_matrix_ == [[0.0]]
        assert model.linkage_matrix_ == []
        assert isinstance(model.cluster_tree_, ClusterTree)
        assert model.cluster_tree_.sample_indices == [0]

    def test_equal_distances_break_ties_lexicographically(self) -> None:
        """When pairs tie for the minimum distance, the earliest index pair merges first."""
        model = AGNES(n_cluster=2).fit([[0.0], [1.0], [2.0]])
        assert [cluster.sample_indices for cluster in model.clusters_] == [[0, 1], [2]]
        assert model.labels_ == [0, 0, 1]

    @pytest.mark.parametrize("linkage", LINKAGES)
    @PROPERTY
    @given(samples=SAMPLES, requested_k=st.integers(1, 8))
    def test_tree_linkage_and_distance_matrix_invariants(
        self, linkage: Linkage, samples: list[list[float]], requested_k: int
    ) -> None:
        """Clusters partition all samples, linkage records n-k merges, and Lance-Williams matches direct linkage."""
        n = len(samples)
        n_cluster = min(requested_k, n)
        model = AGNES(n_cluster=n_cluster, linkage=linkage).fit(samples)

        assert len(model.clusters_) == n_cluster
        assert len(model.linkage_matrix_) == n - n_cluster
        assert all(len(row) == 4 for row in model.linkage_matrix_)
        assert sorted(i for c in model.clusters_ for i in c.sample_indices) == list(range(n))
        for label, cluster in enumerate(model.clusters_):
            assert cluster.sample_indices == [i for i, assigned in enumerate(model.labels_) if assigned == label]

        root = model.cluster_tree_
        assert isinstance(root, ClusterTree)
        assert root.sample_indices == list(range(n))
        if n_cluster == 1:
            assert root is model.clusters_[0]
        else:
            assert root.cluster_index == -1
            assert root.children == model.clusters_

        for i in range(n_cluster):
            assert model.distance_matrix_[i][i] == 0.0
            for j in range(i + 1, n_cluster):
                expected = direct_linkage_distance(
                    samples, model.clusters_[i].sample_indices, model.clusters_[j].sample_indices, linkage
                )
                assert model.distance_matrix_[i][j] == pytest.approx(expected, rel=1e-12, abs=1e-12)


class TestModelLifecycle:
    def test_constructor_excludes_training_state(self) -> None:
        """Fitted attributes start empty and cannot be supplied to the constructor."""
        model = AGNES(n_cluster=2)
        assert {"distance_matrix_", "clusters_", "labels_", "cluster_tree_", "linkage_matrix_"}.isdisjoint(
            signature(AGNES).parameters
        )
        assert model.distance_matrix_ == []
        assert model.clusters_ == []
        assert model.labels_ == []
        assert model.cluster_tree_ is None
        assert model.linkage_matrix_ == []

    @PROPERTY
    @given(first=SAMPLES, second=SAMPLES)
    def test_refit_replaces_state_and_preserves_configuration(
        self, first: list[list[float]], second: list[list[float]]
    ) -> None:
        """A successful refit keeps its configuration and replaces all previous fitted attributes."""
        model = AGNES(n_cluster=2, linkage="average")
        fresh = AGNES(n_cluster=2, linkage="average")
        model.fit(first).fit(second)
        for name in signature(AGNES).parameters:
            assert getattr(model, name) == getattr(fresh, name)
        assert tree_state(model) == tree_state(fresh.fit(second))

    @pytest.mark.parametrize("samples", [[[math.nan], [0.0]], [[-1.7e308], [1.7e308]]])
    def test_failed_refit_preserves_previous_result(self, samples: list[list[float]]) -> None:
        """Validation and numerical failures must leave the previous fitted state intact."""
        model = AGNES(n_cluster=2).fit([[0.0], [10.0]])
        previous = tree_state(model)
        with pytest.raises(ValueError, match="numeric|floating-point range"):
            model.fit(samples)
        assert tree_state(model) == previous

    def test_failed_refit_after_mutating_linkage_preserves_previous_result(self) -> None:
        """Mutating linkage to an invalid value before refit fails without corrupting the model."""
        model = AGNES(n_cluster=2).fit([[0.0], [10.0]])
        previous_labels = model.labels_.copy()
        previous_clusters = [c.sample_indices.copy() for c in model.clusters_]
        model.linkage = "invalid"  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError, match="Invalid linkage method"):
            model.fit([[0.0], [10.0]])
        assert model.labels_ == previous_labels
        assert [c.sample_indices for c in model.clusters_] == previous_clusters

    @PROPERTY
    @given(samples=SAMPLES)
    @example(samples=[[0.0], [0.1], [4.0], [4.1]])
    def test_fit_owns_its_data(self, samples: list[list[float]]) -> None:
        """Training leaves caller inputs unchanged and later mutations do not affect the fitted model."""
        original = [row.copy() for row in samples]
        model = AGNES(n_cluster=2).fit(samples)
        assert samples == original
        fitted = tree_state(model)
        samples[0][0] += 100
        samples.clear()
        assert tree_state(model) == fitted

    def test_fit_predict_returns_independent_labels(self) -> None:
        """Mutating the returned list must leave training labels intact."""
        model = AGNES(n_cluster=2)
        labels = model.fit_predict([[0.0], [10.0]])
        assert labels == [0, 1]
        labels.clear()
        assert model.labels_ == [0, 1]


class TestNumericalStability:
    @pytest.mark.parametrize(
        ("first", "second"),
        [([-1e308], [1e308]), ([-(10**308)], [10**308]), ([0.0, 0.0], [1.5e308, 1.5e308])],
    )
    def test_fit_rejects_unrepresentable_distances(self, first: list[float], second: list[float]) -> None:
        """Report overflow in either a coordinate difference or the final Euclidean norm."""
        with pytest.raises(ValueError, match="floating-point range"):
            AGNES(n_cluster=1).fit([first, second])

    @pytest.mark.parametrize("linkage", LINKAGES)
    @pytest.mark.parametrize("exponent", [-250, 0, 250])
    def test_clustering_preserves_small_and_large_scales(self, linkage: Linkage, exponent: int) -> None:
        """Scaling coordinates keeps merge decisions invariant across extreme scales."""
        scale = 10.0**exponent
        samples = [[x * scale] for x in (0, 2, 10, 11)]
        model = AGNES(n_cluster=2, linkage=linkage).fit(samples)
        assert [c.sample_indices for c in model.clusters_] == [[0, 1], [2, 3]]
        assert model.distance_matrix_[0][0] == 0.0
        assert model.distance_matrix_[1][1] == 0.0
        assert math.isfinite(model.distance_matrix_[0][1])
