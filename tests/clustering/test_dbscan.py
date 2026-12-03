"""DBSCAN contracts, from input validation through numerical limits."""

import math
from copy import deepcopy
from inspect import signature

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.metrics import adjusted_rand_score

from toyml.clustering import DBSCAN

PROPERTY = settings(max_examples=50, derandomize=True, database=None, deadline=None)
SAMPLES = st.lists(st.tuples(st.integers(-5, 5), st.integers(-5, 5)), min_size=1, max_size=10).map(
    lambda rows: [[float(x), float(y)] for x, y in rows]
)


def fitted_state(model: DBSCAN) -> tuple[list[list[int]], set[int], list[int], list[int]]:
    """Snapshot the public fit result so a later mutation cannot change the reference."""
    return deepcopy((model.clusters_, model.core_objects_, model.noises_, model.labels_))


@pytest.fixture
def dataset() -> list[list[float]]:
    return [[1.0, 2.0], [2.0, 2.0], [2.0, 3.0], [8.0, 7.0], [8.0, 8.0], [25.0, 80.0]]


class TestInputValidation:
    @pytest.mark.parametrize("eps", [0.0, -1.0, math.nan, math.inf, 10**400])
    def test_rejects_invalid_eps(self, eps: float) -> None:
        """Require a finite, strictly positive neighborhood radius."""
        with pytest.raises(ValueError, match="eps"):
            DBSCAN(eps=eps).fit([[0.0]])

    @pytest.mark.parametrize("min_samples", [0, -1])
    def test_rejects_invalid_min_samples(self, min_samples: int) -> None:
        """Require at least one sample in a core neighborhood."""
        with pytest.raises(ValueError, match="min_samples"):
            DBSCAN(min_samples=min_samples).fit([[0.0]])

    @pytest.mark.parametrize("samples", [[], [[]], [[0.0], [1.0, 2.0]], [[math.nan]], [[math.inf]], [[10**400]]])
    def test_rejects_invalid_feature_matrices(self, samples: list[list[float]]) -> None:
        """Reject empty, ragged, or nonfinite training data before clustering."""
        with pytest.raises(ValueError, match="sample|feature|dimension|numeric"):
            DBSCAN(eps=1.0, min_samples=1).fit(samples)


class TestClustering:
    def test_separates_clusters_and_identifies_core_and_noise(self, dataset: list[list[float]]) -> None:
        """Discover both dense groups, mark their core indices, and isolate the outlier."""
        model = DBSCAN(eps=3, min_samples=2).fit(dataset)
        assert {frozenset(cluster) for cluster in model.clusters_} == {frozenset({0, 1, 2}), frozenset({3, 4})}
        assert model.core_objects_ == {0, 1, 2, 3, 4}
        assert model.noises_ == [5]

    @pytest.mark.parametrize(("eps", "expected_clusters"), [(0.1, 0), (100.0, 1)])
    def test_extreme_eps_produces_all_noise_or_single_cluster(
        self, dataset: list[list[float]], eps: float, expected_clusters: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Tiny eps leaves every sample as noise with a warning; huge eps merges all samples into one cluster."""
        model = DBSCAN(eps=eps, min_samples=2).fit(dataset)
        assert len(model.clusters_) == expected_clusters
        if expected_clusters:
            assert set(model.clusters_[0]) == set(range(len(dataset)))
            assert model.noises_ == []
        else:
            assert model.noises_ == list(range(len(dataset)))
            assert "No core objects found" in caplog.text

    @pytest.mark.parametrize(("eps", "min_samples"), [(3.0, 2), (100.0, 2), (3.0, 3)])
    def test_fit_predict_matches_sklearn(self, dataset: list[list[float]], eps: float, min_samples: int) -> None:
        """Agree with scikit-learn on cluster partitions and noise indices."""
        model = DBSCAN(eps=eps, min_samples=min_samples)
        labels = model.fit_predict(dataset)
        expected = SklearnDBSCAN(eps=eps, min_samples=min_samples).fit_predict(dataset).tolist()
        assert adjusted_rand_score(expected, labels) == 1.0
        assert [i for i, label in enumerate(labels) if label == -1] == [
            i for i, label in enumerate(expected) if label == -1
        ]
        assert model.labels_ == labels

    def test_noise_excludes_clustered_border_points(self) -> None:
        """Border points belong to their neighboring core point's cluster, never to noises_."""
        model = DBSCAN(eps=0.21, min_samples=4).fit([[0.0], [0.1], [0.2], [0.3], [0.6]])
        assert model.labels_ == [0, 0, 0, 0, -1]
        assert model.clusters_ == [[0, 1, 2, 3]]
        assert model.core_objects_ == {1, 2}
        assert model.noises_ == [4]

    def test_shared_border_point_is_assigned_once(self) -> None:
        """A border point reachable from two clusters joins one cluster without duplication."""
        samples = [[-0.6], [-0.6], [-0.6], [0.0], [0.9], [1.8], [2.4], [2.4], [2.4]]
        model = DBSCAN(eps=1.0, min_samples=4).fit(samples)
        assert model.clusters_ == [[0, 1, 2, 3, 4], [5, 6, 7, 8]]
        assert model.core_objects_ == {0, 1, 2, 3, 5, 6, 7, 8}
        assert model.noises_ == []
        assert model.labels_ == [0, 0, 0, 0, 0, 1, 1, 1, 1]

    @PROPERTY
    @given(
        samples=SAMPLES,
        eps=st.floats(min_value=0.5, max_value=10.0),
        min_samples=st.integers(min_value=1, max_value=5),
    )
    def test_clusters_noises_and_labels_are_consistent(
        self, samples: list[list[float]], eps: float, min_samples: int
    ) -> None:
        """Clusters and noises partition all indices and agree with labels_ and core_objects_."""
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(samples)
        assert model.noises_ == [i for i, label in enumerate(model.labels_) if label == -1]
        clustered = [idx for cluster in model.clusters_ for idx in cluster]
        assert len(clustered) + len(model.noises_) == len(samples)
        assert set(clustered) | set(model.noises_) == set(range(len(samples)))
        assert set(clustered).isdisjoint(model.noises_)
        for cluster_id, cluster in enumerate(model.clusters_):
            assert all(model.labels_[idx] == cluster_id for idx in cluster)
        assert all(model.labels_[idx] != -1 for idx in model.core_objects_)


class TestModelLifecycle:
    def test_constructor_excludes_training_state(self) -> None:
        """Fitted attributes start empty and cannot be supplied to the constructor."""
        model = DBSCAN(eps=2, min_samples=1)
        assert {"clusters_", "core_objects_", "noises_", "labels_"}.isdisjoint(signature(DBSCAN).parameters)
        assert model.clusters_ == []
        assert model.core_objects_ == set()
        assert model.noises_ == []
        assert model.labels_ == []

    @PROPERTY
    @given(first=SAMPLES, second=SAMPLES)
    def test_refit_replaces_state_and_preserves_configuration(
        self, first: list[list[float]], second: list[list[float]]
    ) -> None:
        """A successful refit keeps its configuration and replaces all previous fitted attributes."""
        model = DBSCAN(eps=2.0, min_samples=2)
        fresh = DBSCAN(eps=2.0, min_samples=2)
        model.fit(first).fit(second)
        for name in signature(DBSCAN).parameters:
            assert getattr(model, name) == getattr(fresh, name)
        assert fitted_state(model) == fitted_state(fresh.fit(second))

    @given(offset=st.integers(-20, 20), count=st.integers(2, 8))
    def test_refit_to_all_noise_replaces_previous_clusters(self, offset: int, count: int) -> None:
        """Refitting onto sparse data clears prior clusters and core objects."""
        model = DBSCAN(eps=0.1, min_samples=2).fit([[0.0], [0.01]])
        samples = [[float(offset + i)] for i in range(count)]
        assert model.fit_predict(samples) == [-1] * count
        assert model.clusters_ == []
        assert model.core_objects_ == set()
        assert model.noises_ == list(range(count))

    @pytest.mark.parametrize("samples", [[[math.nan], [0.0]], [[-1.7e308], [1.7e308]]])
    def test_failed_refit_preserves_previous_result(self, samples: list[list[float]]) -> None:
        """Validation and numerical failures must leave the previous fit intact."""
        model = DBSCAN(eps=1.0, min_samples=2).fit([[0.0], [0.5], [10.0]])
        previous = fitted_state(model)
        with pytest.raises(ValueError, match="numeric|floating-point range"):
            model.fit(samples)
        assert fitted_state(model) == previous

    @PROPERTY
    @given(samples=SAMPLES)
    @example(samples=[[0.0], [0.1], [4.0], [4.1]])
    def test_fit_owns_its_result(self, samples: list[list[float]]) -> None:
        """Training leaves caller-owned rows intact and later input mutations cannot change the fit."""
        original = [row.copy() for row in samples]
        model = DBSCAN(eps=2.0, min_samples=1).fit(samples)
        assert samples == original
        fitted = fitted_state(model)
        samples[0][0] += 100
        samples.clear()
        assert fitted_state(model) == fitted

    def test_fit_predict_returns_independent_labels(self) -> None:
        """Mutating the returned list must leave training labels intact."""
        model = DBSCAN(eps=2.0, min_samples=1)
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
            DBSCAN(eps=1.0, min_samples=2).fit([first, second])

    @pytest.mark.parametrize("exponent", [-250, 0, 250])
    def test_clustering_preserves_small_and_large_scales(self, exponent: int) -> None:
        """Scaling coordinates and eps together yields the same clusters without underflow or overflow."""
        scale = 10.0**exponent
        samples = [[x * scale, y * scale] for x, y in [(0, 0), (1, 0), (10, 0)]]
        model = DBSCAN(eps=1.5 * scale, min_samples=2).fit(samples)
        assert model.labels_ == [0, 0, -1]
        assert model.clusters_ == [[0, 1]]
        assert model.noises_ == [2]
