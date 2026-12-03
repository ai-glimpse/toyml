from dataclasses import asdict, fields

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.metrics import adjusted_rand_score

from toyml.clustering.dbscan import DBSCAN

TRAINING_DATA = st.lists(st.integers(1, 30), min_size=4, max_size=8, unique=True).map(
    lambda xs: [[float(x), float(x % 5)] for x in xs]
)
PROPERTY = settings(max_examples=30, deadline=None, derandomize=True, database=None)


@pytest.fixture
def dataset() -> list[list[float]]:
    return [[1.0, 2.0], [2.0, 2.0], [2.0, 3.0], [8.0, 7.0], [8.0, 8.0], [25.0, 80.0]]


def test_clustering(dataset: list[list[float]]) -> None:
    model = DBSCAN(eps=3, min_samples=2).fit(dataset)
    assert {frozenset(cluster) for cluster in model.clusters_} == {frozenset({0, 1, 2}), frozenset({3, 4})}
    assert model.core_objects_ == {0, 1, 2, 3, 4}
    assert model.noises_ == [5]


@pytest.mark.parametrize(("eps", "expected_clusters"), [(0.1, 0), (100.0, 1)])
def test_cluster_counts(dataset: list[list[float]], eps: float, expected_clusters: int) -> None:
    model = DBSCAN(eps=eps, min_samples=2).fit(dataset)
    assert len(model.clusters_) == expected_clusters
    if expected_clusters:
        assert set(model.clusters_[0]) == set(range(len(dataset)))


@pytest.mark.parametrize(("eps", "min_samples"), [(3.0, 2), (100.0, 2), (3.0, 3)])
def test_fit_predict_matches_sklearn(dataset: list[list[float]], eps: float, min_samples: int) -> None:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(dataset)
    expected = SklearnDBSCAN(eps=eps, min_samples=min_samples).fit_predict(dataset).tolist()
    assert adjusted_rand_score(expected, labels) == 1.0
    assert [i for i, label in enumerate(labels) if label == -1] == [
        i for i, label in enumerate(expected) if label == -1
    ]
    assert model.labels_ == labels


def test_dbscan_noise_excludes_border_points() -> None:
    """Border points visited before or after their core points belong to the cluster, not noises_."""
    model = DBSCAN(eps=0.21, min_samples=4).fit([[0.0], [0.1], [0.2], [0.3], [0.6]])
    assert model.labels_ == [0, 0, 0, 0, -1]
    assert model.clusters_ == [[0, 1, 2, 3]]
    assert model.core_objects_ == {1, 2}
    assert model.noises_ == [4]


def test_shared_border_point_stays_in_first_cluster() -> None:
    """A border point reachable from two clusters is assigned once and not stolen by the second cluster."""
    samples = [[-0.6], [-0.6], [-0.6], [0.0], [0.9], [1.8], [2.4], [2.4], [2.4]]
    model = DBSCAN(eps=1.0, min_samples=4).fit(samples)
    assert model.clusters_ == [[0, 1, 2, 3, 4], [5, 6, 7, 8]]
    assert model.core_objects_ == {0, 1, 2, 3, 5, 6, 7, 8}
    assert model.noises_ == []
    assert model.labels_ == [0, 0, 0, 0, 0, 1, 1, 1, 1]


@PROPERTY
@given(
    data=TRAINING_DATA,
    eps=st.floats(min_value=0.5, max_value=10.0),
    min_samples=st.integers(min_value=1, max_value=5),
)
def test_clusters_noises_and_labels_are_consistent(data: list[list[float]], eps: float, min_samples: int) -> None:
    model = DBSCAN(eps=eps, min_samples=min_samples).fit(data)
    assert model.noises_ == [i for i, label in enumerate(model.labels_) if label == -1]
    clustered = [idx for cluster in model.clusters_ for idx in cluster]
    assert len(clustered) + len(model.noises_) == len(data)
    assert set(clustered) | set(model.noises_) == set(range(len(data)))
    assert set(clustered).isdisjoint(model.noises_)
    for cluster_id, cluster in enumerate(model.clusters_):
        assert all(model.labels_[idx] == cluster_id for idx in cluster)
    assert all(model.labels_[idx] != -1 for idx in model.core_objects_)


@given(offset=st.integers(-20, 20), count=st.integers(2, 8))
def test_refit_to_all_noise_replaces_previous_clusters(offset: int, count: int) -> None:
    model = DBSCAN(eps=0.1, min_samples=2).fit([[0.0], [0.01]])
    samples = [[float(offset + i)] for i in range(count)]
    assert model.fit_predict(samples) == [-1] * count
    assert model.clusters_ == []
    assert model.core_objects_ == set()
    assert model.noises_ == list(range(count))


@PROPERTY
@given(first=TRAINING_DATA, second=TRAINING_DATA)
def test_dbscan_refit_preserves_configuration_and_replaces_state(
    first: list[list[float]], second: list[list[float]]
) -> None:
    model = DBSCAN(eps=2, min_samples=1)
    fresh = DBSCAN(eps=2, min_samples=1)
    model.fit(first)
    model.fit(second)
    for field in fields(model):
        if field.init:
            assert getattr(model, field.name) == getattr(fresh, field.name)
    fresh.fit(second)
    assert asdict(model) == asdict(fresh)


@PROPERTY
@given(data=TRAINING_DATA)
def test_dbscan_fit_owns_its_data(data: list[list[float]]) -> None:
    original = [row.copy() for row in data]
    model = DBSCAN(eps=2, min_samples=1)
    model.fit(data)
    assert data == original
    trained = asdict(model)
    data[0][0] += 100
    data.clear()
    assert asdict(model) == trained


def test_constructor_excludes_training_state() -> None:
    model = DBSCAN(eps=2, min_samples=1)
    assert all(not f.init for f in fields(model) if f.name.endswith("_") or f.name.startswith("_"))


@PROPERTY
@given(data=TRAINING_DATA)
def test_fit_predict_returns_independent_labels(data: list[list[float]]) -> None:
    model = DBSCAN(eps=2, min_samples=1)
    labels = model.fit_predict(data)
    original = model.labels_.copy()
    labels[:] = [99] * len(labels)
    assert model.labels_ == original


def test_fit_preserves_input() -> None:
    samples = [[0.0], [0.1], [4.0], [4.1]]
    original = [row.copy() for row in samples]
    DBSCAN(eps=0.2, min_samples=2).fit(samples)
    assert samples == original
