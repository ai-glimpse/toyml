"""AdaBoost contracts and the properties of each boosting round."""

import math
from inspect import signature

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from toyml.ensemble.adaboost import AdaBoost, BaseWeakLearner, OneDimensionClassifier

PROPERTY = settings(max_examples=50, derandomize=True, database=None, deadline=None)
SAMPLES = [[float(i)] for i in range(10)]
LABELS = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]


def scripted_weak_learner(
    rounds: list[list[int]], observed_weights: list[list[float]] | None = None
) -> type[BaseWeakLearner]:
    """Control predictions while exercising AdaBoost's own error calculation."""

    class ScriptedLearner(BaseWeakLearner):
        def fit(self, dataset: list[list[float]], weights: list[float], labels: list[int]) -> BaseWeakLearner:
            self.predictions = rounds.pop(0)
            if observed_weights is not None:
                observed_weights.append(weights.copy())
            return self

        def predict(self, x: list[float]) -> int:
            return self.predictions[int(x[0])]

    return ScriptedLearner


class TestInputValidation:
    @pytest.mark.parametrize("count", [0, -1, True, 1.5])
    def test_round_count_is_a_positive_integer(self, count: int) -> None:
        with pytest.raises(ValueError, match="n_weak_learner"):
            AdaBoost(OneDimensionClassifier, count).fit([[0.0], [1.0]], [-1, 1])

    @pytest.mark.parametrize("samples", [[], [[]], [[0.0], [1.0, 2.0]], [[math.nan]], [[math.inf]], [[10**400]]])
    def test_rejects_empty_ragged_or_nonfinite_data(self, samples: list[list[float]]) -> None:
        with pytest.raises(ValueError, match="sample|feature|numeric|dimension"):
            AdaBoost(OneDimensionClassifier).fit(samples, [1] * len(samples))

    @pytest.mark.parametrize("labels", [[], [1], [1, 1, 1], [0, 1], [True, 1]])
    def test_requires_one_binary_label_per_sample(self, labels: list[int]) -> None:
        with pytest.raises(ValueError, match="label|Labels"):
            AdaBoost(OneDimensionClassifier).fit([[0.0], [1.0]], labels)

    @pytest.mark.parametrize("point", [[], [0.0, 1.0], [math.nan], [math.inf]])
    def test_query_matches_fitted_dimension(self, point: list[float]) -> None:
        model = AdaBoost(OneDimensionClassifier).fit([[0.0], [1.0]], [-1, 1])
        with pytest.raises(ValueError, match="dimension|numeric"):
            model.predict(point)

    @pytest.mark.parametrize("prediction", [0, True, math.nan])
    def test_rejects_invalid_weak_learner_predictions(self, prediction: int) -> None:
        model = AdaBoost(scripted_weak_learner([[prediction, 1]]))
        with pytest.raises(ValueError, match="predictions"):
            model.fit([[0.0], [1.0]], [1, 1])


class TestBoostingIteration:
    def test_next_round_receives_reweighted_samples(self) -> None:
        """One error among four gets half the next distribution's mass."""
        observed: list[list[float]] = []
        learner = scripted_weak_learner([[-1, 1, 1, 1], [1, -1, 1, 1]], observed)
        model = AdaBoost(learner, 2).fit([[float(i)] for i in range(4)], [1] * 4)
        assert observed[0] == [0.25] * 4
        assert observed[1] == pytest.approx([0.5, 1 / 6, 1 / 6, 1 / 6])
        assert [alpha for alpha, _ in model._ensemble] == pytest.approx([0.5 * math.log(3), 0.5 * math.log(5)])
        assert model.predict_labels_ == [1, -1, 1, 1]

    @PROPERTY
    @given(error=st.floats(min_value=0.001, max_value=0.499, allow_nan=False))
    def test_reweighting_balances_correct_and_incorrect_mass(self, error: float) -> None:
        """The exponential update puts half the mass on each side of the current error."""
        alpha = 0.5 * math.log((1 - error) / error)
        updated = AdaBoost._update_weights([error, 1 - error], [1, 1], [-1, 1], alpha)
        assert updated == pytest.approx([0.5, 0.5])
        assert updated[0] / updated[1] > error / (1 - error)

    def test_equal_votes_choose_positive_label(self) -> None:
        learner = scripted_weak_learner([[-1], [1]])
        negative = learner().fit([[0.0]], [1.0], [1])
        positive = learner().fit([[0.0]], [1.0], [1])
        assert AdaBoost._vote([0.0], [(1.0, negative), (1.0, positive)]) == 1
        assert AdaBoost._vote([0.0], [(2.0, negative), (1.0, positive)]) == -1


class TestEarlyStopping:
    @pytest.mark.parametrize("count", [1, 5])
    def test_first_perfect_learner_stops(self, count: int) -> None:
        rounds = [[-1, 1]]
        model = AdaBoost(scripted_weak_learner(rounds), count).fit([[0.0], [1.0]], [-1, 1])
        assert model.predict_labels_ == [-1, 1]
        assert model.training_error_rate_ == 0
        assert [alpha for alpha, _ in model._ensemble] == [1.0]

    @pytest.mark.parametrize("predictions", [[-1, 1], [-1, -1]])
    def test_first_ineffective_learner_leaves_model_unfitted(self, predictions: list[int]) -> None:
        model = AdaBoost(scripted_weak_learner([predictions]))
        with pytest.raises(ValueError, match="less than 0.5"):
            model.fit([[0.0], [1.0]], [1, 1])
        assert model.predict_labels_ is model.training_error_rate_ is None
        with pytest.raises(ValueError, match="not fitted"):
            model.predict([0.0])

    @pytest.mark.parametrize("predictions", [[-1, 1, 1, 1], [-1, -1, 1, 1], [-1, -1, -1, -1]])
    def test_later_ineffective_learner_is_discarded(
        self, predictions: list[int], caplog: pytest.LogCaptureFixture
    ) -> None:
        first = [-1, 1, 1, 1]
        rounds = [first, predictions, [1] * 4]
        model = AdaBoost(scripted_weak_learner(rounds)).fit([[float(i)] for i in range(4)], [1] * 4)
        assert len(rounds) == 1
        assert len(model._ensemble) == 1
        assert model.predict_labels_ == first
        assert model.training_error_rate_ == 0.25
        assert not caplog.records

    def test_later_perfect_learner_stops(self) -> None:
        rounds = [[-1, 1, 1, 1], [1] * 4, [-1] * 4]
        model = AdaBoost(scripted_weak_learner(rounds)).fit([[float(i)] for i in range(4)], [1] * 4)
        assert len(rounds) == 1
        assert model.predict_labels_ == [1] * 4
        assert model.training_error_rate_ == 0


class TestModelLifecycle:
    def test_textbook_example_and_training_summary(self) -> None:
        model = AdaBoost(OneDimensionClassifier, 3)
        assert model.fit(SAMPLES, LABELS) is model
        assert model.predict_labels_ == [model.predict(row) for row in SAMPLES] == LABELS
        assert model.training_error_rate_ == 0
        assert model.predict([1.5]) == 1

    @pytest.mark.parametrize("model", [AdaBoost(OneDimensionClassifier), OneDimensionClassifier()])
    def test_constructor_and_unfitted_state(self, model: AdaBoost | OneDimensionClassifier) -> None:
        assert all(not name.startswith("_") and not name.endswith("_") for name in signature(type(model)).parameters)
        with pytest.raises(ValueError, match="not.*fitted"):
            model.predict([0.0])

    @PROPERTY
    @given(first=st.integers(-10, 10), second=st.integers(-10, 10))
    def test_refit_matches_fresh_model(self, first: int, second: int) -> None:
        first_samples = [[point[0] + first] for point in SAMPLES]
        second_samples = [[point[0] + second] for point in SAMPLES]
        model = AdaBoost(OneDimensionClassifier, 3).fit(first_samples, LABELS).fit(second_samples, LABELS)
        fresh = AdaBoost(OneDimensionClassifier, 3).fit(second_samples, LABELS)
        assert model.n_weak_learner == 3
        assert model.predict_labels_ == fresh.predict_labels_
        assert model.training_error_rate_ == fresh.training_error_rate_
        assert [model.predict(row) for row in second_samples] == [fresh.predict(row) for row in second_samples]

    @pytest.mark.parametrize("failure", ["validation", "ineffective", "prediction"])
    def test_failed_refit_preserves_previous_model(self, failure: str) -> None:
        rounds = [[-1, 1], [-1, -1] if failure == "ineffective" else [0, 1]]
        model = AdaBoost(scripted_weak_learner(rounds)).fit([[0.0], [1.0]], [-1, 1])
        with pytest.raises(ValueError, match="sample|less than|predictions"):
            model.fit([] if failure == "validation" else [[0.0], [1.0]], [-1, 1])
        assert model.predict_labels_ == [-1, 1]
        assert model.training_error_rate_ == 0
        assert [model.predict([float(i)]) for i in range(2)] == [-1, 1]

    def test_inputs_and_training_summary_do_not_control_inference(self) -> None:
        samples = [row.copy() for row in SAMPLES]
        labels = LABELS.copy()
        model = AdaBoost(OneDimensionClassifier, 3).fit(samples, labels)
        assert samples == SAMPLES
        assert labels == LABELS
        samples[0][0] = 100
        labels.clear()
        assert model.predict_labels_ is not None
        model.predict_labels_.clear()
        assert [model.predict(row) for row in SAMPLES] == LABELS


class TestOneDimensionClassifier:
    def test_threshold_predictions_and_independent_summary(self) -> None:
        model = OneDimensionClassifier().fit([[0.0], [1.0]], [0.5, 0.5], [-1, 1])
        assert model.predict([0.5]) == -1
        assert model.predict([1.0]) == 1
        assert model.get_error_rate() == 0
        result = model.get_predict_labels()
        result.clear()
        assert model.get_predict_labels() == [-1, 1]

    def test_unfitted_accessors_fail(self) -> None:
        model = OneDimensionClassifier()
        with pytest.raises(ValueError, match="not fitted"):
            model.get_error_rate()
        with pytest.raises(ValueError, match="not fitted"):
            model.get_predict_labels()
