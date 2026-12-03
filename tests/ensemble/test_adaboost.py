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
    @pytest.mark.parametrize("count", [0, -1])
    def test_round_count_is_positive(self, count: int) -> None:
        with pytest.raises(ValueError, match="n_weak_learner"):
            AdaBoost(OneDimensionClassifier, count).fit([[0.0], [1.0]], [-1, 1])

    @pytest.mark.parametrize("samples", [[], [[]], [[0.0], [1.0, 2.0]], [[math.nan]], [[math.inf]], [[10**400]]])
    def test_rejects_empty_ragged_or_nonfinite_data(self, samples: list[list[float]]) -> None:
        with pytest.raises(ValueError, match="sample|feature|numeric|dimension"):
            AdaBoost(OneDimensionClassifier).fit(samples, [1] * len(samples))

    @pytest.mark.parametrize("labels", [[], [1], [1, 1, 1], [0, 1]])
    def test_requires_one_binary_label_per_sample(self, labels: list[int]) -> None:
        with pytest.raises(ValueError, match="label|Labels"):
            AdaBoost(OneDimensionClassifier).fit([[0.0], [1.0]], labels)

    @pytest.mark.parametrize("point", [[], [0.0, 1.0], [math.nan], [math.inf]])
    def test_query_matches_fitted_dimension(self, point: list[float]) -> None:
        model = AdaBoost(OneDimensionClassifier).fit([[0.0], [1.0]], [-1, 1])
        with pytest.raises(ValueError, match="dimension|numeric"):
            model.predict(point)

    @pytest.mark.parametrize("prediction", [0, math.nan])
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
        weights = [error / 4, 3 * error / 4, (1 - error) / 3, 2 * (1 - error) / 3]
        updated = AdaBoost._update_weights(weights, [1] * 4, [-1, -1, 1, 1], error)
        assert updated == pytest.approx([1 / 8, 3 / 8, 1 / 6, 1 / 3])
        assert math.fsum(updated) == pytest.approx(1.0)
        assert updated[0] / updated[2] > weights[0] / weights[2]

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

    @pytest.mark.parametrize("label", [-1, 1])
    def test_later_perfect_learner_dominates_a_stronger_previous_vote(self, label: int) -> None:
        """An earlier error of 0.1 gives alpha > 1, which must not outvote perfection."""
        rounds = [[-label] + [label] * 9, [label] * 10]
        model = AdaBoost(scripted_weak_learner(rounds)).fit(SAMPLES, [label] * 10)
        assert model.predict_labels_ == [label] * 10
        assert model.training_error_rate_ == 0
        assert [model.predict(row) for row in SAMPLES] == [label] * 10
        assert [alpha for alpha, _ in model._ensemble] == [1.0]

    @pytest.mark.parametrize("half_count", [1, 49])
    def test_constant_balanced_stump_is_ineffective(self, half_count: int) -> None:
        """Balanced constant data has exact error 0.5 even when 1/n rounds down."""
        samples = [[1.0]] * (2 * half_count)
        labels = [-1] * half_count + [1] * half_count
        with pytest.raises(ValueError, match="less than 0.5"):
            AdaBoost(OneDimensionClassifier).fit(samples, labels)

    @PROPERTY
    @given(
        pair=st.integers(3, 30).flatmap(lambda n: st.tuples(st.just(n), st.integers(1, (n - 1) // 2))),
    )
    def test_repeating_the_same_learner_stops_on_the_next_round(self, pair: tuple[int, int]) -> None:
        """After reweighting, identical predictions have weighted error 0.5 and must stop."""
        sample_count, error_count = pair
        first = [-1] * error_count + [1] * (sample_count - error_count)
        rounds = [first, first, [1] * sample_count]
        model = AdaBoost(scripted_weak_learner(rounds), n_weak_learner=3).fit(
            [[float(i)] for i in range(sample_count)],
            [1] * sample_count,
        )
        assert len(model._ensemble) == 1
        assert len(rounds) == 1

    def test_constant_single_class_stump_is_perfect(self) -> None:
        model = AdaBoost(OneDimensionClassifier).fit([[1.0], [1.0]], [-1, -1])
        assert model.predict([-100.0]) == model.predict([100.0]) == -1
        assert model.training_error_rate_ == 0


class TestNumericalLimits:
    def test_subnormal_error_has_a_finite_positive_vote(self) -> None:
        """A tiny nonzero error must not overflow the ratio or be treated as perfect."""
        tiny = math.ulp(0.0)
        reached_tiny = False

        class SubnormalErrorLearner(BaseWeakLearner):
            def fit(self, dataset: list[list[float]], weights: list[float], labels: list[int]) -> BaseWeakLearner:
                nonlocal reached_tiny
                if reached_tiny:
                    self.predictions = [-1] * len(labels)
                elif weights[0] == tiny:
                    reached_tiny = True
                    self.predictions = [-1] + [1] * (len(labels) - 1)
                else:
                    idx = min(range(1, len(labels)), key=weights.__getitem__)
                    self.predictions = [-1 if i == idx else 1 for i in range(len(labels))]
                return self

            def predict(self, x: list[float]) -> int:
                return self.predictions[int(x[0])]

        model = AdaBoost(SubnormalErrorLearner, n_weak_learner=2000).fit([[float(i)] for i in range(5)], [1] * 5)
        assert reached_tiny
        alpha, _ = model._ensemble[-1]
        assert math.isfinite(alpha)
        assert alpha == pytest.approx(-math.log(tiny) / 2)

    def test_tiny_misclassified_weight_can_be_recovered(self) -> None:
        tiny = math.ulp(0.0)
        updated = AdaBoost._update_weights([tiny, 1.0], [1, 1], [-1, 1], tiny)
        assert updated == pytest.approx([0.5, 0.5])

    def test_underflow_does_not_silently_remove_a_training_sample(self) -> None:
        with pytest.raises(ValueError, match="underflow"):
            AdaBoost._update_weights([math.ulp(0.0), math.ulp(0.0), 1.0], [1] * 3, [1, -1, 1], math.ulp(0.0))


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

    @pytest.mark.parametrize(
        ("points", "labels"),
        [([0.1, 0.2], [-1, 1]), ([0.0, 1e9], [1, -1]), ([0.1, 0.1, 0.2], [-1, -1, 1])],
    )
    def test_thresholds_follow_observed_values(self, points: list[float], labels: list[int]) -> None:
        model = OneDimensionClassifier().fit([[x] for x in points], [1.0] * len(points), labels)
        assert model.get_predict_labels() == labels
        assert model.get_error_rate() == 0
        assert len(model._get_candidate_cuts(points)) == len(set(points))

    @pytest.mark.parametrize(
        ("points", "labels", "weights", "prediction", "error"),
        [
            ([1.0], [-1], [1.0], -1, 0.0),
            ([1.0, 1.0], [-1, 1], [0.8, 0.2], -1, 0.2),
            ([1.0, 1.0], [-1, 1], [1.0, 1.0], 1, 0.5),
            ([0.0, 1.0], [-1, -1], [1.0, 1.0], -1, 0.0),
        ],
    )
    def test_constant_predictor_covers_degenerate_data(
        self, points: list[float], labels: list[int], weights: list[float], prediction: int, error: float
    ) -> None:
        model = OneDimensionClassifier().fit([[x] for x in points], weights, labels)
        assert model.get_error_rate() == pytest.approx(error)
        assert [model.predict([x]) for x in (-1e308, 0.0, 1e308)] == [prediction] * 3

    def test_weights_change_the_best_split(self) -> None:
        samples = [[0.0], [1.0], [2.0]]
        labels = [1, -1, 1]
        first = OneDimensionClassifier().fit(samples, [0.1, 0.6, 0.3], labels)
        second = OneDimensionClassifier().fit(samples, [0.3, 0.6, 0.1], labels)
        assert first.get_predict_labels() == [-1, -1, 1]
        assert second.get_predict_labels() == [1, -1, -1]
        assert first.get_error_rate() == second.get_error_rate() == pytest.approx(0.1)

    def test_ties_choose_lowest_internal_cut_then_positive_left(self) -> None:
        model = OneDimensionClassifier()
        mode, cut, error = model.get_best_cut([[0.0], [1.0], [2.0]], [1.0] * 3, [1, -1, 1])
        assert mode == model.SignMode.POS_NEG
        assert cut == 0.5
        assert error == pytest.approx(1 / 3)

    @pytest.mark.parametrize(
        "points",
        [
            [-1.7e308, 1.7e308],
            [1.6e308, 1.7e308],
            [1.0, math.nextafter(1.0, math.inf)],
            [-math.ulp(0.0), 0.0],
            [0.0, math.ulp(0.0)],
        ],
    )
    def test_midpoint_rounding_preserves_the_partition(self, points: list[float]) -> None:
        model = OneDimensionClassifier().fit([[x] for x in points], [1.0, 1.0], [-1, 1])
        assert model.get_predict_labels() == [-1, 1]
        assert model.get_error_rate() == 0

    @PROPERTY
    @given(
        rows=st.lists(
            st.tuples(st.integers(-5, 5), st.sampled_from([-1, 1]), st.integers(0, 10)), min_size=1, max_size=10
        ),
        scale=st.sampled_from([1e-200, 1.0, 1e200]),
    )
    def test_error_is_minimal_over_all_legal_partitions(self, rows: list[tuple[int, int, int]], scale: float) -> None:
        """Enumerate partitions at observed endpoints independently of production midpoints."""
        samples = [[float(x)] for x, _, _ in rows]
        labels = [label for _, label, _ in rows]
        weights = [weight + 1 for _, _, weight in rows]
        expected = min(
            sum(
                weight
                for (x, label, _), weight in zip(rows, weights, strict=True)
                if (left if x <= cut else -left) != label
            )
            / sum(weights)
            for cut in {x for x, _, _ in rows}
            for left in (-1, 1)
        )
        model = OneDimensionClassifier().fit(samples, [weight * scale for weight in weights], labels)
        assert model.get_error_rate() == pytest.approx(expected)
        assert model.get_predict_labels() == [model.predict(point) for point in samples]

    @pytest.mark.parametrize("weights", [[], [1.0], [-1.0, 2.0], [math.nan, 1.0], [math.inf, 1.0], [0.0, 0.0]])
    def test_invalid_weights_preserve_previous_fit(self, weights: list[float]) -> None:
        model = OneDimensionClassifier().fit([[0.0], [1.0]], [1.0, 1.0], [-1, 1])
        with pytest.raises(ValueError, match="weight|Weights"):
            model.fit([[0.0], [1.0]], weights, [1, -1])
        assert model.get_predict_labels() == [-1, 1]
        assert model.get_error_rate() == 0
        assert model.predict([1.0]) == 1

    @pytest.mark.parametrize("weights", [[0.0, 1.0], [1e308, 1e308]])
    def test_zero_weights_and_overflowing_raw_total_are_supported(self, weights: list[float]) -> None:
        model = OneDimensionClassifier().fit([[0.0], [1.0]], weights, [-1, 1])
        assert model.get_error_rate() == 0

    @pytest.mark.parametrize("point", [[], [math.nan]])
    def test_invalid_queries_fail_explicitly(self, point: list[float]) -> None:
        model = OneDimensionClassifier().fit([[0.0]], [1.0], [1])
        with pytest.raises(ValueError, match="feature|numeric"):
            model.predict(point)

    def test_only_first_feature_controls_prediction(self) -> None:
        model = OneDimensionClassifier().fit([[0.0, 100.0], [1.0, -100.0]], [1.0, 1.0], [-1, 1])
        assert model.predict([0.0, -1000.0]) == -1
        assert model.predict([1.0]) == 1
