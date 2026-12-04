"""Naive Bayes contracts, from input validation through probability estimation."""

import math
from dataclasses import asdict, fields
from inspect import signature

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.naive_bayes import CategoricalNB, GaussianNB, MultinomialNB

from toyml.classification import (
    BaseNaiveBayes,
    CategoricalNaiveBayes,
    GaussianNaiveBayes,
    MultinomialNaiveBayes,
)

NAIVE_BAYES_MODELS: tuple[type[BaseNaiveBayes], ...] = (
    GaussianNaiveBayes,
    MultinomialNaiveBayes,
    CategoricalNaiveBayes,
)
TRAINING_DATA = st.lists(st.integers(1, 30), min_size=4, max_size=8, unique=True).map(
    lambda xs: [[float(x), float(x % 5)] for x in xs]
)
PROPERTY = settings(max_examples=30, deadline=None, derandomize=True, database=None)


@pytest.fixture
def wikipedia_person_dataset() -> tuple[list[list[float]], list[int]]:
    """Reference: https://en.wikipedia.org/wiki/Naive_Bayes_classifier#Examples."""
    # Features: height (feet), weight (lbs), foot size (inches); labels: 0 male, 1 female.
    dataset = [
        [6.00, 180, 12],
        [5.92, 190, 11],
        [5.58, 170, 12],
        [5.92, 165, 10],
        [5.00, 100, 6],
        [5.50, 150, 8],
        [5.42, 130, 7],
        [5.75, 150, 9],
    ]
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    return dataset, labels


@pytest.fixture
def sklearn_count_dataset() -> tuple[list[list[float]], list[int]]:
    """Reference: https://scikit-learn.org/1.5/modules/generated/sklearn.naive_bayes.MultinomialNB.html."""
    rng = np.random.RandomState(1)
    dataset: list[list[float]] = rng.randint(5, size=(6, 100)).astype(float).tolist()
    labels: list[int] = [1, 2, 3, 4, 5, 6]
    return dataset, labels


class TestInputValidation:
    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    @pytest.mark.parametrize("samples", [[], [[]], [[0.0], [1.0, 2.0]], [[math.nan]], [[math.inf]], [[10**400]]])
    def test_rejects_invalid_feature_matrices(
        self, model_type: type[BaseNaiveBayes], samples: list[list[float]]
    ) -> None:
        """Reject empty, ragged, or nonfinite training data."""
        with pytest.raises(ValueError, match="sample|feature|dimension|numeric"):
            model_type().fit(samples, [0] * len(samples))

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    @pytest.mark.parametrize("labels", [[], [0], [0, 1, 1]])
    def test_rejects_mismatched_label_count(self, model_type: type[BaseNaiveBayes], labels: list[int]) -> None:
        """Require exactly one label per training sample instead of silently truncating."""
        with pytest.raises(ValueError, match="label"):
            model_type().fit([[0.0], [1.0]], labels)

    @pytest.mark.parametrize("var_smoothing", [-1.0, math.nan, math.inf, 10**400])
    def test_gaussian_rejects_invalid_var_smoothing(self, var_smoothing: float) -> None:
        """Require a finite, non-negative variance smoothing factor."""
        with pytest.raises(ValueError, match="var_smoothing"):
            GaussianNaiveBayes(var_smoothing=var_smoothing).fit([[0.0], [1.0]], [0, 1])

    @pytest.mark.parametrize("model_type", [MultinomialNaiveBayes, CategoricalNaiveBayes])
    @pytest.mark.parametrize("alpha", [-1.0, math.nan, math.inf, 10**400])
    def test_count_models_reject_invalid_alpha(
        self, model_type: type[MultinomialNaiveBayes | CategoricalNaiveBayes], alpha: float
    ) -> None:
        """Require a finite, non-negative additive smoothing parameter."""
        with pytest.raises(ValueError, match="alpha"):
            model_type(alpha=alpha).fit([[0.0], [1.0]], [0, 1])

    @pytest.mark.parametrize(
        ("var_smoothing", "dataset", "labels"),
        [
            (1e-9, [[1.0], [1.0]], [0, 1]),
            (0.0, [[0.0], [1.0], [2.0]], [0, 1, 1]),
        ],
        ids=["all-constant-features", "zero-smoothing-singleton-class"],
    )
    def test_gaussian_rejects_zero_smoothed_variance(
        self, var_smoothing: float, dataset: list[list[float]], labels: list[int]
    ) -> None:
        """Reject models whose smoothed class variances would cause log(0) or division by zero."""
        with pytest.raises(ValueError, match="variance"):
            GaussianNaiveBayes(var_smoothing=var_smoothing).fit(dataset, labels)

    def test_multinomial_rejects_negative_features_at_fit_and_predict(self) -> None:
        """Count features must be non-negative during both training and inference."""
        with pytest.raises(ValueError, match="non-negative"):
            MultinomialNaiveBayes().fit([[-1.0, 2.0], [1.0, 0.0]], [0, 1])
        model = MultinomialNaiveBayes().fit([[1.0, 2.0], [2.0, 1.0]], [0, 1])
        with pytest.raises(ValueError, match="non-negative"):
            model.predict([-0.5, 1.0])

    def test_multinomial_rejects_zero_total_smoothed_count(self) -> None:
        """With alpha=0, a class containing only zero counts cannot define feature probabilities."""
        with pytest.raises(ValueError, match="Total smoothed feature count"):
            MultinomialNaiveBayes(alpha=0.0).fit([[0.0, 0.0], [1.0, 2.0]], [0, 1])

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    @pytest.mark.parametrize("sample", [[], [1.0, 2.0], [math.nan], [math.inf], [10**400]])
    def test_inference_validates_query_sample(self, model_type: type[BaseNaiveBayes], sample: list[float]) -> None:
        """Require a finite query with the fitted feature dimension."""
        model = model_type().fit([[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1])
        with pytest.raises(ValueError, match="dimension|numeric"):
            model.predict(sample)
        with pytest.raises(ValueError, match="dimension|numeric"):
            model.predict_proba(sample)
        with pytest.raises(ValueError, match="dimension|numeric"):
            model.predict_log_proba(sample)


class TestGaussianNaiveBayes:
    @pytest.mark.parametrize(
        ("class_pairs", "expected_priors"),
        [
            ((4, 1), {2: 0.2, 5: 0.8}),
            ((1, 4), {2: 0.8, 5: 0.2}),
            ((1, 1), {2: 0.5, 5: 0.5}),
        ],
    )
    def test_class_priors_follow_training_frequencies(
        self, class_pairs: tuple[int, int], expected_priors: dict[int, float]
    ) -> None:
        """Identical class feature distributions leave posteriors equal to training priors."""
        dataset = [[-1.0], [1.0]] * sum(class_pairs)
        labels = [5] * (2 * class_pairs[0]) + [2] * (2 * class_pairs[1])
        model = GaussianNaiveBayes(unbiased_variance=False, var_smoothing=0).fit(dataset, labels)
        reference = GaussianNB(var_smoothing=0).fit(dataset, labels)
        probabilities = model.predict_proba([0.0])

        assert model.labels_ == [2, 5]
        assert model.class_count_ == 2
        assert model.class_prior_ == pytest.approx(expected_priors)
        assert probabilities == pytest.approx(expected_priors)
        assert model.predict_log_proba([0.0]) == pytest.approx(
            {label: math.log(prior) for label, prior in expected_priors.items()}
        )
        assert model.predict([0.0]) == reference.predict([[0.0]])[0]
        assert [probabilities[int(label)] for label in reference.classes_] == pytest.approx(
            reference.predict_proba([[0.0]])[0]
        )

    def test_matches_wikipedia_example(self, wikipedia_person_dataset: tuple[list[list[float]], list[int]]) -> None:
        """Unnormalized densities match the textbook Wikipedia calculation to relative precision."""
        dataset, labels = wikipedia_person_dataset
        model = GaussianNaiveBayes(unbiased_variance=True, var_smoothing=0).fit(dataset, labels)
        sample = [6.0, 130.0, 8.0]

        assert model.predict(sample) == 1
        unnormalized = model.predict_proba(sample, normalization=False)
        assert unnormalized[0] == pytest.approx(6.1984e-9, rel=1e-3)
        assert unnormalized[1] == pytest.approx(5.3778e-4, rel=1e-3)

    def test_matches_sklearn(self, wikipedia_person_dataset: tuple[list[list[float]], list[int]]) -> None:
        """Population variance with default smoothing matches scikit-learn GaussianNB."""
        dataset, labels = wikipedia_person_dataset
        sample = [6.0, 130.0, 8.0]
        sklearn_clf = GaussianNB().fit(dataset, labels)
        model = GaussianNaiveBayes(unbiased_variance=False, var_smoothing=1e-9).fit(dataset, labels)

        assert model.predict(sample) == sklearn_clf.predict([sample])[0]
        assert [model.predict_log_proba(sample)[c] for c in (0, 1)] == pytest.approx(
            sklearn_clf.predict_log_proba([sample])[0]
        )
        assert [model.predict_proba(sample)[c] for c in (0, 1)] == pytest.approx(sklearn_clf.predict_proba([sample])[0])

    def test_single_sample_class_uses_var_smoothing(self) -> None:
        """A singleton class has zero sample variance but succeeds when var_smoothing adds epsilon."""
        model = GaussianNaiveBayes(unbiased_variance=True, var_smoothing=1e-2).fit(
            [[0.0], [10.0], [12.0]],
            [0, 1, 1],
        )
        assert model.epsilon_ > 0.0
        assert model.variances_[0] == [pytest.approx(model.epsilon_)]
        assert model.predict([0.0]) == 0
        assert model.predict([11.0]) == 1

    def test_equal_posteriors_choose_smallest_label(self) -> None:
        """Tied class posteriors deterministically pick the smallest label regardless of input order."""
        model = GaussianNaiveBayes(unbiased_variance=False).fit(
            [[0.0], [2.0], [0.0], [2.0]],
            [10, 10, 3, 3],
        )
        assert model.predict([1.0]) == 3

    def test_large_scale_features_avoid_premature_overflow(self) -> None:
        """Scaling by standard deviation before squaring keeps large-scale z-scores finite."""
        scale = 1e100
        model = GaussianNaiveBayes(unbiased_variance=False).fit(
            [[0.0], [scale], [10 * scale], [11 * scale]],
            [0, 0, 1, 1],
        )
        assert model.predict([0.5 * scale]) == 0
        assert model.predict([10.5 * scale]) == 1

    @pytest.mark.parametrize(
        ("var_smoothing", "dataset"),
        [
            (1e-9, [[-1e200], [1e200], [0.0], [1.0]]),
            (1e20, [[-1e150], [1e150], [0.0], [1.0]]),
            (1.0, [[-1.2e154], [1.2e154], [-1.2e154], [1.2e154]]),
        ],
        ids=["variance-overflow", "epsilon-overflow", "smoothed-variance-overflow"],
    )
    def test_rejects_overflowing_variances(self, var_smoothing: float, dataset: list[list[float]]) -> None:
        """Reject datasets or smoothing factors whose variances exceed float64 range."""
        with pytest.raises(ValueError, match="Variance exceeds the floating-point range"):
            GaussianNaiveBayes(unbiased_variance=False, var_smoothing=var_smoothing).fit(dataset, [0, 0, 1, 1])

    def test_extreme_outlier_underflowing_all_densities_raises_value_error(self) -> None:
        """Raise explicitly instead of returning NaN when every class density underflows to zero."""
        model = GaussianNaiveBayes(unbiased_variance=False).fit([[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1])
        with pytest.raises(ValueError, match="zero probability"):
            model.predict([1e200])
        unnormalized = model.predict_log_proba([1e200], normalization=False)
        assert unnormalized == {0: -math.inf, 1: -math.inf}


class TestMultinomialNaiveBayes:
    def test_matches_sklearn(self, sklearn_count_dataset: tuple[list[list[float]], list[int]]) -> None:
        """Matches scikit-learn MultinomialNB on predictions, log probabilities, and probabilities."""
        dataset, labels = sklearn_count_dataset
        sample = dataset[2]
        sklearn_clf = MultinomialNB(alpha=1.0).fit(dataset, labels)
        model = MultinomialNaiveBayes(alpha=1.0).fit(dataset, labels)

        assert model.predict(sample) == sklearn_clf.predict([sample])[0]
        assert [model.predict_log_proba(sample)[c] for c in range(1, 7)] == pytest.approx(
            sklearn_clf.predict_log_proba([sample])[0]
        )
        assert [model.predict_proba(sample)[c] for c in range(1, 7)] == pytest.approx(
            sklearn_clf.predict_proba([sample])[0]
        )

    def test_zero_smoothing_handles_zero_count_features_without_nan(self) -> None:
        """With alpha=0, zero-count features yield -inf log prob without 0*(-inf) NaN."""
        model = MultinomialNaiveBayes(alpha=0.0).fit([[2.0, 0.0], [0.0, 3.0]], [0, 1])
        assert model.class_feature_log_prob_[0] == [0.0, -math.inf]
        assert model.class_feature_log_prob_[1] == [-math.inf, 0.0]
        assert model.predict([1.0, 0.0]) == 0
        assert model.predict_proba([1.0, 0.0]) == pytest.approx({0: 1.0, 1: 0.0})
        assert model.predict([0.0, 1.0]) == 1

    def test_zero_smoothing_rejects_impossible_query(self) -> None:
        """A query requiring features absent from every class has zero evidence and cannot normalize."""
        model = MultinomialNaiveBayes(alpha=0.0).fit([[2.0, 0.0], [0.0, 3.0]], [0, 1])
        with pytest.raises(ValueError, match="zero probability"):
            model.predict([1.0, 1.0])
        assert model.predict_log_proba([1.0, 1.0], normalization=False) == {0: -math.inf, 1: -math.inf}

    def test_rejects_overflowing_feature_counts(self) -> None:
        """Reject count sums that overflow the floating-point range."""
        with pytest.raises(ValueError, match="Feature counts exceed the floating-point range"):
            MultinomialNaiveBayes(alpha=1.0).fit([[1e308, 1e308], [1.0, 1.0]], [0, 1])


class TestCategoricalNaiveBayes:
    def test_matches_sklearn(self, sklearn_count_dataset: tuple[list[list[float]], list[int]]) -> None:
        """Matches scikit-learn CategoricalNB on predictions, log probabilities, and probabilities."""
        dataset, labels = sklearn_count_dataset
        sample = dataset[2]
        sklearn_clf = CategoricalNB(alpha=1.0).fit(dataset, labels)
        model = CategoricalNaiveBayes(alpha=1.0).fit(dataset, labels)

        assert model.predict(sample) == sklearn_clf.predict([sample])[0]
        assert [model.predict_log_proba(sample)[c] for c in range(1, 7)] == pytest.approx(
            sklearn_clf.predict_log_proba([sample])[0]
        )
        assert [model.predict_proba(sample)[c] for c in range(1, 7)] == pytest.approx(
            sklearn_clf.predict_proba([sample])[0]
        )

    def test_zero_smoothing_assigns_zero_probability_to_unseen_class_category(self) -> None:
        """With alpha=0, a category observed only in class 0 gives class 1 zero posterior."""
        model = CategoricalNaiveBayes(alpha=0.0).fit([[0.0], [1.0]], [0, 1])
        assert model.class_feature_log_prob_[0][0][1.0] == -math.inf
        assert model.predict([0.0]) == 0
        assert model.predict_proba([0.0]) == pytest.approx({0: 1.0, 1: 0.0})

    def test_unseen_category_outside_vocabulary_contributes_zero_log_likelihood(self) -> None:
        """An out-of-vocabulary category leaves normalized posteriors governed by the priors and known features."""
        model = CategoricalNaiveBayes(alpha=1.0).fit([[0.0], [0.0], [1.0]], [0, 0, 1])
        assert model.predict_proba([99.0]) == pytest.approx({0: 2 / 3, 1: 1 / 3})
        assert model.predict([99.0]) == 0

    def test_rejects_overflowing_smoothed_counts(self) -> None:
        """Reject smoothed category count totals that overflow the floating-point range."""
        with pytest.raises(ValueError, match="Feature counts exceed the floating-point range"):
            CategoricalNaiveBayes(alpha=1e308).fit([[0.0], [1.0]], [0, 1])

    @given(rows=st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=8))
    def test_categorical_counts_own_nested_dictionaries(self, rows: list[tuple[int, int]]) -> None:
        """Each class receives independent per-feature count dictionaries."""
        samples = [[float(x), float(y)] for x, y in rows]
        template = {dim: dict.fromkeys(map(float, range(4)), 1.0) for dim in range(2)}
        first = CategoricalNaiveBayes._dataset_feature_counts(samples, template)
        second = CategoricalNaiveBayes._dataset_feature_counts(samples, template)
        expected = {dim: counts.copy() for dim, counts in second.items()}
        first[0][0.0] = 999.0
        first[1].clear()
        assert second == expected
        assert all(count == 1.0 for counts in template.values() for count in counts.values())


class TestModelLifecycle:
    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    def test_constructor_excludes_training_state(self, model_type: type[BaseNaiveBayes]) -> None:
        """Fitted attributes cannot be supplied to the constructor."""
        model = model_type()
        assert all(not f.init for f in fields(model) if f.name.endswith("_") or f.name.startswith("_"))
        assert {"labels_", "class_count_", "class_prior_"}.isdisjoint(signature(model_type).parameters)

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    def test_unfitted_inference_fails(self, model_type: type[BaseNaiveBayes]) -> None:
        """All inference entry points reject an unfitted classifier."""
        model = model_type()
        with pytest.raises(ValueError, match="not fitted"):
            model.predict([0.0])
        with pytest.raises(ValueError, match="not fitted"):
            model.predict_proba([0.0])
        with pytest.raises(ValueError, match="not fitted"):
            model.predict_log_proba([0.0])

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    @PROPERTY
    @given(first=TRAINING_DATA, second=TRAINING_DATA)
    def test_refit_preserves_configuration_and_replaces_state(
        self, model_type: type[BaseNaiveBayes], first: list[list[float]], second: list[list[float]]
    ) -> None:
        """A successful refit keeps hyperparameters and replaces all prior learned parameters."""
        model = model_type()
        fresh = model_type()
        model.fit(first, [i % 2 for i in range(len(first))])
        model.fit(second, [i % 2 for i in range(len(second))])
        for field in fields(model):
            if field.init:
                assert getattr(model, field.name) == getattr(fresh, field.name)
        fresh.fit(second, [i % 2 for i in range(len(second))])
        assert asdict(model) == asdict(fresh)

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    def test_failed_refit_preserves_previous_result(self, model_type: type[BaseNaiveBayes]) -> None:
        """A failed refit leaves the previous fitted state and predictions intact."""
        model = model_type().fit([[0.0], [1.0], [10.0], [11.0]], [0, 0, 1, 1])
        previous = asdict(model)
        previous_proba = model.predict_proba([0.0])
        with pytest.raises(ValueError, match="numeric|sample"):
            model.fit([[math.nan], [0.0]], [0, 1])
        assert asdict(model) == previous
        assert model.predict_proba([0.0]) == previous_proba

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    @PROPERTY
    @given(data=TRAINING_DATA)
    def test_fit_owns_its_data(self, model_type: type[BaseNaiveBayes], data: list[list[float]]) -> None:
        """Training leaves caller inputs unchanged and later mutations do not alter fitted state."""
        original = [row.copy() for row in data]
        labels = [i % 2 for i in range(len(data))]
        model = model_type().fit(data, labels)
        assert data == original
        trained = asdict(model)
        data[0][0] += 100
        data.clear()
        labels.clear()
        assert asdict(model) == trained

    @pytest.mark.parametrize("model_type", NAIVE_BAYES_MODELS)
    @PROPERTY
    @given(data=TRAINING_DATA)
    def test_normalized_posteriors_sum_to_one_and_agree_with_predict(
        self, model_type: type[BaseNaiveBayes], data: list[list[float]]
    ) -> None:
        """Normalized posteriors form a valid probability distribution whose argmax matches predict."""
        labels = [i % 2 for i in range(len(data))]
        model = model_type().fit(data, labels)
        query = data[0]
        probas = model.predict_proba(query)
        log_probas = model.predict_log_proba(query)
        assert list(probas) == model.labels_
        assert math.fsum(probas.values()) == pytest.approx(1.0)
        assert all(0.0 <= p <= 1.0 for p in probas.values())
        assert all(log_p <= 1e-12 for log_p in log_probas.values())
        assert model.predict(query) == max(log_probas, key=log_probas.__getitem__)
