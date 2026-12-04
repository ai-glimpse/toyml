"""Shared finite-input validation contracts for ToyML estimators."""

import math

import pytest

from toyml._validation import check_finite_matrix, check_finite_vector, is_finite


class TestIsFinite:
    @pytest.mark.parametrize("value", [0, 0.0, -3.5, 1e308, -(10**308)])
    def test_accepts_finite_numeric_values(self, value: float) -> None:
        """Accept ints and floats representable as finite IEEE 754 floats."""
        assert is_finite(value) is True

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10**400, "bad", None])
    def test_rejects_nonfinite_or_non_numeric_values(self, value: object) -> None:
        """Reject NaN, infinities, unrepresentable integers, and non-numeric objects."""
        assert is_finite(value) is False  # ty: ignore[invalid-argument-type]


class TestCheckFiniteVector:
    def test_accepts_matching_finite_vector(self) -> None:
        """Accept a finite vector matching the expected feature width."""
        check_finite_vector([0.0, -1.5, 2], 3)

    @pytest.mark.parametrize("vector", [[], [1.0], [1.0, 2.0, 3.0]])
    def test_rejects_mismatched_width(self, vector: list[float]) -> None:
        """Reject feature vectors whose length differs from the expected dimension."""
        with pytest.raises(ValueError, match="Expected 2 features"):
            check_finite_vector(vector, 2)

    @pytest.mark.parametrize("vector", [[math.nan], [math.inf], [-math.inf], [10**400], ["bad"]])
    def test_rejects_nonfinite_values(self, vector: list[float]) -> None:
        """Reject any feature value that is not a finite number."""
        with pytest.raises(ValueError, match="finite numeric"):
            check_finite_vector(vector, 1)


class TestCheckFiniteMatrix:
    def test_accepts_rectangular_finite_matrix(self) -> None:
        """Accept a non-empty rectangular matrix of finite values."""
        check_finite_matrix([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    @pytest.mark.parametrize(
        ("matrix", "pattern"),
        [
            ([], "at least one sample"),
            ([[]], "at least one sample"),
            ([[0.0], [1.0, 2.0]], "Expected 1 features"),
            ([[math.nan]], "finite numeric"),
            ([[math.inf]], "finite numeric"),
            ([[10**400]], "finite numeric"),
        ],
    )
    def test_rejects_empty_ragged_or_nonfinite_matrices(self, matrix: list[list[float]], pattern: str) -> None:
        """Reject empty, zero-width, ragged, and nonfinite datasets."""
        with pytest.raises(ValueError, match=pattern):
            check_finite_matrix(matrix)

    def test_enforces_min_samples(self) -> None:
        """Reject matrices with fewer rows than `min_samples`."""
        with pytest.raises(ValueError, match="at least 2 samples"):
            check_finite_matrix([[0.0]], min_samples=2)
        check_finite_matrix([[0.0], [1.0]], min_samples=2)

    def test_enforces_expected_feature_width(self) -> None:
        """Reject matrices whose column count does not match `n_features`."""
        with pytest.raises(ValueError, match="Expected 2 features"):
            check_finite_matrix([[0.0]], n_features=2)
        check_finite_matrix([[0.0, 1.0]], n_features=2)
