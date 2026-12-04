import math
from collections.abc import Sequence


def is_finite(value: float) -> bool:
    """Return whether `value` is a finite numeric value within floating-point range."""
    try:
        return math.isfinite(value)
    except TypeError, OverflowError:  # Non-numeric or an integer too large for a float.
        return False


def check_finite_vector(vector: Sequence[float], n_features: int) -> None:
    """Check one feature vector has the expected width and finite numeric values."""
    if len(vector) != n_features:
        msg = f"Expected {n_features} features per sample, got {len(vector)}"
        raise ValueError(msg)
    if not all(is_finite(value) for value in vector):
        msg = "Features must be finite numeric values"
        raise ValueError(msg)


def check_finite_matrix(
    matrix: Sequence[Sequence[float]],
    *,
    min_samples: int = 1,
    n_features: int | None = None,
) -> None:
    """Check a matrix is rectangular with finite numeric values and at least `min_samples` rows."""
    if len(matrix) < min_samples:
        msg = (
            "The dataset must contain at least one sample and one feature"
            if min_samples == 1
            else f"The dataset must contain at least {min_samples} samples"
        )
        raise ValueError(msg)
    width = len(matrix[0])
    if width == 0:
        msg = "The dataset must contain at least one sample and one feature"
        raise ValueError(msg)
    if n_features is not None and width != n_features:
        msg = f"Expected {n_features} features per sample, got {width}"
        raise ValueError(msg)
    for row in matrix:
        check_finite_vector(row, width)
