import numpy as np
import pytest
from research.coarsened_likelihood_reference_v1.observer import Observer as Original
from research.coarsened_likelihood_reference_v1.qualified_observer import Observer


def test_stopped_rows_cannot_reactivate():
    observer = Observer(1)
    force = np.zeros((1, 5, 2))
    observer.observe(0, force, force, np.zeros((1, 1, 5, 2)), np.zeros(1, bool))
    with pytest.raises(ValueError, match='reactivate'):
        observer.observe(1, force, force, np.zeros((2, 1, 5, 2)), np.ones(1, bool))


def test_qualified_wrapper_changes_no_active_prefix_outputs():
    a, b = Original(2), Observer(2)
    force = np.zeros((2, 5, 2))
    for t in range(7):
        eligible = np.array([True, t < 3])
        args = t, force, force, np.zeros((t+1, 2, 5, 2)), eligible
        left, right = a.observe(*args), b.observe(*args)
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
