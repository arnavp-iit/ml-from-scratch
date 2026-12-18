"""Each optimizer should minimise f(w) = ||w - target||² (gradient = 2(w - target))."""
import numpy as np
import pytest

from mlscratch.optimizers import get_optimizer

TARGET = np.array([3.0, -2.0])


@pytest.mark.parametrize("name,lr", [("sgd", 0.1), ("momentum", 0.05), ("rmsprop", 0.05), ("adam", 0.1)])
def test_converges_on_quadratic(name, lr):
    w = np.zeros(2)
    b = np.zeros(1)  # second parameter checks that lists of params are handled
    opt = get_optimizer(name, lr=lr)
    for _ in range(1000):
        opt.step([w, b], [2 * (w - TARGET), 2 * (b - 1.0)])
    np.testing.assert_allclose(w, TARGET, atol=0.05)
    np.testing.assert_allclose(b, [1.0], atol=0.05)


def test_updates_in_place():
    w = np.ones(3)
    original_id = id(w)
    get_optimizer("adam", lr=0.1).step([w], [np.ones(3)])
    assert id(w) == original_id and not np.allclose(w, 1.0)
