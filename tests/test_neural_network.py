import numpy as np
import pytest

from mlscratch.metrics import accuracy_score, r2_score
from mlscratch.neural_network import NeuralNetwork


def test_dynamic_architecture_shapes():
    net = NeuralNetwork([5, 16, 8, 4, 3], task="multiclass", epochs=1, random_state=0)
    X = np.random.default_rng(0).normal(size=(10, 5))
    net.fit(X, np.arange(10) % 3)
    assert [w.shape for w in net.W] == [(5, 16), (16, 8), (8, 4), (4, 3)]
    assert [b.shape for b in net.b] == [(1, 16), (1, 8), (1, 4), (1, 3)]


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_learns_xor(activation):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    net = NeuralNetwork([2, 8, 1], activation=activation, task="binary", learning_rate=0.1,
                        epochs=3000, batch_size=None, optimizer="adam", random_state=0)
    net.fit(X, y)
    np.testing.assert_array_equal(net.predict(X), y)
    assert net.loss_history[-1] < net.loss_history[0]


def test_multiclass_spiral_like():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 3], [3, 0], [-3, -3]])
    X = np.vstack([c + rng.normal(size=(60, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 60)
    net = NeuralNetwork([2, 32, 3], task="multiclass", learning_rate=0.01, epochs=200,
                        optimizer="adam", random_state=0).fit(X, y)
    proba = net.predict_proba(X)
    assert proba.shape == (180, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert accuracy_score(y, net.predict(X)) > 0.9


def test_regression():
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, size=(300, 1))
    y = np.sin(X[:, 0])
    net = NeuralNetwork([1, 32, 32, 1], activation="tanh", task="regression", learning_rate=0.01,
                        epochs=500, optimizer="adam", random_state=0).fit(X, y)
    pred = net.predict(X)
    assert pred.shape == (300,)
    assert r2_score(y, pred) > 0.95
