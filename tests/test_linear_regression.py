import numpy as np
import pytest

from mlscratch.linear_regression import LinearRegression, PolynomialRegression
from mlscratch.metrics import r2_score


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    true_w = np.array([2.0, -3.0, 0.5])
    y = X @ true_w + 4.0 + rng.normal(scale=0.1, size=200)
    return X, y, true_w


@pytest.mark.parametrize("method", ["gd", "normal"])
def test_recovers_true_weights(linear_data, method):
    X, y, true_w = linear_data
    model = LinearRegression(learning_rate=0.05, n_iters=2000, method=method).fit(X, y)
    np.testing.assert_allclose(model.weights, true_w, atol=0.05)
    assert model.bias == pytest.approx(4.0, abs=0.05)
    assert r2_score(y, model.predict(X)) > 0.99


def test_loss_decreases(linear_data):
    X, y, _ = linear_data
    model = LinearRegression(learning_rate=0.05, n_iters=200).fit(X, y)
    assert len(model.loss_history) == 200
    assert model.loss_history[-1] < model.loss_history[0]


def test_ridge_shrinks_weights(linear_data):
    X, y, _ = linear_data
    plain = LinearRegression(method="normal").fit(X, y)
    ridge = LinearRegression(method="normal", l2=10.0).fit(X, y)
    assert np.linalg.norm(ridge.weights) < np.linalg.norm(plain.weights)


def test_polynomial_regression_fits_quadratic():
    x = np.linspace(-2, 2, 100).reshape(-1, 1)
    y = 1.5 * x[:, 0] ** 2 - x[:, 0] + 0.5
    model = PolynomialRegression(degree=2, method="normal").fit(x, y)
    assert r2_score(y, model.predict(x)) > 0.999
    assert LinearRegression(method="normal").fit(x, y).predict(x).shape == (100,)
