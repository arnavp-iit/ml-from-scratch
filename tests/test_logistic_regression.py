import numpy as np

from mlscratch.logistic_regression import LogisticRegression, sigmoid
from mlscratch.metrics import accuracy_score


def make_blobs(seed=0):
    rng = np.random.default_rng(seed)
    X0 = rng.normal(loc=[-2, -2], size=(100, 2))
    X1 = rng.normal(loc=[2, 2], size=(100, 2))
    return np.vstack([X0, X1]), np.array([0] * 100 + [1] * 100)


def test_sigmoid_values_and_stability():
    np.testing.assert_allclose(sigmoid(np.array([0.0])), [0.5])
    out = sigmoid(np.array([-1000.0, 1000.0]))
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [0.0, 1.0], atol=1e-12)


def test_separates_blobs():
    X, y = make_blobs()
    model = LogisticRegression(learning_rate=0.1, n_iters=1000).fit(X, y)
    assert accuracy_score(y, model.predict(X)) > 0.97


def test_predict_proba_range_and_shape():
    X, y = make_blobs()
    p = LogisticRegression(n_iters=200).fit(X, y).predict_proba(X)
    assert p.shape == (200,)
    assert np.all((p >= 0) & (p <= 1))


def test_loss_decreases():
    X, y = make_blobs()
    model = LogisticRegression(n_iters=300).fit(X, y)
    assert model.loss_history[-1] < model.loss_history[0]
