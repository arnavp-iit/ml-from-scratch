import numpy as np

from mlscratch.knn import KNNClassifier, KNNRegressor, pairwise_distances


def test_pairwise_distances():
    A = np.array([[0.0, 0.0], [1.0, 1.0]])
    B = np.array([[3.0, 4.0]])
    np.testing.assert_allclose(pairwise_distances(A, B), [[5.0], [np.sqrt(13)]])
    np.testing.assert_allclose(pairwise_distances(A, B, metric="manhattan"), [[7.0], [5.0]])


def test_classifier_simple():
    X = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1])
    model = KNNClassifier(k=3).fit(X, y)
    np.testing.assert_array_equal(model.predict(np.array([[0.5, 0.5], [10.5, 10.5]])), [0, 1])


def test_k1_memorises_training_data():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(50, 4)), rng.integers(0, 3, size=50)
    np.testing.assert_array_equal(KNNClassifier(k=1).fit(X, y).predict(X), y)


def test_regressor_mean_of_neighbours():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    y = np.array([1.0, 2.0, 3.0, 100.0])
    np.testing.assert_allclose(KNNRegressor(k=3).fit(X, y).predict(np.array([[1.0]])), [2.0])
