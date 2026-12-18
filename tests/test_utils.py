import numpy as np

from mlscratch.utils import StandardScaler, one_hot, polynomial_features, train_test_split


def test_train_test_split_shapes_and_no_overlap():
    X = np.arange(100).reshape(50, 2)
    y = np.arange(50)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)
    assert X_tr.shape == (40, 2) and X_te.shape == (10, 2)
    assert len(y_tr) == 40 and len(y_te) == 10
    assert set(y_tr).isdisjoint(set(y_te))
    np.testing.assert_array_equal(X_te[:, 0], y_te * 2)  # rows stay paired with labels


def test_train_test_split_reproducible():
    X, y = np.arange(20).reshape(10, 2), np.arange(10)
    a = train_test_split(X, y, random_state=42)
    b = train_test_split(X, y, random_state=42)
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)


def test_standard_scaler():
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(sc.inverse_transform(Z), X)


def test_standard_scaler_constant_column():
    X = np.array([[1.0, 5.0], [2.0, 5.0]])
    Z = StandardScaler().fit_transform(X)
    assert np.all(np.isfinite(Z))


def test_polynomial_features():
    X = np.array([[2.0, 3.0]])
    np.testing.assert_array_equal(polynomial_features(X, 3), [[2, 3, 4, 9, 8, 27]])


def test_one_hot():
    np.testing.assert_array_equal(one_hot(np.array([0, 2, 1])), [[1, 0, 0], [0, 0, 1], [0, 1, 0]])
