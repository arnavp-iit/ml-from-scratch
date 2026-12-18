import numpy as np
import pytest

from mlscratch.decision_tree import DecisionTreeClassifier, entropy, gini
from mlscratch.metrics import accuracy_score


def test_impurities():
    assert gini(np.array([1, 1, 1])) == pytest.approx(0.0)
    assert gini(np.array([0, 1])) == pytest.approx(0.5)
    assert entropy(np.array([0, 1])) == pytest.approx(1.0)
    assert entropy(np.array([2, 2])) == pytest.approx(0.0)


def xor_data():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    return X, y


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_learns_xor(criterion):
    # XOR is impossible for a linear model; a tree handles it easily
    X, y = xor_data()
    tree = DecisionTreeClassifier(max_depth=6, criterion=criterion).fit(X, y)
    assert accuracy_score(y, tree.predict(X)) > 0.97


def test_max_depth_respected():
    X, y = xor_data()
    assert DecisionTreeClassifier(max_depth=1).fit(X, y).depth() <= 1
    assert DecisionTreeClassifier(max_depth=3).fit(X, y).depth() <= 3


def test_pure_data_gives_single_leaf():
    X = np.random.default_rng(0).normal(size=(20, 3))
    tree = DecisionTreeClassifier().fit(X, np.ones(20, dtype=int))
    assert tree.depth() == 0
    assert np.all(tree.predict(X) == 1)
