import numpy as np
import pytest

from mlscratch import metrics as m

Y_TRUE_REG = np.array([3.0, -0.5, 2.0, 7.0])
Y_PRED_REG = np.array([2.5, 0.0, 2.0, 8.0])


def test_mae():
    assert m.mean_absolute_error(Y_TRUE_REG, Y_PRED_REG) == pytest.approx(0.5)


def test_mse():
    assert m.mean_squared_error(Y_TRUE_REG, Y_PRED_REG) == pytest.approx(0.375)


def test_r2():
    assert m.r2_score(Y_TRUE_REG, Y_PRED_REG) == pytest.approx(0.948608, abs=1e-5)


def test_r2_perfect_and_mean():
    y = np.array([1.0, 2.0, 3.0])
    assert m.r2_score(y, y) == pytest.approx(1.0)
    assert m.r2_score(y, np.full(3, y.mean())) == pytest.approx(0.0)


Y_TRUE_CLF = np.array([0, 1, 1, 0, 1, 1, 0, 0, 0, 0])
Y_PRED_CLF = np.array([0, 1, 0, 0, 1, 1, 1, 0, 0, 0])
# TP=3, FN=1, FP=1, TN=5


def test_accuracy():
    assert m.accuracy_score(Y_TRUE_CLF, Y_PRED_CLF) == pytest.approx(0.8)


def test_confusion_matrix():
    cm, labels = m.confusion_matrix(Y_TRUE_CLF, Y_PRED_CLF)
    assert list(labels) == [0, 1]
    np.testing.assert_array_equal(cm, [[5, 1], [1, 3]])


def test_balanced_accuracy():
    # recall(0) = 5/6, recall(1) = 3/4
    assert m.balanced_accuracy_score(Y_TRUE_CLF, Y_PRED_CLF) == pytest.approx((5 / 6 + 3 / 4) / 2)


def test_f1_binary():
    # precision = 3/4, recall = 3/4
    assert m.f1_score(Y_TRUE_CLF, Y_PRED_CLF) == pytest.approx(0.75)


def test_f1_macro_multiclass():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 2, 1, 0, 0, 1])
    # class0: P=2/3 R=1 F1=0.8 ; class1: P=0 R=0 F1=0 ; class2: P=0 R=0 F1=0
    assert m.f1_score(y_true, y_pred, average="macro") == pytest.approx(0.8 / 3)


def test_imbalanced_shows_why_balanced_accuracy_matters():
    y_true = np.array([0] * 95 + [1] * 5)
    y_pred = np.zeros(100, dtype=int)
    assert m.accuracy_score(y_true, y_pred) == pytest.approx(0.95)
    assert m.balanced_accuracy_score(y_true, y_pred) == pytest.approx(0.5)
