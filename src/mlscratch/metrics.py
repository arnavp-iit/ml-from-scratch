"""Evaluation metrics.

All functions take 1-D NumPy arrays `y_true` and `y_pred` of the same length.
Use vectorised NumPy operations, no Python `for` loops over samples.

Theory, proofs and pictures: docs/algorithms/00-metrics.md
"""
import numpy as np

# ---------------------------------------------------------------- regression

def mean_absolute_error(y_true, y_pred):
    """MAE = mean(|y - ŷ|).

    WORKED EXAMPLE: this one is done for you, to show the expected style.
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return np.mean(np.abs(y_true - y_pred))


def mean_squared_error(y_true, y_pred):
    """MSE = mean((y - ŷ)²)."""
    # TODO: follow the pattern of mean_absolute_error
    raise NotImplementedError


def r2_score(y_true, y_pred):
    """R² = 1 - SS_res / SS_tot

    SS_res = Σ (y - ŷ)²        (error of your model)
    SS_tot = Σ (y - mean(y))²  (error of always predicting the mean)

    R² = 1 means perfect; 0 means no better than predicting the mean; it can be negative.
    """
    # TODO
    raise NotImplementedError


# ------------------------------------------------------------ classification

def accuracy_score(y_true, y_pred):
    """Fraction of predictions that are exactly right."""
    # TODO
    raise NotImplementedError


def confusion_matrix(y_true, y_pred):
    """Return (matrix, labels).

    labels = sorted unique values appearing in y_true or y_pred.
    matrix[i, j] = number of samples whose TRUE label is labels[i] and PREDICTED label is labels[j].
    """
    # TODO: hint: np.unique(np.concatenate([y_true, y_pred]))
    raise NotImplementedError


def balanced_accuracy_score(y_true, y_pred):
    """Average of per-class recall.

    recall for class c = (correctly predicted c) / (actually c)
    Useful when classes are imbalanced: predicting "always the majority class"
    gets high accuracy but only 1/n_classes balanced accuracy.
    Hint: use confusion_matrix. Diagonal / row sums.
    """
    # TODO
    raise NotImplementedError


def f1_score(y_true, y_pred, average="binary", pos_label=1):
    """F1 = 2 · precision · recall / (precision + recall)

    precision = TP / (TP + FP)    recall = TP / (TP + FN)

    average="binary": F1 for the class `pos_label` only.
    average="macro" : compute F1 for each class (treating it as positive), then take the plain mean.
    If precision + recall == 0, define F1 = 0 for that class (avoid division by zero).
    """
    # TODO
    raise NotImplementedError
