"""Binary logistic regression.

Theory, proofs and pictures: docs/algorithms/02-logistic-regression.md
"""
import numpy as np


def sigmoid(z):
    """σ(z) = 1 / (1 + e^(−z)).

    Numerical-stability tip: np.exp(-z) overflows for very negative z.
    Clip z (e.g. to [-500, 500]) or use a piecewise formula.
    """
    # TODO
    raise NotImplementedError


class LogisticRegression:
    """P(y=1 | x) = σ(x·w + b)

    Loss: binary cross-entropy
        L = −mean( y·log(p) + (1−y)·log(1−p) )
    Gradients (derive them! it's a classic exam/viva question):
        dw = (1/n) · Xᵀ (p − y)  + 2·λ·w
        db = (1/n) · Σ (p − y)
    When computing the loss, clip p to [1e-15, 1-1e-15] to avoid log(0).

    After fit(): self.weights, self.bias, self.loss_history
    """

    def __init__(self, learning_rate=0.1, n_iters=1000, threshold=0.5, l2=0.0):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.threshold = threshold
        self.l2 = l2
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        # TODO: gradient descent, very similar to LinearRegression
        raise NotImplementedError

    def predict_proba(self, X):
        """Return P(y=1) for each row, shape (n_samples,)."""
        # TODO
        raise NotImplementedError

    def predict(self, X):
        """Return 0/1 labels using self.threshold."""
        # TODO
        raise NotImplementedError

    # Extension idea for the report: multi-class via one-vs-rest
    # (train one binary model per class, predict the class with the highest probability).
