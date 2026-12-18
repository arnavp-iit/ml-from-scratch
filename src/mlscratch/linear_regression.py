"""Linear and polynomial regression.

Theory, proofs and pictures: docs/algorithms/01-linear-regression.md
"""
import numpy as np

from .utils import polynomial_features


class LinearRegression:
    """Ordinary least squares: ŷ = X·w + b

    Parameters
    ----------
    learning_rate : step size α for gradient descent
    n_iters       : number of gradient descent steps
    method        : "gd" (gradient descent) or "normal" (closed-form normal equation)
    l2            : ridge regularisation strength λ (0 = none). Penalty: λ·||w||²  (don't penalise b)

    After fit():  self.weights  (n_features,)
                  self.bias     float
                  self.loss_history  list of MSE, one per iteration
    """

    def __init__(self, learning_rate=0.01, n_iters=1000, method="gd", l2=0.0):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.method = method
        self.l2 = l2
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if self.method == "normal":
            self._fit_normal_equation(X, y)
        elif self.method == "gd":
            self._fit_gradient_descent(X, y)
        else:
            raise ValueError(f"unknown method {self.method!r}")
        return self

    def _fit_gradient_descent(self, X, y):
        """
        Steps:
          1. initialise weights to zeros (n_features,) and bias to 0
          2. repeat n_iters times:
               y_pred = X @ w + b
               error  = y_pred - y
               dw = (2/n) · Xᵀ · error  + 2·λ·w
               db = (2/n) · Σ error
               w -= α·dw ;  b -= α·db
               append the MSE to self.loss_history
        Derive dw and db yourself on paper! You WILL be asked in the code review.
        """
        # TODO
        raise NotImplementedError

    def _fit_normal_equation(self, X, y):
        """
        Add a column of ones to X (for the bias), then solve
            θ = (XᵀX + λI')⁻¹ Xᵀ y       (I' = identity but with 0 for the bias entry)
        Use np.linalg.solve (more stable than np.linalg.inv) or np.linalg.pinv.
        Split θ into bias and weights.
        """
        # TODO
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError


class PolynomialRegression(LinearRegression):
    """Linear regression on polynomial features.

    Reuse everything from LinearRegression; only transform X first.
    TIP: scale X before using high degrees, or gradient descent will blow up (x¹⁰ is huge).
    """

    def __init__(self, degree=2, **kwargs):
        super().__init__(**kwargs)
        self.degree = degree

    def fit(self, X, y):
        # TODO: expand X with polynomial_features, then call super().fit
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError
