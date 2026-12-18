"""Data helpers: splitting, scaling, feature engineering.

Why scaling and train/test splits matter: docs/foundations/math-for-ml.md
"""
import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=None):
    """Shuffle, then split into X_train, X_test, y_train, y_test.

    n_test = int(round(len(X) * test_size)).
    Hint: rng = np.random.default_rng(random_state); idx = rng.permutation(len(X))
    """
    # TODO
    raise NotImplementedError


class StandardScaler:
    """Rescale each feature (column) to mean 0, standard deviation 1.

    IMPORTANT: compute mean/std on TRAINING data only (fit), then apply the same
    numbers to test data (transform). Fitting on test data is "data leakage".
    Guard against std == 0 (constant column): replace those std values with 1.
    """

    def fit(self, X):
        # TODO: store self.mean_ and self.std_ (one value per column, axis=0)
        raise NotImplementedError

    def transform(self, X):
        # TODO
        raise NotImplementedError

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        # TODO: undo transform
        raise NotImplementedError


def polynomial_features(X, degree):
    """Expand features with powers up to `degree` (no cross terms, no bias column).

    For X with columns [a, b] and degree 3, return columns:
        [a, b, a², b², a³, b³]
    Output shape: (n_samples, n_features * degree).
    Hint: np.hstack([X ** d for d in range(1, degree + 1)])

    (Optional extension: include cross terms like a·b and explain the trade-off in your report.)
    """
    # TODO
    raise NotImplementedError


def one_hot(y, n_classes=None):
    """Integer labels -> one-hot matrix. [0, 2, 1] -> [[1,0,0],[0,0,1],[0,1,0]]"""
    # TODO
    raise NotImplementedError
