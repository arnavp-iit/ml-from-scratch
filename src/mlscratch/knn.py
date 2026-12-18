"""K-Nearest Neighbours.

Theory, proofs and pictures: docs/algorithms/03-knn.md
"""
import numpy as np


def pairwise_distances(A, B, metric="euclidean"):
    """Return matrix D of shape (len(A), len(B)) where D[i, j] = distance(A[i], B[j]).

    Vectorise it, with NO Python loops. Two approaches:
      - broadcasting: A[:, None, :] - B[None, :, :]   (simple, but uses lots of memory)
      - euclidean trick: ||a-b||² = ||a||² + ||b||² - 2·a·b   (fast; clip tiny negatives to 0 before sqrt)
    metric: "euclidean" or "manhattan"
    """
    # TODO
    raise NotImplementedError


class KNNClassifier:
    """Predict the majority label among the k closest training points.

    "Training" = just store X and y.
    Ties: pick the smallest label (np.bincount(...).argmax() does this automatically for int labels).
    Remember: KNN needs scaled features, or one large-valued feature dominates the distance.
    """

    def __init__(self, k=5, metric="euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        # TODO: distances -> np.argsort along axis=1 -> take first k -> majority vote
        raise NotImplementedError


class KNNRegressor(KNNClassifier):
    """Same as the classifier, but predict the MEAN of the k neighbours' targets."""

    def predict(self, X):
        # TODO
        raise NotImplementedError
