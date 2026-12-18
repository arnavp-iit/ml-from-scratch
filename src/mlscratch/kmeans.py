"""K-Means clustering.

Theory, proofs and pictures: docs/algorithms/04-kmeans.md
"""
import numpy as np


class KMeans:
    """
    Algorithm:
      1. choose k initial centroids ("random" = k random data points, or "kmeans++")
      2. repeat up to max_iter times:
           a. assign each point to its nearest centroid
           b. move each centroid to the mean of its assigned points
              (if a cluster becomes empty, re-seed it with a random point)
           c. stop early if centroids moved less than `tol`
    After fit(): self.centroids (k, n_features), self.labels_ (n_samples,), self.inertia_, self.n_iter_

    inertia = Σ squared distance from each point to its assigned centroid.
    Use it for the elbow-method plot in your notebook.

    k-means++ init (better than random; explain why in your report):
      pick the first centroid uniformly at random; then pick each next centroid with
      probability proportional to D(x)², where D(x) = distance to the nearest chosen centroid.
    """

    def __init__(self, k=3, max_iter=300, tol=1e-4, init="kmeans++", random_state=None):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state

    def _init_centroids(self, X, rng):
        # TODO
        raise NotImplementedError

    def fit(self, X):
        # TODO (use rng = np.random.default_rng(self.random_state))
        raise NotImplementedError

    def predict(self, X):
        """Index of the nearest centroid for each row."""
        # TODO (you can reuse knn.pairwise_distances)
        raise NotImplementedError

    def fit_predict(self, X):
        return self.fit(X).labels_
