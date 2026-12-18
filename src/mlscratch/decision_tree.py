"""Decision tree classifier (CART-style, binary splits on numeric features).

Theory, proofs and pictures: docs/algorithms/05-decision-tree.md
"""
import numpy as np


def gini(y):
    """Gini impurity = 1 − Σ p_c²   (p_c = fraction of samples in class c). 0 = pure."""
    # TODO
    raise NotImplementedError


def entropy(y):
    """Entropy = −Σ p_c · log2(p_c)   (skip classes with p_c = 0). 0 = pure."""
    # TODO
    raise NotImplementedError


class Node:
    """A tree node. Leaf nodes have `value` set; internal nodes have feature/threshold/left/right."""

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left      # samples with X[:, feature] <= threshold
        self.right = right    # samples with X[:, feature] >  threshold
        self.value = value    # predicted class (leaves only)

    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier:
    """
    Build recursively (_grow):
      - STOP and make a leaf (majority class) if: depth == max_depth, or
        n_samples < min_samples_split, or all labels are identical, or no split improves impurity.
      - Otherwise find the best (feature, threshold) and recurse into left/right.

    Best split (_best_split):
      for each feature, for each candidate threshold (e.g. midpoints between sorted unique values):
          gain = impurity(parent) − [ (n_left/n)·impurity(left) + (n_right/n)·impurity(right) ]
      keep the split with the highest gain.

    Extension ideas for the report: max_features (random subset → random forest),
    regression trees (impurity = variance, leaf = mean), feature importances.
    """

    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion
        self.root = None

    def _impurity(self, y):
        return gini(y) if self.criterion == "gini" else entropy(y)

    def fit(self, X, y):
        # TODO: self.root = self._grow(X, y, depth=0)
        raise NotImplementedError

    def _best_split(self, X, y):
        # TODO: return (best_feature, best_threshold, best_gain)
        raise NotImplementedError

    def _grow(self, X, y, depth):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        # TODO: walk the tree for every row
        raise NotImplementedError

    def depth(self):
        """Actual depth of the fitted tree (a single leaf = depth 0)."""
        # TODO
        raise NotImplementedError
