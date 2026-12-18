import numpy as np

from mlscratch.kmeans import KMeans

CENTERS = np.array([[0.0, 0.0], [10.0, 10.0], [-10.0, 10.0]])


def three_blobs():
    rng = np.random.default_rng(0)
    X = np.vstack([c + rng.normal(scale=0.5, size=(50, 2)) for c in CENTERS])
    return X, np.repeat([0, 1, 2], 50)


def test_random_init_runs():
    # Random init can legitimately get stuck in a bad local minimum, so only check it runs.
    # (Good report material: show how often random init fails vs k-means++.)
    X, _ = three_blobs()
    km = KMeans(k=3, init="random", random_state=0).fit(X)
    assert km.centroids.shape == (3, 2)
    assert set(np.unique(km.labels_)) <= {0, 1, 2}
    assert np.isfinite(km.inertia_)


def test_finds_three_clusters_kmeanspp():
    X, truth = three_blobs()
    km = KMeans(k=3, init="kmeans++", random_state=0).fit(X)
    # every true blob ends up entirely in one cluster, and the clusters are distinct
    mapped = [set(km.labels_[truth == t]) for t in range(3)]
    assert all(len(s) == 1 for s in mapped)
    assert len(set.union(*mapped)) == 3
    assert km.centroids.shape == (3, 2)


def test_inertia_decreases_with_more_clusters():
    X, _ = three_blobs()
    inertias = [KMeans(k=k, random_state=0).fit(X).inertia_ for k in (1, 2, 3)]
    assert inertias[0] > inertias[1] > inertias[2]


def test_predict_matches_labels():
    X, _ = three_blobs()
    km = KMeans(k=3, random_state=0).fit(X)
    np.testing.assert_array_equal(km.predict(X), km.labels_)
