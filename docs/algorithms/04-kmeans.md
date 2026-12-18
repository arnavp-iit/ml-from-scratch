# 🎯 K-Means Clustering

> **TL;DR:** Unsupervised: no labels. Place $k$ centres, assign every point to its nearest centre,
> move each centre to the middle of its points, and repeat until nothing changes.
> **Module:** `src/mlscratch/kmeans.py` · **Tests:** `tests/test_kmeans.py`

## 🎯 Analogy: opening pizza shops

You're opening $k = 3$ pizza shops in a city and want customers to travel as little as possible.

1. Drop 3 shops anywhere.
2. Every household orders from its **nearest** shop.
3. Each shop **relocates to the centre** of its customers.
4. Customers re-pick their nearest shop… repeat until no shop moves.

![k-means iterations](../assets/figures/kmeans-iterations.png)

---

## 1. The objective

Find centroids $\mu_1, \dots, \mu_k$ and an assignment $c(i)$ of each point to minimise the **inertia**:

```math
J = \sum_{i=1}^n \lVert x_i - \mu_{c(i)}\rVert^2
```

(total squared distance from each point to its own centre).

## 2. The algorithm (Lloyd's algorithm)

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    I["Initialise k centroids<br/>(random points or k-means++)"] --> A["ASSIGN<br/>each point → nearest centroid"]
    A --> U["UPDATE<br/>each centroid → mean of its points<br/><i>empty cluster? re-seed it</i>"]
    U --> C{"centroids moved<br/>less than tol?"}
    C -- no --> A
    C -- yes --> D["done: labels_, centroids, inertia_"]
```

## 3. Proofs

### Proof 1: the mean is the best centre

For a fixed cluster $S$, which point $\mu$ minimises $f(\mu) = \sum_{x\in S}\lVert x - \mu\rVert^2$?

```math
\nabla_\mu f = -2\sum_{x\in S}(x - \mu) = 0 \;\Longrightarrow\; \mu = \frac{1}{|S|}\sum_{x\in S} x
```

It's the **mean**. (That's why the algorithm is called K-*Means*.) ∎

### Proof 2: K-Means always converges

- **Assign step:** each point switches to a centre that is *at least as close*, so $J$ can't increase.
- **Update step:** by Proof 1, the mean minimises each cluster's term, so $J$ can't increase.

$J$ never increases and is bounded below by 0. There are finitely many ways ($\le k^n$) to partition
$n$ points, and no partition can repeat once $J$ strictly drops. So the algorithm **must stop**. ∎

⚠️ It converges to a **local** minimum, not necessarily the best one. Finding the global optimum is NP-hard.

## 4. Initialisation matters: k-means++

With random initialisation, two centres can land in the same blob. One true cluster then gets split
and two others get merged, forever. (On the 3-blob test data, random init picks one point per blob only ~23% of the time!)

**k-means++** spreads the starting centres out:

1. Pick the first centre uniformly at random from the data.
2. For each point, let $D(x)$ = distance to the nearest centre chosen so far.
3. Pick the next centre with probability $\propto D(x)^2$. Far-away points are much more likely.
4. Repeat until you have $k$ centres.

Analogy: the first pizza shop goes anywhere; the next shop is most likely placed in the
neighbourhood that is currently *worst served*.

## 5. Choosing k: the elbow method

Inertia always drops as $k$ grows (with $k = n$ it's 0). Look for the **elbow** where the improvement slows:

![elbow plot](../assets/figures/kmeans-elbow.png)

Also worth knowing: the **silhouette score** (how much closer each point is to its own cluster than to the next nearest).

## 6. Limitations

| Assumption | Fails on | Alternative |
|---|---|---|
| clusters are round blobs of similar size | moons, rings, long thin clusters | DBSCAN, spectral clustering |
| you know $k$ | exploratory data | elbow / silhouette, hierarchical clustering |
| features on the same scale | raw income vs age | standardise first |
| no extreme outliers | an outlier drags a centroid | K-Medians, remove outliers |

## 7. Complexity

$O(n \cdot k \cdot d)$ per iteration. Usually a few dozen iterations, so it's fast even on large data.

---

## 🗺️ Implementation map

| Method | What to do | Pitfall |
|---|---|---|
| `_init_centroids` | random: `rng.choice(n, k, replace=False)`; ++: loop with `p = D²/ΣD²` | choosing the same point twice |
| `fit` | loop: `predict` → recompute means → check shift | empty clusters → mean of nothing = `nan` |
| `predict` | reuse `knn.pairwise_distances(X, centroids).argmin(axis=1)` | — |
| `inertia_` | sum of squared distances to the assigned centroid | — |

## 📊 Experiments

1. Plot the iterations on 2-D blobs (like the figure above).
2. Run random init 100 times with different seeds: how often is the result bad? Then k-means++.
3. Elbow plot on a real dataset (e.g. Mall Customers).
4. Show K-Means failing on the "two moons" shape, and explain why.

## ✅ Self-check

<details><summary>1. Is K-Means supervised or unsupervised? What's the difference from KNN?</summary>
Unsupervised: no labels. KNN is supervised classification and uses labels; K-Means discovers groups. The shared letter K means different things (neighbours vs clusters).
</details>

<details><summary>2. Why does inertia always decrease as k increases (with good optimisation)?</summary>
Adding a centre can only keep or reduce each point's distance to its nearest centre.
</details>

<details><summary>3. Two runs give different clusters. Is that a bug?</summary>
Not necessarily: different initialisations lead to different local minima. Run several times and keep the lowest inertia (that's what <code>n_init</code> does in real libraries).
</details>
