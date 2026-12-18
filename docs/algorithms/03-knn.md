# 👥 K-Nearest Neighbours (KNN)

> **TL;DR:** To label a new point, find the $k$ most similar training points and let them vote
> (classification) or average (regression). There is **no training**: the data *is* the model.
> **Module:** `src/mlscratch/knn.py` · **Tests:** `tests/test_knn.py`

## 🎯 Analogy: asking the people sitting near you

You join a new college and don't know whether the canteen's paneer roll is good.
You ask the **5 people sitting closest** to you. 4 say yes, so you predict "yes".

- Ask **1** person, and you're at the mercy of one weird opinion (**overfitting**).
- Ask **the whole college**, and you get the college average, ignoring that your friends share your taste (**underfitting**).

---

## 1. The algorithm

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    subgraph fit["fit(X, y): instant"]
        S["store X_train, y_train"]
    end
    subgraph predict["predict(X_query): all the work"]
        D["distance matrix<br/>(m queries × n train)"] --> A["argsort each row<br/>keep first k"] --> V{"task"}
        V -- classify --> MV["majority vote"]
        V -- regress --> AV["mean of k targets"]
    end
    fit --> predict
```

![KNN for different k](../assets/figures/knn-k-comparison.png)

## 2. Distances

| Name | Formula | Shape of "equal distance" in 2D |
|---|---|---|
| Euclidean (L2) | $\sqrt{\sum_j (a_j - b_j)^2}$ | circle ⭕ |
| Manhattan (L1) | $\sum_j \lvert a_j - b_j\rvert$ | diamond 🔷 (city blocks) |

### The vectorisation trick (the heart of a fast implementation)

Computing $m \times n$ distances with two Python loops is painfully slow. Expand the square:

```math
\lVert a - b\rVert^2 = \lVert a\rVert^2 + \lVert b\rVert^2 - 2\,a^\top b
```

In matrix form, for all pairs at once:

```math
D^2 = \underbrace{\text{rowsum}(A^2)}_{(m,1)} + \underbrace{\text{rowsum}(B^2)^\top}_{(1,n)} - 2\,\underbrace{A B^\top}_{(m,n)}
```

One matrix multiply does the heavy lifting. Floating-point error can make tiny values slightly negative,
so **clip at 0 before `sqrt`**. The simpler broadcasting version `A[:, None, :] - B[None, :, :]` is fine for small data
but needs $m \times n \times d$ memory.

## 3. Feature scaling is not optional

Features: *income* (₹10,000–₹10,00,000) and *age* (18–80). A ₹5,000 income difference swamps a
40-year age difference, so the "nearest" neighbours are chosen almost entirely by income.
**Always standardise before KNN.** Your notebook should show accuracy with and without scaling.

## 4. Choosing k

| k | Boundary | Bias | Variance |
|---|---|---|---|
| 1 | jagged, islands around noisy points | low | **high** |
| moderate (√n is a starting guess) | smooth | balanced | balanced |
| n | constant: predicts the majority class | **high** | low |

Use odd $k$ for binary problems to avoid ties. Pick $k$ with a validation set and plot accuracy vs $k$.

### Proof sketch: k = 1 has zero training error

Every training point's nearest neighbour is itself (distance 0), so it predicts its own label.
That's why training accuracy is useless for choosing $k$. There's a test for this.

## 5. The curse of dimensionality

In high dimensions, "near" stops meaning anything. Take points uniform in a $d$-dimensional unit cube.
To capture just 1% of the data in a sub-cube, its side must be $0.01^{1/d}$:

| $d$ | 1 | 2 | 10 | 100 |
|---|---|---|---|---|
| side length needed | 0.01 | 0.10 | **0.63** | **0.95** |

In 100 dimensions your "neighbourhood" spans 95% of every axis: you're asking strangers, not neighbours.
**Remedies:** feature selection, PCA, or a different algorithm.

## 6. Complexity

| | Time | Memory |
|---|---|---|
| fit | $O(1)$ | $O(nd)$ (stores all data) |
| predict $m$ points | $O(m\,n\,d)$ + sort | $O(mn)$ for the distance matrix |

A **lazy learner**: cheap to train, expensive to predict. That's the opposite of a neural network.
(Real libraries speed this up with KD-trees and ball trees. Mention them in your report as future work.)

---

## 🗺️ Implementation map

| Function | What to do | Pitfall |
|---|---|---|
| `pairwise_distances` | the expansion trick or broadcasting | `sqrt` of tiny negatives → `nan` |
| `KNNClassifier.predict` | `np.argsort(D, axis=1)[:, :k]` → labels → `np.bincount(...).argmax()` | `bincount` needs non-negative ints |
| `KNNRegressor.predict` | mean of neighbour targets | — |

Faster option: `np.argpartition(D, k, axis=1)[:, :k]` finds the k smallest without a full sort, $O(n)$ instead of $O(n\log n)$.

## 📊 Experiments

1. Accuracy vs $k$ (1 → 50) on train and validation. Where's the sweet spot?
2. Scaled vs unscaled features.
3. Euclidean vs Manhattan.
4. Time `predict` with the loop version vs the vectorised version. Report the speed-up.

## ✅ Self-check

<details><summary>1. Why is KNN called a "non-parametric" model?</summary>
It has no fixed set of learned weights. The "parameters" are the training data itself, which grows with n.
</details>

<details><summary>2. Weighted KNN: how would you let closer neighbours count more?</summary>
Weight each vote by 1/distance (handle distance 0 specially) and sum the weights per class.
</details>

<details><summary>3. The dataset has 1 million rows. What's the problem with KNN?</summary>
Every prediction compares against all 1M points: slow, and the distance matrix uses lots of memory. Use approximate nearest-neighbour indexes or another model.
</details>
