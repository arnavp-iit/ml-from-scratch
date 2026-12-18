# 🌳 Decision Tree

> **TL;DR:** Repeatedly split the data with the yes/no question that makes the groups **purest**,
> until the groups are pure or a depth limit is hit. Predict with the majority class of the leaf.
> **Module:** `src/mlscratch/decision_tree.py` · **Tests:** `tests/test_decision_tree.py`

## 🎯 Analogy: the game *20 Questions*

"Is it alive?" → "Is it bigger than a cat?" → "Does it live in water?" …
A good player asks the question that **splits the remaining possibilities most evenly**.
"Is it a giraffe?" as the first question is a terrible split. A decision tree learns to ask good questions from data.

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    R{"sex = male?"} -- yes --> A{"age ≤ 9.5?"}
    R -- no --> B{"ticket class ≤ 2?"}
    A -- yes --> L1["🟢 survived<br/>(70%)"]
    A -- no --> L2["🔴 died<br/>(83%)"]
    B -- yes --> L3["🟢 survived<br/>(95%)"]
    B -- no --> L4["🔴 died<br/>(50%)"]
```
*A typical depth-2 tree on the Titanic dataset (illustrative numbers). Every root-to-leaf path is a human-readable rule.*

---

## 1. Measuring "purity"

For a node whose samples have class proportions $p_1, \dots, p_K$:

| Impurity | Formula | Pure node | 50/50 (binary) |
|---|---|---|---|
| **Gini** | $1 - \sum_c p_c^2$ | 0 | 0.5 |
| **Entropy** | $-\sum_c p_c \log_2 p_c$ | 0 | 1.0 |

![impurity curves](../assets/figures/impurity-curves.png)

They have almost the same shape, so in practice they usually pick the same splits. Gini is a bit cheaper (no log).

**Gini, intuitively:** pick two random samples from the node, with replacement. Gini is the probability they have
**different** labels. Pure node → 0.
**Entropy, intuitively:** the average number of yes/no questions (bits) needed to identify a random sample's class.

## 2. Choosing a split: information gain

Split node $S$ into $S_L$ ($x_j \le t$) and $S_R$ ($x_j > t$):

```math
\text{Gain}(j, t) = I(S) - \left[\frac{|S_L|}{|S|} I(S_L) + \frac{|S_R|}{|S|} I(S_R)\right]
```

(parent impurity minus the *size-weighted* children's impurity). Try every feature $j$ and every candidate threshold $t$, and keep the best.

### Worked example

Parent: 10 samples, 5 🔵 5 🟠, so Gini = 0.5.
Split A: left = 4🔵 0🟠 (Gini 0), right = 1🔵 5🟠 (Gini $1 - (1/6)^2 - (5/6)^2 = 0.278$).

```math
\text{Gain}_A = 0.5 - \left[\tfrac{4}{10}\cdot 0 + \tfrac{6}{10}\cdot 0.278\right] = 0.5 - 0.167 = \mathbf{0.333}
```

Split B: left = 3🔵 2🟠, right = 2🔵 3🟠, both Gini 0.48, so Gain = 0.02. **Split A wins easily.**

### Which thresholds to try?

Only the **midpoints between consecutive sorted unique values**. Any threshold strictly between two
neighbouring values produces the identical partition, so checking one per gap is enough. With $u$ unique values,
that's $u - 1$ candidates per feature.

## 3. Building the tree: recursion

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    G["_grow(X, y, depth)"] --> S{"stop?<br/>depth = max_depth · too few samples<br/>· all labels equal · no gain > 0"}
    S -- yes --> LEAF["return Leaf(majority class)"]
    S -- no --> BS["_best_split(X, y)<br/>→ feature j, threshold t"]
    BS --> SPLIT["mask = X[:, j] ≤ t"]
    SPLIT --> LEFT["left = _grow(X[mask], y[mask], depth+1)"]
    SPLIT --> RIGHT["right = _grow(X[~mask], y[~mask], depth+1)"]
    LEFT & RIGHT --> NODE["return Node(j, t, left, right)"]
```

This is **greedy**: each split is the best *right now*, with no look-ahead. Finding the globally optimal
tree is NP-complete, so greedy is the practical choice.

## 4. What trees see: axis-aligned boxes

Each split is a vertical or horizontal cut, so a tree carves the feature space into rectangles:

![tree partitions](../assets/figures/tree-partitions.png)

- **Depth 1:** one cut. Can't solve XOR.
- **Depth 2:** two cuts, and XOR is solved. (Remember: logistic regression can *never* solve XOR.)
- **Depth 10:** tiny boxes around noisy points. Classic **overfitting**.

## 5. Controlling overfitting

| Knob | Effect |
|---|---|
| `max_depth` | limits the number of questions |
| `min_samples_split` | don't split tiny groups |
| `min_impurity_decrease` *(extension)* | split only if the gain is worth it |
| post-pruning *(extension)* | grow fully, then cut back branches that don't help validation accuracy |
| **ensembles** *(extension)* | **Random Forest** = many trees on random subsets; **Gradient Boosting** = trees that fix each other's errors. These win Kaggle competitions. |

## 6. Strengths and weaknesses

| 👍 | 👎 |
|---|---|
| Interpretable rules | High variance: small data changes → different tree |
| No feature scaling needed (only order matters) | Axis-aligned boundaries only |
| Handles non-linear patterns, mixed feature types | Greedy, so not globally optimal |
| Built-in feature importance | Overfits without limits |

## 7. Complexity

Naively, `_best_split` tries $d$ features × up to $n$ thresholds × $O(n)$ to compute impurities = $O(d\,n^2)$ per node.
**Optimisation for your report:** sort each feature once, then sweep thresholds left to right while updating
class counts incrementally. That gives $O(d\,n\log n)$ per node.

---

## 🗺️ Implementation map

| Function | What to do | Pitfall |
|---|---|---|
| `gini`, `entropy` | `np.unique(y, return_counts=True)` → proportions | `log(0)`: drop zero proportions |
| `_best_split` | loop features × midpoints, compute weighted child impurity | splits leaving one side empty |
| `_grow` | the flowchart; leaf value = `np.bincount(y).argmax()` | forgetting the "no positive gain" stop |
| `predict` | walk from root: `left if x[f] <= t else right` | recursion vs loop (loop is fine) |
| `depth` | recursive: leaf = 0, else 1 + max(children) | — |

## 📊 Experiments

1. Train/test accuracy vs `max_depth` (1 → 20). Find where test accuracy peaks.
2. Gini vs entropy: do they choose the same root split?
3. Print the learned tree as text rules (write a small `print_tree` helper).
4. Feature importance: total impurity decrease contributed by each feature.

## ✅ Self-check

<details><summary>1. Why don't trees need feature scaling?</summary>
A split "x ≤ t" depends only on the ordering of values. Any monotonic rescaling gives the same partitions.
</details>

<details><summary>2. Compute Gini for a node with 8 🔵 and 2 🟠.</summary>
1 − 0.8² − 0.2² = 1 − 0.64 − 0.04 = 0.32.
</details>

<details><summary>3. Why weight the children's impurity by their size?</summary>
Otherwise splitting off a single pure sample (impurity 0) would look amazing even though it barely helps the other 99%.
</details>
