# 📏 Evaluation Metrics

> **TL;DR:** A metric is the marking scheme for a model's exam. Choosing the wrong one is like
> grading a maths paper on handwriting. **Module:** `src/mlscratch/metrics.py` · **Tests:** `tests/test_metrics.py`

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    Q{"What does the model output?"} -- "a number<br/>(price, temperature)" --> R["Regression metrics"]
    Q -- "a class<br/>(spam / not spam)" --> C["Classification metrics"]
    R --> MAE["MAE: typical error, robust to outliers"]
    R --> MSE["MSE: punishes big errors heavily"]
    R --> R2["R²: fraction of variance explained"]
    C --> B{"Classes balanced?"}
    B -- yes --> ACC["Accuracy"]
    B -- no --> BAL["Balanced accuracy · F1"]
```

---

## Regression metrics

Let $e_i = y_i - \hat{y}_i$ be the error on sample $i$.

| Metric | Formula | Units | Range | Read it as |
|---|---|---|---|---|
| **MAE** | $\frac{1}{n}\sum \lvert e_i\rvert$ | same as $y$ | $[0, \infty)$ | "on average we're off by ₹X" |
| **MSE** | $\frac{1}{n}\sum e_i^2$ | $y^2$ | $[0, \infty)$ | used for training; harsh on outliers |
| **RMSE** | $\sqrt{\text{MSE}}$ | same as $y$ | $[0, \infty)$ | MSE back in readable units |
| **R²** | $1 - \frac{\sum e_i^2}{\sum (y_i - \bar y)^2}$ | none | $(-\infty, 1]$ | "% of the variation we explain" |

### MAE vs MSE: an analogy

Two students each lose 10 marks in total. Student A loses 1 mark on each of 10 questions;
student B loses all 10 on a single question.

- MAE: both average 1 mark per question, so it treats them **equally**.
- MSE: A scores $10 \times 1^2 = 10$, B scores $1 \times 10^2 = 100$. MSE says B's single disaster is **10× worse**.

Use MSE when big errors are disproportionately bad; use MAE when outliers shouldn't dominate.

### Understanding R²

```math
R^2 = 1 - \frac{\text{SS}_\text{res}}{\text{SS}_\text{tot}} = 1 - \frac{\text{your model's squared error}}{\text{squared error of always guessing the mean}}
```

- $R^2 = 1$: perfect predictions
- $R^2 = 0$: no better than predicting $\bar{y}$ for everyone (the "lazy baseline")
- $R^2 < 0$: **worse** than the lazy baseline. Something is badly wrong.

> **Proof that the mean is the best constant guess under squared error.**
> Minimise $f(c) = \sum (y_i - c)^2$. Setting $f'(c) = -2\sum (y_i - c) = 0$ gives $c = \frac{1}{n}\sum y_i = \bar y$.
> Since $f''(c) = 2n > 0$, it's a minimum. So $\text{SS}_\text{tot}$ is the best you can do *without looking at $X$*,
> and R² measures how much looking at $X$ helped. ∎
> (Fun fact: the best constant under **absolute** error is the **median**.)

---

## Classification metrics

Everything starts from the **confusion matrix**:

![confusion matrix](../assets/figures/confusion-matrix.png)

| Metric | Formula | Question it answers | Example above |
|---|---|---|---|
| **Accuracy** | $\frac{TP + TN}{\text{all}}$ | What fraction did we get right? | 85/100 = 0.85 |
| **Precision** | $\frac{TP}{TP + FP}$ | When we say "positive", how often are we right? | 35/45 = 0.78 |
| **Recall** (sensitivity) | $\frac{TP}{TP + FN}$ | Of all real positives, how many did we catch? | 35/40 = 0.875 |
| **F1** | $\frac{2PR}{P + R}$ | Balance of precision and recall | 0.824 |
| **Balanced accuracy** | mean of recall per class | Accuracy if every class mattered equally | (50/60 + 35/40)/2 = 0.854 |

### Why accuracy lies: the lazy doctor

A disease affects 5 in 100 people. A "doctor" who tells **everyone** they're healthy scores
**95% accuracy**, and misses every single sick patient.

| | Accuracy | Balanced accuracy | F1 (sick = positive) |
|---|---|---|---|
| Lazy doctor | **0.95** 😮 | **0.50** | **0.00** |

Balanced accuracy and F1 expose the fraud. There's a test for exactly this in `tests/test_metrics.py`.

### Precision vs recall: which matters?

| Situation | Costly mistake | Prioritise |
|---|---|---|
| Cancer screening | missing a sick patient (FN) | **Recall** |
| Spam filter | an important email in spam (FP) | **Precision** |
| Fraud alerts | both matter | **F1** |

### Why F1 uses the *harmonic* mean

With $P = 1.0$ and $R = 0.01$, the arithmetic mean is 0.505 ("decent?!") but the harmonic mean is
$\frac{2 \cdot 1 \cdot 0.01}{1.01} \approx 0.02$. The harmonic mean is dragged toward the **smaller** value,
so you can't hide a terrible recall behind a perfect precision.

### Multi-class: macro averaging

For $K$ classes, treat each class in turn as "positive" vs everything else, compute F1, then average:
$\text{F1}_\text{macro} = \frac{1}{K}\sum_k \text{F1}_k$. Every class counts equally, regardless of size.

---

## 🗺️ Implementation map

| Function | Hint | Gotcha |
|---|---|---|
| `mean_squared_error` | copy the MAE pattern | cast to float |
| `r2_score` | two sums | — |
| `accuracy_score` | `np.mean(a == b)` | — |
| `confusion_matrix` | `np.unique` for labels; map labels → indices | labels may not be 0..K−1 |
| `balanced_accuracy_score` | diagonal / row sums | skip classes with zero true samples |
| `f1_score` | count TP/FP/FN with boolean masks | define F1 = 0 when P + R = 0 |

## ✅ Self-check

<details><summary>1. A model has R² = −0.3 on the test set. What does that mean?</summary>
It's worse than always predicting the mean of y. Likely a bug, severe overfitting, or train/test from different distributions.
</details>

<details><summary>2. Why train with MSE but report MAE?</summary>
MSE is smooth and differentiable everywhere (nice gradients); MAE is easier for humans to interpret.
</details>

<details><summary>3. Can precision be high and recall low at the same time? Give an example.</summary>
Yes: a very cautious model that only predicts "positive" when it's extremely sure. Few FPs, many FNs.
</details>
