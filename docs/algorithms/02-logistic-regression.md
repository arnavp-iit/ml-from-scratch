# 🔀 Logistic Regression

> **TL;DR:** Linear regression gives any number. Squash it through a **sigmoid** to get a
> probability between 0 and 1, then train with **cross-entropy**. Despite the name, it's a *classifier*.
> **Module:** `src/mlscratch/logistic_regression.py` · **Tests:** `tests/test_logistic_regression.py`

## 🎯 Analogy: a dimmer switch, not an on/off switch

A hard rule ("if score > 0 then spam") is an on/off switch: no notion of *how sure*.
Logistic regression is a **dimmer**: far on one side means "definitely spam (0.99)", right at the
boundary means "no idea (0.5)". That confidence is what makes it trainable with gradients.

---

## 1. The model

```math
z = Xw + b \qquad\qquad p = \sigma(z) = \frac{1}{1 + e^{-z}} = P(y = 1 \mid x)
```

![sigmoid](../assets/figures/sigmoid.png)

Predict class 1 if $p \ge 0.5$, i.e. if $z \ge 0$. The **decision boundary** $w^\top x + b = 0$ is a
straight line (a hyperplane in higher dimensions):

![logistic decision boundary](../assets/figures/logistic-boundary.png)

### What do the weights mean? Log-odds

Rearranging $p = \sigma(z)$ gives $\log\frac{p}{1-p} = w^\top x + b$.
So **each unit increase in $x_j$ multiplies the odds by $e^{w_j}$**.
That interpretability is why doctors and banks still love this model.

---

## 2. The loss: binary cross-entropy (log loss)

```math
L = -\frac{1}{n}\sum_{i=1}^n \Big[\, y_i \log p_i + (1 - y_i)\log(1 - p_i) \,\Big]
```

![log loss](../assets/figures/log-loss.png)

If the truth is 1 and you said $p = 0.99$, the loss is tiny (0.01). If you said $p = 0.01$, it's $-\log 0.01 = 4.6$.
**Confident and wrong is punished brutally.**

### Where does this formula come from? Maximum likelihood

Model each label as a biased coin flip: $P(y_i \mid x_i) = p_i^{\,y_i}(1-p_i)^{1-y_i}$
(this equals $p_i$ when $y_i = 1$ and $1 - p_i$ when $y_i = 0$). The probability of the whole dataset is the product.
Maximising it is the same as minimising the negative log:

```math
-\log \prod_i p_i^{y_i}(1-p_i)^{1-y_i} = -\sum_i \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big]
```

Cross-entropy isn't arbitrary: it's **"make the observed labels as likely as possible."**

### Why not just use MSE?

MSE on top of a sigmoid is **non-convex** (bumpy, with flat plateaus), and its gradient contains $\sigma'(z)$,
which vanishes when the model is confidently wrong. That's exactly when you need a big correction.
Cross-entropy cancels that factor (Proof 2), so the gradient stays strong.

---

## 3. Proofs

### Proof 1: the derivative of the sigmoid

```math
\sigma(z) = (1 + e^{-z})^{-1}
\;\Rightarrow\;
\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2}
= \underbrace{\frac{1}{1+e^{-z}}}_{\sigma(z)} \cdot \underbrace{\frac{e^{-z}}{1+e^{-z}}}_{1 - \sigma(z)}
= \sigma(z)\big(1 - \sigma(z)\big) \quad\blacksquare
```

Its maximum is $0.25$ at $z = 0$, a fact that comes back to haunt deep networks ([vanishing gradients](06-neural-network.md)).

### Proof 2: the gradient is beautifully simple

For one sample, $\ell = -[y\log p + (1-y)\log(1-p)]$ with $p = \sigma(z)$:

```math
\frac{\partial \ell}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{p - y}{p(1-p)}
```

```math
\frac{\partial \ell}{\partial z} = \frac{\partial \ell}{\partial p}\cdot\sigma'(z) = \frac{p - y}{p(1-p)} \cdot p(1-p) = \boxed{p - y}
```

The $p(1-p)$ cancels perfectly. With $\partial z / \partial w = x$ and averaging over samples:

```math
\boxed{\nabla_w L = \frac{1}{n}X^\top(p - y)} \qquad \boxed{\frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i)}
```

🤯 **Same form as linear regression**: features transposed times *(prediction − truth)*.
This isn't a coincidence. Both are *generalised linear models* with their "natural" loss.

### Proof 3: the loss is convex

The Hessian is $H = \frac{1}{n}X^\top S X$ where $S = \text{diag}(p_i(1-p_i))$, all entries $\ge 0$.
For any $v$: $v^\top H v = \frac{1}{n}\sum_i p_i(1-p_i)(x_i^\top v)^2 \ge 0$. Convex, so there's one global minimum. ∎

---

## 4. Training loop

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    X["X, y"] --> Z["z = Xw + b"] --> P["p = σ(z)"] --> L["loss = BCE(p, y)<br/><i>clip p to avoid log 0</i>"]
    P --> G["dw = Xᵀ(p − y)/n<br/>db = mean(p − y)"] --> U["w −= α·dw<br/>b −= α·db"] --> Z
```

## 5. Numerical stability, the professional touch

| Danger | Where | Fix |
|---|---|---|
| `np.exp(-z)` overflows for $z = -1000$ | `sigmoid` | `np.clip(z, -500, 500)` |
| `log(0) = -inf` | loss | clip $p$ to $[10^{-15}, 1 - 10^{-15}]$ |
| Perfectly separable data → weights grow forever | training | L2 penalty $\lambda\lVert w\rVert^2$, or stop early |

## 6. Beyond two classes

- **One-vs-rest:** train $K$ binary models ("class $k$ vs everything else"), predict the most confident.
- **Softmax regression:** $K$ outputs with $\text{softmax}$. This is exactly a [neural network](06-neural-network.md) with no hidden layer.

---

## 🗺️ Implementation map

| Function | What to do | Pitfall |
|---|---|---|
| `sigmoid` | the formula, with clipping | overflow warnings |
| `fit` | GD loop above; record loss each iteration | forgetting to clip inside `log` |
| `predict_proba` | `sigmoid(X @ w + b)` | returning shape `(n, 1)` |
| `predict` | `(proba >= threshold).astype(int)` | — |

## 📊 Experiments for your notebook & report

1. Breast-cancer dataset: accuracy, balanced accuracy, F1. Then move the threshold from 0.5 → 0.3. What happens to recall?
2. Plot the decision boundary on two chosen features.
3. Show the weights growing without bound on separable data; then fix it with L2.
4. Try MSE loss instead of cross-entropy and compare the convergence speed.

## ✅ Self-check

<details><summary>1. Prove σ(−z) = 1 − σ(z).</summary>
σ(−z) = 1/(1+eᶻ). Multiply top and bottom by e⁻ᶻ: e⁻ᶻ/(e⁻ᶻ+1) = 1 − 1/(1+e⁻ᶻ) = 1 − σ(z).
</details>

<details><summary>2. What shape is the decision boundary of logistic regression? How could you make it curved?</summary>
A hyperplane. Make it curved with polynomial features (x₁², x₁x₂, …) or use a neural network.
</details>

<details><summary>3. A weight w₃ = 0.7. Interpret it.</summary>
Each +1 in feature 3 multiplies the odds of class 1 by e^0.7 ≈ 2.0, holding the others fixed.
</details>
