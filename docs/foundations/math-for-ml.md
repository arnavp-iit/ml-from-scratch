# 📐 Math for ML: the 20% you use 80% of the time

Every algorithm in this repo is built from four ideas: **vectors & matrices**, **derivatives**,
the **chain rule**, and **gradient descent**. Master these and everything else is variation.

---

## 1. Data is a matrix

A dataset with $n$ samples and $d$ features is a matrix $X \in \mathbb{R}^{n \times d}$.
**Rows are examples, columns are features.**

```text
              area   rooms   age        ← d = 3 features (columns)
house 1   [  1200,     3,     10 ]
house 2   [   850,     2,     25 ]      ← n = 4 samples (rows)
house 3   [  2000,     4,      2 ]
house 4   [  1500,     3,     15 ]
```

### Shapes are your best debugging tool

| Expression | Shapes | Result |
|---|---|---|
| `X @ w` | $(n,d) \cdot (d,) $ | $(n,)$: one prediction per sample |
| `X.T @ e` | $(d,n) \cdot (n,)$ | $(d,)$: one number per feature (a gradient!) |
| `A @ W` in a NN | $(n, h_1) \cdot (h_1, h_2)$ | $(n, h_2)$ |

> 🧭 **Habit:** write the shape next to every line while implementing:
> `err = y_pred - y   # (n,)`. 90% of bugs are shape bugs.

### Broadcasting

NumPy stretches dimensions of size 1 automatically:

```python
X - X.mean(axis=0)          # (n, d) - (d,)    → (n, d): subtract each column's mean
A[:, None, :] - B[None]     # (n,1,d) - (1,m,d) → (n, m, d): every pair of rows
```

### Vectorisation

```python
# ❌ slow: Python loop, ~100× slower
total = 0
for i in range(n):
    total += (y[i] - y_hat[i]) ** 2

# ✅ fast: one NumPy call, runs in optimised C
total = np.sum((y - y_hat) ** 2)
```

---

## 2. Derivatives: "if I nudge this, how much does that change?"

$f'(w)$ is the **slope**: nudge $w$ by a tiny $\varepsilon$ and $f$ changes by about $f'(w)\,\varepsilon$.

| $f(w)$ | $f'(w)$ |
|---|---|
| $w^2$ | $2w$ |
| $(w - 3)^2$ | $2(w-3)$ |
| $e^{w}$ | $e^{w}$ |
| $\log w$ | $1/w$ |
| $\sigma(w) = \frac{1}{1+e^{-w}}$ | $\sigma(w)(1-\sigma(w))$ ([proof](../algorithms/02-logistic-regression.md#proof-1-the-derivative-of-the-sigmoid)) |

### Partial derivatives and the gradient

With many weights $w = (w_1, \dots, w_d)$, take the derivative w.r.t. each one, holding the others fixed.
Stack them into the **gradient**:

```math
\nabla L(w) = \left( \frac{\partial L}{\partial w_1}, \; \dots, \; \frac{\partial L}{\partial w_d} \right)
```

> 🏔️ **The gradient points uphill**: the direction of steepest *increase*. So $-\nabla L$ points steepest downhill.

---

## 3. The chain rule: the engine of backpropagation

If $L$ depends on $a$, which depends on $z$, which depends on $w$:

```math
\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w}
```

**Analogy: exchange rates.** If 1 USD = 83 INR and 1 EUR = 1.08 USD, then
1 EUR = 83 × 1.08 INR. Rates along a chain **multiply**. Derivatives are "exchange rates of change".

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    w(("w")) -- "∂z/∂w = x" --> z(("z = wx + b")) -- "∂a/∂z = σ′(z)" --> a(("a = σ(z)")) -- "∂L/∂a" --> L(("L"))
    L -. "backward: multiply the local slopes" .-> w
```

---

## 4. Gradient descent: walking downhill in the fog

> 🌫️ **Analogy.** You're on a mountain in thick fog and want to reach the valley.
> You can't see the valley, but you can feel the slope under your feet.
> Strategy: take a step in the steepest downhill direction, then repeat.

```math
w \leftarrow w - \alpha \, \nabla L(w)
```

$\alpha$ (the **learning rate**) is your stride length.

![gradient descent with three learning rates](../assets/figures/gd-learning-rates.png)

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    I["Initialise w (zeros or small random)"] --> P["Predict ŷ with current w"]
    P --> Lo["Compute loss L(w)"]
    Lo --> G["Compute gradient ∇L(w)"]
    G --> U["Update w ← w − α∇L(w)"]
    U --> C{"Converged or<br/>max iterations?"}
    C -- no --> P
    C -- yes --> D["Return w"]
```

### Proof 1: a small enough step always goes downhill

By the first-order Taylor expansion, for a small step $\Delta$:
$L(w + \Delta) \approx L(w) + \nabla L(w)^\top \Delta$.
Choose $\Delta = -\alpha \nabla L(w)$ with $\alpha > 0$:

```math
L(w - \alpha\nabla L) \approx L(w) - \alpha \,\|\nabla L(w)\|^2 \;\le\; L(w)
```

The loss decreases unless the gradient is zero, i.e. we're at a flat point. ∎

### Proof 2: why α = 1.05 explodes in the picture

For $L(w) = (w-3)^2$, the update is $w \leftarrow w - 2\alpha(w-3)$. Let $e = w - 3$ be the error:

```math
e_{t+1} = (1 - 2\alpha)\, e_t \quad\Longrightarrow\quad e_t = (1-2\alpha)^t\, e_0
```

This shrinks only if $|1 - 2\alpha| < 1$, i.e. $0 < \alpha < 1$.

- $\alpha = 0.1$: factor $0.8$, smooth decay
- $\alpha = 0.9$: factor $-0.8$, so the sign flips each step (**zig-zag**) but it still converges
- $\alpha = 1.05$: factor $-1.1$, so $|e|$ **grows** every step. Divergence. ∎

In general, for a quadratic with curvature (second derivative) $c$, you need $\alpha < 2/c$.
**Steep directions limit your learning rate.** That's the problem [Adam](../algorithms/07-optimizers.md) solves.

### Batch, mini-batch, stochastic

| Variant | Gradient computed on | Pros | Cons |
|---|---|---|---|
| Batch GD | all $n$ samples | exact, smooth | slow per step on big data |
| Stochastic GD | 1 sample | very cheap steps, noise can escape bad spots | very noisy |
| **Mini-batch** | $B$ samples (32–256) | best of both; uses vectorisation | one more hyperparameter |

### Feature scaling: why GD needs it

If one feature is "area" (≈1000s) and another is "rooms" (≈3), the loss surface is a long,
narrow valley. GD zig-zags across it (see the SGD path in the [optimizer figure](../algorithms/07-optimizers.md)).
Standardising each feature to mean 0 and std 1 makes the valley round, so GD walks straight down.

```math
x' = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}
```

⚠️ Compute $\mu, \sigma$ on the **training set only**, then reuse them for the test set.
Using test statistics is **data leakage**: you'd be peeking at the exam.

---

## 5. Generalisation: the whole point

A model that memorises the training data is useless. We want it to do well on **new** data.

![polynomial degree vs fit](../assets/figures/polynomial-fit-degrees.png)

| | Underfitting (high bias) | Good fit | Overfitting (high variance) |
|---|---|---|---|
| Train error | high | low | **very low** |
| Test error | high | low | **high** |
| Fix | more features, bigger model, train longer | 🎉 | more data, regularisation, simpler model, early stopping |

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    D[("Full dataset")] --> TR["Train set ~70%<br/>fit the weights"]
    D --> VA["Validation set ~15%<br/>choose hyperparameters"]
    D --> TE["Test set ~15%<br/>touch ONCE, at the very end"]
```

---

## ✅ Self-check

<details><summary>1. If <code>X</code> is (500, 8) and <code>w</code> is (8,), what shape is <code>X.T @ (X @ w)</code>?</summary>

`X @ w` → (500,); `X.T` is (8, 500); (8, 500) @ (500,) → **(8,)**.
</details>

<details><summary>2. The gradient at the current point is zero. Are we at the minimum?</summary>

Not necessarily. It could be a maximum or a saddle point. For **convex** losses (linear and logistic
regression) any zero-gradient point *is* the global minimum. Neural networks are not convex.
</details>

<details><summary>3. Loss goes up and becomes <code>nan</code> after a few iterations. Most likely cause?</summary>

Learning rate too large (divergence, Proof 2), or unscaled features. Try α ÷ 10 and standardise.
</details>

<details><summary>4. Why must the scaler be fitted on train data only?</summary>

Test data stands in for the future. Using its mean/std leaks information into training and makes
your test score optimistically biased.
</details>

## Further reading

- 3Blue1Brown: *Essence of Linear Algebra* and *Essence of Calculus* (YouTube)
- Deisenroth, Faisal & Ong: *Mathematics for Machine Learning* (free PDF: mml-book.github.io), ch. 2, 5, 7
