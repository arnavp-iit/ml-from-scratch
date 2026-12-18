# 📈 Linear & Polynomial Regression

> **TL;DR:** Find the straight line (or plane) that minimises the total squared error.
> Two ways to solve it: **gradient descent** (walk downhill) or the **normal equation** (jump straight to the answer).
> **Module:** `src/mlscratch/linear_regression.py` · **Tests:** `tests/test_linear_regression.py`

## 🎯 Analogy: the rubber band

Hammer nails into a board at each data point. Attach a stiff rod to each nail with a spring.
The springs pull the rod, and it settles where the **total spring energy** is lowest.
Spring energy grows with the **square** of the stretch, so that resting place is exactly the least-squares line.

![least squares picture](../assets/figures/linreg-least-squares.png)

"Least squares" is literal: we minimise the **total area of those gold squares**.

---

## 1. The model

```math
\hat{y} = w_1 x_1 + w_2 x_2 + \dots + w_d x_d + b = Xw + b
```

- $w$: **weights**. How much each feature pushes the prediction up or down.
- $b$: **bias** (intercept). The prediction when all features are 0.

**Example:** `price = 0.8·area + 5·rooms − 0.3·age + 20`. Each weight is "₹ per unit of that feature".

## 2. The loss

```math
L(w, b) = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2 = \frac{1}{n}\lVert Xw + b - y\rVert^2
```

## 3. Proof: the gradient

Let $e = Xw + b - y$ (shape $n$). Then $L = \frac{1}{n} e^\top e$.

Take one weight $w_j$. Since $\partial e_i / \partial w_j = x_{ij}$:

```math
\frac{\partial L}{\partial w_j} = \frac{1}{n}\sum_i 2 e_i \cdot x_{ij}
\quad\Longrightarrow\quad
\boxed{\nabla_w L = \frac{2}{n} X^\top e}
\qquad
\boxed{\frac{\partial L}{\partial b} = \frac{2}{n}\sum_i e_i}
```

**Intuition for $X^\top e$:** for each feature, add up *(error × feature value)* over all samples.
If the errors are positive whenever feature $j$ is large, then $w_j$ is too big, so the gradient is positive and GD reduces it. ✔️

## 4. Proof: the normal equation (closed form)

Absorb the bias by adding a column of ones: $\tilde X = [\mathbf{1}, X]$, $\theta = [b, w]$.
Set the gradient to zero:

```math
\frac{2}{n}\tilde X^\top(\tilde X\theta - y) = 0
\;\Longrightarrow\;
\tilde X^\top \tilde X\,\theta = \tilde X^\top y
\;\Longrightarrow\;
\boxed{\theta = (\tilde X^\top \tilde X)^{-1}\tilde X^\top y}
```

### Proof: this is the *global* minimum (convexity)

The Hessian (matrix of second derivatives) is $H = \frac{2}{n}\tilde X^\top \tilde X$. For any vector $v$:

```math
v^\top H v = \frac{2}{n}(\tilde X v)^\top(\tilde X v) = \frac{2}{n}\lVert \tilde X v\rVert^2 \ge 0
```

$H$ is positive semi-definite, so $L$ is **convex**: a bowl with no false bottoms.
Any point where the gradient is zero is a global minimum, so GD can't get stuck. ∎

### Gradient descent vs normal equation

| | Gradient descent | Normal equation |
|---|---|---|
| Cost | $O(n d)$ per iteration | $O(n d^2 + d^3)$ once |
| Large $d$ (10,000+ features) | ✅ fine | ❌ inverting $d \times d$ is slow |
| Needs learning rate / scaling | yes | no |
| Exact answer | approximately | yes (up to rounding) |
| Teaches you NN training | ✅ | — |

> 🛠️ In code use `np.linalg.solve(A, b)`, not `np.linalg.inv(A) @ b`. It's faster and numerically stabler.

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    F["fit(X, y)"] --> M{"method?"}
    M -- "gd" --> GD["w, b = 0<br/>repeat n_iters:<br/>e = Xw + b − y<br/>w −= α·(2/n)Xᵀe<br/>b −= α·(2/n)Σe<br/>log MSE"]
    M -- "normal" --> NE["X̃ = [1, X]<br/>solve (X̃ᵀX̃ + λI′)θ = X̃ᵀy<br/>b, w = θ[0], θ[1:]"]
    GD --> R["return self"]
    NE --> R
```

---

## 5. Polynomial regression: curves with a linear model

**Trick:** make new features $x, x^2, x^3, \dots$ and run *the same* linear regression on them.
The model is still **linear in the weights**, which is all that matters for the maths above.

```math
\hat y = w_1 x + w_2 x^2 + \dots + w_k x^k + b
```

![polynomial degree vs fit](../assets/figures/polynomial-fit-degrees.png)

Degree is a knob from **underfitting** to **overfitting**. Choose it with a validation set.

⚠️ Scale first: if $x = 100$ then $x^{10} = 10^{20}$, and gradient descent explodes.

## 6. Ridge (L2) regularisation: a rubber band to the origin

Add a penalty for large weights:

```math
L_\text{ridge} = \text{MSE} + \lambda\lVert w\rVert^2
\qquad
\nabla_w L_\text{ridge} = \frac{2}{n}X^\top e + 2\lambda w
\qquad
\theta = (\tilde X^\top\tilde X + \lambda I')^{-1}\tilde X^\top y
```

($I'$ is the identity with a 0 in the bias position. We don't penalise the intercept.)

**Why it helps:** the degree-15 polynomial needs huge, finely balanced weights to wiggle through every point.
The penalty makes those expensive, so the curve calms down. Bonus: $\tilde X^\top\tilde X + \lambda I'$ is
always invertible for $\lambda > 0$, which fixes duplicate or collinear features.

---

## 🗺️ Implementation map

| Method | What to do | Pitfall |
|---|---|---|
| `_fit_gradient_descent` | loop from the flowchart | forgetting `2/n` changes the effective learning rate |
| `_fit_normal_equation` | `np.hstack` a ones column, `np.linalg.solve` | penalising the bias |
| `predict` | `X @ w + b` | shape `(n, 1)` vs `(n,)` broadcasting surprises |
| `PolynomialRegression.fit` | `polynomial_features` → `super().fit` | not scaling high degrees |

## 📊 Experiments for your notebook & report

1. Loss curve for α ∈ {0.001, 0.01, 0.1, 1.0}. Find where it diverges and explain why with [Proof 2](../foundations/math-for-ml.md#proof-2-why-α--105-explodes-in-the-picture).
2. GD weights vs normal-equation weights: how close after 100 / 1,000 / 10,000 iterations?
3. Train vs validation MSE for polynomial degree 1…15 (the U-shaped curve).
4. Same with ridge λ ∈ {0, 0.01, 0.1, 1}.
5. With and without feature scaling: iterations to converge.

## ✅ Self-check

<details><summary>1. Derive ∂L/∂b on paper without looking.</summary>
L = (1/n)Σ(wᵀxᵢ + b − yᵢ)². ∂/∂b of each term = 2(wᵀxᵢ + b − yᵢ)·1. So ∂L/∂b = (2/n)Σeᵢ.
</details>

<details><summary>2. Why is polynomial regression still called "linear"?</summary>
The prediction is a linear combination of the <i>weights</i>. The features can be any fixed non-linear function of x.
</details>

<details><summary>3. Two features are identical copies. What happens to the normal equation? How does ridge help?</summary>
X̃ᵀX̃ becomes singular (not invertible). Infinitely many solutions. Adding λI makes it positive definite, so there's a unique solution.
</details>

<details><summary>4. Your GD loss decreases but very slowly. Three things to try?</summary>
Scale the features; increase α (carefully); use more iterations. Later: Momentum or Adam.
</details>
