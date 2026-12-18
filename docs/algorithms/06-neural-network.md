# 🧠 Neural Network (Multi-Layer Perceptron)

> **TL;DR:** Stack layers of "linear map → non-linear squash". Forward pass computes the prediction;
> **backpropagation** (the chain rule, organised) computes every gradient in one backward sweep.
> **Module:** `src/mlscratch/neural_network.py` · **Tests:** `tests/test_neural_network.py`

## 🎯 Analogy: an assembly line of specialists

A raw image enters a factory. Workers at station 1 detect edges, station 2 combines edges into shapes,
station 3 recognises "eye", "wheel", "whisker", and the final inspector says "cat".
No one told the workers what to look for. When the inspector is wrong, **blame flows backwards**
down the line, and each worker adjusts in proportion to how much they contributed to the mistake.
That blame-passing is backpropagation.

---

## 1. One neuron = logistic regression

```math
a = \phi(w^\top x + b)
```

A neuron is a weighted sum followed by an **activation** $\phi$. With $\phi = \sigma$ it's
*exactly* [logistic regression](02-logistic-regression.md). A network is many of these, layered.

## 2. The architecture

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    subgraph IN["Input (d = 3)"]
        x1(("x₁"))
        x2(("x₂"))
        x3(("x₃"))
    end
    subgraph H1["Hidden 1 (4) · ReLU"]
        h1(("a¹₁"))
        h2(("a¹₂"))
        h3(("a¹₃"))
        h4(("a¹₄"))
    end
    subgraph H2["Hidden 2 (3) · ReLU"]
        g1(("a²₁"))
        g2(("a²₂"))
        g3(("a²₃"))
    end
    subgraph OUT["Output (2) · softmax"]
        o1(("ŷ₁"))
        o2(("ŷ₂"))
    end
    x1 & x2 & x3 --> h1 & h2 & h3 & h4
    h1 & h2 & h3 & h4 --> g1 & g2 & g3
    g1 & g2 & g3 --> o1 & o2
```

This is `NeuralNetwork(layer_sizes=[3, 4, 3, 2])`. The list can be **any length**, which is the "dynamic" requirement.

| Layer $l$ | Weights $W^{[l]}$ | Bias $b^{[l]}$ | Parameters |
|---|---|---|---|
| 3 → 4 | $(3, 4)$ | $(1, 4)$ | 16 |
| 4 → 3 | $(4, 3)$ | $(1, 3)$ | 15 |
| 3 → 2 | $(3, 2)$ | $(1, 2)$ | 8 |

## 3. Why non-linearity is essential (proof)

Without activations, two layers compute $(XW_1 + b_1)W_2 + b_2 = X\underbrace{(W_1W_2)}_{W'} + \underbrace{(b_1W_2 + b_2)}_{b'}$:
**still one linear layer.** Stacking 100 linear layers = 1 linear layer. ∎
Activations are what let the network bend:

![linear vs neural network](../assets/figures/nn-vs-linear.png)

### Activation functions

![activations](../assets/figures/activations.png)

| Activation | Formula | Derivative | Use |
|---|---|---|---|
| **ReLU** | $\max(0, z)$ | $1$ if $z > 0$ else $0$ | default for hidden layers |
| **tanh** | $\tanh z$ | $1 - \tanh^2 z$ | hidden layers, zero-centred |
| **sigmoid** | $\sigma(z)$ | $\sigma(1-\sigma)$, at most 0.25 | binary output layer |
| **softmax** | $\frac{e^{z_k}}{\sum_j e^{z_j}}$ | (see Proof 2) | multi-class output layer |
| identity | $z$ | 1 | regression output layer |

## 4. Forward pass

For $l = 1 \dots L$, with $A^{[0]} = X$:

```math
Z^{[l]} = A^{[l-1]}W^{[l]} + b^{[l]} \qquad A^{[l]} = \phi^{[l]}(Z^{[l]})
```

**Cache every $Z^{[l]}$ and $A^{[l]}$.** The backward pass needs them.

## 5. Backpropagation

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
sequenceDiagram
    participant X as Input X
    participant L1 as Layer 1
    participant L2 as Layer 2
    participant Out as Output + Loss
    X->>L1: Z¹ = XW¹ + b¹, A¹ = ReLU(Z¹)
    L1->>L2: Z² = A¹W² + b², A² = ReLU(Z²)
    L2->>Out: Z³ = A²W³ + b³, Ŷ = softmax(Z³), loss
    Note over Out: dZ³ = (Ŷ − Y) / m
    Out-->>L2: dW³ = A²ᵀdZ³, dA² = dZ³W³ᵀ
    Note over L2: dZ² = dA² ⊙ ReLU′(Z²)
    L2-->>L1: dW² = A¹ᵀdZ², dA¹ = dZ²W²ᵀ
    Note over L1: dZ¹ = dA¹ ⊙ ReLU′(Z¹)
    L1-->>X: dW¹ = XᵀdZ¹
```

### The four equations

Write $\delta^{[l]} = \partial L / \partial Z^{[l]}$ (the "blame" arriving at layer $l$):

```math
\begin{aligned}
\delta^{[L]} &= \frac{1}{m}\big(A^{[L]} - Y\big) && \text{(output: see Proof 2)}\\
\frac{\partial L}{\partial W^{[l]}} &= A^{[l-1]\top}\,\delta^{[l]} && \text{(weight gradient)}\\
\frac{\partial L}{\partial b^{[l]}} &= \textstyle\sum_{\text{rows}} \delta^{[l]} && \text{(bias gradient)}\\
\delta^{[l-1]} &= \big(\delta^{[l]}\,W^{[l]\top}\big) \odot \phi'\big(Z^{[l-1]}\big) && \text{(pass blame backwards)}
\end{aligned}
```

($\odot$ = element-wise multiply, $m$ = batch size.)

### Proof 1: the weight-gradient rule

$Z = AW + b$, so $Z_{ik} = \sum_j A_{ij}W_{jk} + b_k$, and $\partial Z_{ik}/\partial W_{jk} = A_{ij}$. By the chain rule:

```math
\frac{\partial L}{\partial W_{jk}} = \sum_i \frac{\partial L}{\partial Z_{ik}}\,A_{ij} = \big(A^\top \delta\big)_{jk} \quad\blacksquare
```

Shape check: $A^\top$ is $(h_{l-1}, m)$ and $\delta$ is $(m, h_l)$, giving $(h_{l-1}, h_l)$, the same as $W$. ✔️
**If your gradient's shape doesn't match the parameter's shape, there's a bug.**

### Proof 2: softmax + cross-entropy gives (p − y)

Loss for one sample with one-hot $y$: $\ell = -\sum_k y_k \log p_k$, where $p_k = e^{z_k}/\sum_j e^{z_j}$.
First, $\partial \log p_k / \partial z_j = \mathbb{1}[k = j] - p_j$. Then:

```math
\frac{\partial \ell}{\partial z_j} = -\sum_k y_k\big(\mathbb{1}[k=j] - p_j\big) = -y_j + p_j\underbrace{\textstyle\sum_k y_k}_{=1} = p_j - y_j \quad\blacksquare
```

The same $(p - y)$ appears for sigmoid + BCE ([logistic regression](02-logistic-regression.md#proof-2-the-gradient-is-beautifully-simple))
and for identity + MSE/2. One line of code covers all three tasks.

## 6. Initialisation

| Choice | What happens |
|---|---|
| All zeros | Every neuron in a layer computes the same thing and gets the same gradient. They stay clones forever (**symmetry problem**). |
| Too large | Activations explode, or saturate tanh/sigmoid, so gradients vanish |
| **He** (ReLU): $W \sim \mathcal{N}(0, \tfrac{2}{\text{fan-in}})$ | keeps the activation variance stable across layers |
| **Xavier** (tanh): $W \sim \mathcal{N}(0, \tfrac{1}{\text{fan-in}})$ | same idea for tanh |

## 7. Vanishing gradients

Backprop multiplies one factor $\phi'(z)$ per layer. With sigmoid, $\phi' \le 0.25$, so after 10 layers
the gradient is scaled by at most $0.25^{10} \approx 10^{-6}$. Early layers stop learning.
**ReLU's derivative is exactly 1 for active units**, which is a big reason deep learning took off after 2010.

## 8. The training loop

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    I["init W, b (He/Xavier)"] --> E["for epoch in range(epochs)"]
    E --> SH["shuffle data"] --> MB["for each mini-batch"]
    MB --> FW["forward → cache Z, A"] --> BW["backward → dW, db"] --> OP["optimizer.step(params, grads)"]
    OP --> MB
    MB -- "epoch done" --> LG["record loss on full data"] --> E
```

## 9. Gradient checking: prove your backprop is right

Compare the analytic gradient with a numerical one on a tiny network:

```math
\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta + \varepsilon e_i) - L(\theta - \varepsilon e_i)}{2\varepsilon}, \quad \varepsilon = 10^{-5}
```

Relative error $\frac{\lVert g_\text{analytic} - g_\text{numeric}\rVert}{\lVert g_\text{analytic}\rVert + \lVert g_\text{numeric}\rVert}$ below $10^{-7}$ is excellent;
above $10^{-3}$ means a bug. **Put this in a notebook. Reviewers love it.**

## 10. Bonus: Dropout and Batch Normalization

**Dropout** (training only): randomly zero each hidden unit with probability $1 - q$, then divide by $q$
("inverted dropout") so the expected value is unchanged. *Analogy:* a team where random members skip each practice,
so nobody can rely on one star player.

**Batch Norm:** normalise each layer's $Z$ over the mini-batch, $\hat Z = \frac{Z - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$,
then learn a scale and shift: $\gamma\hat Z + \beta$. It stabilises and speeds up training. At test time, use
running averages of $\mu$ and $\sigma^2$. Its backward pass is a great derivation exercise for the report.

---

## 🗺️ Implementation map

| Method | What to do | Pitfall |
|---|---|---|
| `relu`, `relu_grad`, `tanh_grad`, `sigmoid`, `softmax` | formulas above | softmax overflow: subtract the row max first |
| `_init_params` | He/Xavier; biases zeros shaped `(1, h)` | using `(h,)` biases breaks some broadcasts |
| `_forward` | loop over layers; last layer uses the task's output activation | applying ReLU to the output |
| `_backward` | the four equations, from last layer to first | missing `/m`; forgetting $\phi'$ |
| `_prepare_targets` | one-hot for multiclass; column vector otherwise | `y` shape `(n,)` vs `(n, 1)` |
| `fit` | the loop diagram | not shuffling; not resetting the loss history |

## 📊 Experiments

1. Gradient check (section 9).
2. XOR / two moons: decision boundary for [2, 2, 1], [2, 8, 1], [2, 16, 16, 1].
3. MNIST digits: accuracy vs depth and width; training curves.
4. ReLU vs tanh vs sigmoid hidden activations on a 5-layer network: the vanishing-gradient effect.
5. Optimizer comparison (next page).

## ✅ Self-check

<details><summary>1. How many parameters does [784, 128, 64, 10] have?</summary>
784·128+128 + 128·64+64 + 64·10+10 = 100,480 + 8,256 + 650 = <b>109,386</b>.
</details>

<details><summary>2. Why must the forward pass cache Z and A?</summary>
Backprop needs A^[l−1] for dW and Z^[l] for φ′(Z). Recomputing them would double the cost.
</details>

<details><summary>3. Training loss is stuck from epoch 1 and all predictions are identical. Suspects?</summary>
Zero initialisation (symmetry), dead ReLUs from a huge learning rate, or forgetting to actually apply the update.
</details>
