# 🏃 Optimizers: SGD, Momentum, RMSProp, Adam

> **TL;DR:** Plain gradient descent uses the *same* step size in every direction and forgets the past.
> **Momentum** remembers the past direction; **RMSProp** adapts the step per parameter; **Adam** does both.
> **Module:** `src/mlscratch/optimizers.py` · **Tests:** `tests/test_optimizers.py`

## The problem: long narrow valleys

Real loss surfaces are steep in some directions and gentle in others. Plain GD's learning rate is
capped by the **steepest** direction (see [Proof 2 in the foundations](../foundations/math-for-ml.md#proof-2-why-α--105-explodes-in-the-picture)),
so it crawls along the gentle one while zig-zagging across the steep one.

![optimizer paths](../assets/figures/optimizer-paths.png)

*Same start, 40 steps each. SGD (red) zig-zags; Momentum (blue) overshoots but accelerates; RMSProp (green) and Adam (orange) head almost straight for the minimum.*

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    SGD["SGD<br/>step = −α·g"] -- "+ memory of direction" --> MOM["Momentum<br/>velocity"]
    SGD -- "+ per-parameter step size" --> RMS["RMSProp<br/>÷ √(avg g²)"]
    MOM --> ADAM["Adam<br/>both + bias correction"]
    RMS --> ADAM
```

All share one interface: `optimizer.step(params, grads)`, updating arrays **in place**.

---

## 1. SGD

```math
\theta \leftarrow \theta - \alpha\,g
```

## 2. Momentum: a heavy ball rolling downhill

> 🎳 A bowling ball doesn't stop and turn at every bump. It builds up speed in a consistent direction,
> and side-to-side jiggles cancel out.

```math
v \leftarrow \beta v + g \qquad \theta \leftarrow \theta - \alpha v \qquad (\beta \approx 0.9)
```

**Why it works.** Unroll the recursion: $v_t = g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \dots$, a decaying sum of past gradients.

- In the **gentle** direction the gradients agree, so they add up. With a constant gradient $g$: $v \to g/(1-\beta) = 10g$ for $\beta = 0.9$. That's **10× acceleration**.
- In the **steep** direction the gradients alternate in sign, so they cancel and the zig-zag is damped.

## 3. RMSProp: a hiker who adjusts stride per direction

> 🥾 On steep scree you take tiny careful steps; on flat meadow you stride out.
> RMSProp does this separately **for each parameter**.

```math
s \leftarrow \beta s + (1-\beta)\,g^2 \qquad \theta \leftarrow \theta - \alpha\,\frac{g}{\sqrt{s} + \epsilon}
```

$s$ tracks the recent average **squared** gradient. Dividing by $\sqrt{s}$ normalises each step to roughly size $\alpha$,
whether the gradient is huge or tiny. $\epsilon \approx 10^{-8}$ prevents division by zero.

## 4. Adam = Momentum + RMSProp + bias correction

```math
\begin{aligned}
t &\leftarrow t + 1 \\
m &\leftarrow \beta_1 m + (1-\beta_1)\,g && \text{(1st moment: average direction)}\\
v &\leftarrow \beta_2 v + (1-\beta_2)\,g^2 && \text{(2nd moment: average magnitude)}\\
\hat m &= m / (1-\beta_1^t), \quad \hat v = v / (1-\beta_2^t) && \text{(bias correction)}\\
\theta &\leftarrow \theta - \alpha\,\hat m / (\sqrt{\hat v} + \epsilon)
\end{aligned}
```

Defaults: $\alpha = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$. These work surprisingly often.

### Proof: why bias correction is needed

$m$ starts at 0. Suppose the gradients have a constant mean, $\mathbb{E}[g_i] = \bar g$. Unrolling:

```math
m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{\,t-i} g_i
\;\Rightarrow\;
\mathbb{E}[m_t] = \bar g\,(1-\beta_1)\sum_{i=0}^{t-1}\beta_1^{\,i} = \bar g\,(1 - \beta_1^{\,t})
```

At $t = 1$ with $\beta_1 = 0.9$, $m$ is only **10%** of the true average. It's biased toward 0.
Dividing by $(1 - \beta_1^t)$ removes the bias exactly. As $t$ grows, $\beta_1^t \to 0$ and the correction fades away. ∎
(For $v$ with $\beta_2 = 0.999$ the bias is far worse early on: it takes ~1000 steps to fade.)

---

## Which one should I use?

| Optimizer | Extra memory | Hyperparameters | When |
|---|---|---|---|
| SGD | none | α | convex problems; as a baseline |
| Momentum | 1× params | α, β | often generalises best when well-tuned |
| RMSProp | 1× params | α, β | recurrent nets, non-stationary problems |
| **Adam** | 2× params | α, β₁, β₂ | **default first choice** for neural nets |

## 🗺️ Implementation map

| Class | State to keep | Pitfall |
|---|---|---|
| `SGD` | none | `p = p - …` creates a *new* array; use `p -= …` to update in place |
| `Momentum` | `v` list, lazily created with `np.zeros_like` on first `step` | — |
| `RMSProp` | `s` list | forgetting `eps` |
| `Adam` | `m`, `v` lists and step counter `t` | incrementing `t` per parameter instead of per step |

> 🧪 `test_updates_in_place` exists because the neural network passes its *own* weight arrays.
> If `step` rebinds a local name instead of mutating the array, the network never learns.

## 📊 Experiments

1. Reproduce the valley figure with your implementation.
2. Train the same NN on MNIST with each optimizer: loss vs epoch on one plot.
3. Adam with and without bias correction: compare the first 50 steps.
4. Learning-rate sensitivity: final loss vs α (log scale) for SGD vs Adam.

## ✅ Self-check

<details><summary>1. With β = 0.9 and a constant gradient, what does Momentum's velocity approach?</summary>
v → g/(1−β) = 10g.
</details>

<details><summary>2. Why does RMSProp take the square root of s, not s itself?</summary>
s has units of g². √s has the same units as g, so g/√s is dimensionless and the step size is controlled by α.
</details>

<details><summary>3. What does Adam reduce to if β₁ = 0 and you skip bias correction?</summary>
RMSProp (m = g at every step).
</details>
