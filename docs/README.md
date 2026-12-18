# 📚 Documentation

Welcome! This folder is the **textbook** for the project. The code in `src/` is where you *build*;
this is where you *understand*.

## How the docs are organised

| Section | What's in it | Read when |
|---|---|---|
| [`guides/`](guides/) | Practical how-tos: setup, git workflow, study plan | Day 1, and whenever you're stuck on tooling |
| [`foundations/`](foundations/) | The maths every algorithm uses: vectors, gradients, gradient descent | Before the first algorithm |
| [`algorithms/`](algorithms/) | One deep-dive per algorithm: analogy → picture → maths → proof → implementation map → self-test | Before and while implementing each module |
| [`design/`](design/) | Design docs: *why* the code is shaped the way it is | Before changing the public API |
| [`project-brief.md`](project-brief.md) | The original task from the club | Whenever you wonder "is this required?" |

## Suggested learning path

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TD
    A["🛠️ Getting started<br/>uv · git · VS Code"] --> B["📐 Math for ML<br/>vectors · gradients · GD"]
    B --> M["📏 Metrics"]
    M --> L1["1 · Linear regression<br/><i>learn gradient descent here</i>"]
    L1 --> L2["2 · Logistic regression<br/><i>same recipe + sigmoid</i>"]
    M --> K1["3 · KNN<br/><i>no training at all</i>"]
    K1 --> K2["4 · K-Means<br/><i>reuses distances</i>"]
    M --> T["5 · Decision tree<br/><i>recursion + impurity</i>"]
    L2 --> N["6 · Neural network<br/><i>logistic regression, stacked</i>"]
    N --> O["7 · Optimizers<br/>Momentum · RMSProp · Adam"]
    O --> X["⭐ Bonus<br/>BatchNorm · Dropout"]
    N & K2 & T --> KG["🏆 Kaggle competition"]
```

Three independent branches (regression → NN, KNN → K-Means, trees) meet at the end.
If you get stuck on one, switch to another branch for a while.

## The algorithm pages

| # | Page | One-line idea | Analogy |
|---|---|---|---|
| 0 | [Metrics](algorithms/00-metrics.md) | How do we score a model? | Exam marking scheme |
| 1 | [Linear regression](algorithms/01-linear-regression.md) | Fit the best straight line | Stretching a rubber band through points |
| 2 | [Logistic regression](algorithms/02-logistic-regression.md) | Turn a line into a probability | A dimmer switch, not an on/off switch |
| 3 | [KNN](algorithms/03-knn.md) | Copy your nearest neighbours | Asking the 5 people sitting closest to you |
| 4 | [K-Means](algorithms/04-kmeans.md) | Find natural groups | Placing pizza shops in a city |
| 5 | [Decision tree](algorithms/05-decision-tree.md) | Ask yes/no questions | The game *20 Questions* |
| 6 | [Neural network](algorithms/06-neural-network.md) | Stack simple units into a complex function | An assembly line of specialists |
| 7 | [Optimizers](algorithms/07-optimizers.md) | Smarter ways to walk downhill | A ball with momentum; a hiker who adapts stride |

## Conventions used in the docs

| Symbol | Meaning | Shape |
|---|---|---|
| $n$ | number of samples (rows) | — |
| $d$ | number of features (columns) | — |
| $X$ | data matrix | $(n, d)$ |
| $y$ | targets / labels | $(n,)$ |
| $w$, $b$ | weights, bias | $(d,)$, scalar |
| $\hat{y}$ | prediction | $(n,)$ |
| $\alpha$ | learning rate | scalar |
| $L$ | loss (what we minimise) | scalar |

> 💡 **Tip:** these pages render best on GitHub, or in VS Code with the
> *Markdown Preview Mermaid Support* extension (press `Ctrl+Shift+V`).
