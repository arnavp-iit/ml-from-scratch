# 0001: Library API: the estimator contract

| | |
|---|---|
| **Status** | Accepted |
| **Date** | 2026-12-18 |

## Context

The library has eight modules written over several weeks. Notebooks, tests and the Kaggle code must be able to
swap one model for another without special cases. The brief allows only NumPy and Pandas.

## Goals
- One uniform, predictable interface for every model.
- Familiar to anyone who has used scikit-learn (an industry-standard convention).
- Easy to test: deterministic given a seed.

## Non-goals
- Pipelines, cross-validation helpers, hyperparameter search. (Could be added later in `utils`.)
- GPU support, sparse matrices.

## Design

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
classDiagram
    class Estimator {
        <<convention>>
        +__init__(hyperparameters)
        +fit(X, y) self
        +predict(X) ndarray
    }
    class Classifier {
        <<convention>>
        +predict_proba(X) ndarray
    }
    Estimator <|-- LinearRegression
    LinearRegression <|-- PolynomialRegression
    Estimator <|-- Classifier
    Classifier <|-- LogisticRegression
    Estimator <|-- KNNClassifier
    KNNClassifier <|-- KNNRegressor
    Estimator <|-- DecisionTreeClassifier
    Classifier <|-- NeuralNetwork
    class KMeans {
        +fit(X) self
        +predict(X) ndarray
        +fit_predict(X) ndarray
    }
```

**Rules**

1. `__init__` **only stores hyperparameters**. No data, no computation.
2. `fit(X, y)` learns and stores **learned attributes** (e.g. `weights`, `centroids`, `labels_`, `loss_history`) and **returns `self`**.
3. `predict(X)` returns a 1-D `ndarray` of shape `(n_samples,)`.
4. Classifiers that produce probabilities also expose `predict_proba(X)`.
5. Unsupervised models: `fit(X)` with no `y`; `fit_predict(X)` for convenience.
6. Inputs: anything `np.asarray` accepts (list, ndarray, DataFrame). `X` is 2-D `(n, d)`; `y` is 1-D `(n,)`.
7. Randomness: a `random_state` argument feeding `np.random.default_rng`.

## Alternatives considered

| Option | Pros | Cons | Why not chosen |
|---|---|---|---|
| Abstract base class with `abc.ABC` | enforced by Python | more boilerplate for a small library | convention + tests is enough |
| Functional API (`w = linreg_fit(X, y)`) | simple | state is passed around manually; models aren't interchangeable | doesn't scale to NN/optimizers |
| `fit` returns `None` | — | can't chain calls | returning `self` is the standard |

## Open questions
- Should `predict` validate that `fit` was called and raise a clear error otherwise? *(Nice to have.)*
