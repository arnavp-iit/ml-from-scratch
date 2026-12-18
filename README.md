<div align="center">

# 🧠 mlscratch

**Classic machine learning algorithms built from first principles, with nothing but NumPy.**

[![CI](https://github.com/arnavp-iit/ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavp-iit/ml-from-scratch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)
![NumPy only](https://img.shields.io/badge/ML%20libraries-none%20(NumPy%20only)-013243?logo=numpy)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[Getting started](docs/guides/getting-started.md) ·
[Learn the algorithms](docs/README.md) ·
[Winter plan](PLAN.md) ·
[Roadmap](ROADMAP.md) ·
[Contributing](CONTRIBUTING.md)

</div>

---

## Why this exists

Calling `sklearn.fit()` teaches you an API. Writing `fit()` yourself teaches you **machine learning**.

This repository is my implementation of six core ML algorithms, their evaluation metrics, and modern
optimizers, written from scratch for the *Build Your Own ML Library* track at IIT (ISM) Dhanbad
([full brief](docs/project-brief.md)). Every algorithm comes with:

- 📐 **the maths:** derivations and proofs, in [`docs/algorithms/`](docs/algorithms/)
- 🧪 **tests** that pin down correct behaviour, in [`tests/`](tests/)
- 📓 **a demo notebook** on a real dataset, in [`notebooks/`](notebooks/)
- 📝 **a write-up** of experiments and design decisions, in [`reports/`](reports/)

## What's inside

| Algorithm | Type | Module | Learn it |
|---|---|---|---|
| Linear & Polynomial Regression | Supervised · regression | `linear_regression.py` | [📖](docs/algorithms/01-linear-regression.md) |
| Logistic Regression | Supervised · classification | `logistic_regression.py` | [📖](docs/algorithms/02-logistic-regression.md) |
| K-Nearest Neighbours | Supervised · both | `knn.py` | [📖](docs/algorithms/03-knn.md) |
| K-Means Clustering | Unsupervised | `kmeans.py` | [📖](docs/algorithms/04-kmeans.md) |
| Decision Tree | Supervised · classification | `decision_tree.py` | [📖](docs/algorithms/05-decision-tree.md) |
| Neural Network (any depth) | Supervised · both | `neural_network.py` | [📖](docs/algorithms/06-neural-network.md) |
| SGD · Momentum · RMSProp · Adam | Optimizers | `optimizers.py` | [📖](docs/algorithms/07-optimizers.md) |
| MAE · MSE · R² · Accuracy · Balanced Acc · F1 | Metrics | `metrics.py` | [📖](docs/algorithms/00-metrics.md) |

## Architecture

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart TB
    subgraph use["🧪 Usage layer"]
        nb["notebooks/<br/>demos & experiments"]
        kg["competitions/kaggle/<br/>competition code"]
    end
    subgraph models["🧠 Model layer: fit(X, y) · predict(X)"]
        lin["LinearRegression<br/>PolynomialRegression"]
        log["LogisticRegression"]
        knn["KNNClassifier<br/>KNNRegressor"]
        km["KMeans"]
        dt["DecisionTree<br/>Classifier"]
        nn["NeuralNetwork"]
    end
    subgraph core["🧱 Foundation layer"]
        utils["utils<br/>split · scale · features"]
        metrics["metrics<br/>MAE · R² · F1 …"]
        optim["optimizers<br/>SGD · Momentum · Adam"]
    end
    nb ~~~ lin
    kg ~~~ nn
    lin ~~~ utils
    nn ~~~ optim
    use == uses ==> models
    models == built on ==> core
```

Every model follows one contract, described in [design doc 0001](docs/design/0001-library-api.md):

```python
model = Model(**hyperparameters)   # configure
model.fit(X_train, y_train)        # learn (returns self, so calls can chain)
y_hat = model.predict(X_test)      # use
```

## Quick start

You need [uv](https://docs.astral.sh/uv/) (it installs the right Python for you).

```bash
git clone https://github.com/arnavp-iit/ml-from-scratch.git
cd ml-from-scratch
uv sync              # creates .venv and installs exact versions from uv.lock
uv run pytest        # run the test suite + see the progress table
uv run jupyter lab   # open the notebooks
```

```python
from mlscratch.linear_regression import LinearRegression
from mlscratch.metrics import r2_score

model = LinearRegression(learning_rate=0.05, n_iters=2000).fit(X_train, y_train)
print(f"R² = {r2_score(y_test, model.predict(X_test)):.3f}")
```

## Repository layout

```text
ml-from-scratch/
├── src/mlscratch/          # the library (NumPy + Pandas only)
├── tests/                  # pytest suite: one file per module
├── notebooks/              # demos on real datasets
├── docs/
│   ├── guides/             # getting started, git workflow, study guide
│   ├── foundations/        # the maths every algorithm needs
│   ├── algorithms/         # one deep-dive per algorithm (theory, proofs, pictures)
│   ├── design/             # design docs: why the code is shaped the way it is
│   └── assets/figures/     # images used by the docs
├── competitions/kaggle/    # competition notebooks + experiment log
├── reports/                # the two written deliverables
├── .github/                # CI pipeline, issue & PR templates
├── pyproject.toml          # project metadata + dependencies (managed by uv)
└── uv.lock                 # exact pinned versions, for reproducible installs
```

## Project rules

1. **No ML libraries** in `src/`. Only NumPy and Pandas. CI enforces this automatically.
2. **Vectorise.** No Python loops over samples where NumPy can do it.
3. **Every feature ships with a test.** `uv run pytest` must pass before merging.
4. **Explain, don't just code.** Each algorithm gets a doc section and report section.

## Status

See [ROADMAP.md](ROADMAP.md) for the live checklist and timeline, and run `uv run pytest` for the progress bar.

## License

[MIT](LICENSE) © 2026 Arnav
