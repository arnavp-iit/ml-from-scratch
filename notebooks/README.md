# 📓 Notebooks

Each notebook takes one algorithm from **raw data → validated data → EDA → maths → model → experiments → error
analysis → conclusions**, using *our own* `mlscratch` implementation.

```bash
uv run jupyter lab        # then open notebooks/ and run top to bottom
```

## The series

| # | Notebook | Dataset | Story |
|---|---|---|---|
| 00 | [Start here](00_start_here.ipynb) | — | Environment check, how the notebooks work, library progress |
| 01 | [Linear & polynomial regression](01_linear_regression__california_housing.ipynb) | California Housing | Predict neighbourhood house prices; GD vs normal equation; learning rates; over-fitting & ridge |
| 02 | [Logistic regression](02_logistic_regression__breast_cancer.ipynb) | Breast Cancer Wisconsin | Malignant or benign? Probabilities, thresholds, and the cost of a missed diagnosis |
| 03 | [K-nearest neighbours](03_knn__wine.ipynb) | UCI Wine | Identify the grape cultivar; why scaling makes or breaks distance |
| 04 | [K-Means clustering](04_kmeans__penguins.ipynb) | Palmer Penguins | Rediscover species without labels; elbow, k-means++ |
| 05 | [Decision tree](05_decision_tree__titanic.ipynb) | Titanic | Who survived? Readable rules, depth vs over-fitting |
| 06 | [Neural network](06_neural_network__mnist.ipynb) | MNIST digits | Read handwriting; gradient check; architectures |
| 07 | [Optimizers](07_optimizers__showdown.ipynb) | synthetic + MNIST | SGD vs Momentum vs RMSProp vs Adam, head to head |
| 08 | [Capstone benchmark](08_capstone__benchmark.ipynb) | all | Every model on common ground; which to use when |

The Kaggle copies live in [`../competitions/kaggle/notebooks/`](../competitions/kaggle/notebooks/).

## Anatomy of every notebook

| § | Section | Why |
|---|---|---|
| Header | goal, dataset, algorithm, theory links, *what you'll learn* | a reader knows in 10 seconds what this is |
| 0 | Setup | imports, style, seed |
| 1 | The data + **data card** | first look: types, missing values, ranges |
| 2 | **Data contract** | assumptions written as checks that *stop* the notebook if broken |
| 3 | **Question-driven EDA** | 🎯 a question → 📊 a chart → 💡 an insight, repeated |
| 4 | Feature engineering / cleaning | every decision justified |
| 5 | **The maths in one page** + 🧑‍🏫 a step worked by hand | theory you can check with a calculator |
| 6 | Leakage-safe split & preprocessing | split first, fit transforms on train only |
| 7 | **Baseline** | the dumb model to beat |
| 8 | Our model | trained with `mlscratch` |
| 9–10 | **Experiments** | one change at a time, plotted |
| 11 | **Error analysis** | where and why it fails |
| 12 | ✍️ Conclusions, 🧑‍🏫 self-check, 🚀 extensions | *your* words, for the report |

### Callouts

> 🎯 **Question** · 💡 **Insight** · ⚠️ **Pitfall** · 🧮 **Math** · ✍️ **Your turn** (write your own interpretation) ·
> 🧑‍🏫 **We do** (with a mentor) · 🚀 **You do** (extensions)

### Before your algorithm exists

Library calls are wrapped like this:

```python
with pending("LinearRegression.fit"):
    model = LinearRegression().fit(X_train, y_train)
```

Until you implement it, the cell shows **⏳ Waiting for your implementation** and the notebook carries on, so EDA
works from day one. Implement → `uv run pytest` → **Restart & Run All** → the section comes alive.

### Rules of the house
- Only **NumPy, Pandas, Matplotlib/Seaborn** in notebooks. Models come from `mlscratch`, never scikit-learn.
- Every chart has a headline **and** a takeaway (`style.title(ax, "What", "So what")`).
- Every number quoted in an insight must come from an output above it.
- Figures for the report are saved automatically to `reports/figures/NN_*.png`.
- **Restart & Run All** before committing, and commit *with* outputs so reviewers can read results on GitHub.

## Helpers: `nbutils/`

| Module | What |
|---|---|
| `data` | dataset loaders; downloads once into `data/` (git-ignored) |
| `checks` | `data_card(df)` and `expect_*` data-contract checks |
| `style` | house plotting style, `title()`, `save()` |
| `guard` | `pending()` |
