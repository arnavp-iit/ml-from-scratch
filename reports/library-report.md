# mlscratch: Implementation Report

*Author: Arnav · B.Tech Mathematics & Computing, IIT (ISM) Dhanbad*

> Fill in each section **as you finish each algorithm**. Write in your own words.
> The [algorithm docs](../docs/algorithms/) are your study notes; this report is *your* account of what *you* built,
> tried and learned. Use your own experiments and plots, not the doc figures.
> Reviewers value clear reasoning and honest discussion of what went wrong more than length.
> Export to PDF at the end (VS Code "Markdown PDF" extension, or paste into Google Docs).

## 1. Introduction
- Goal of the project, constraints (NumPy/Pandas only), overview of the library's structure and common API (`fit` / `predict`).

## 2. Common design decisions
- Data representation (shapes), vectorisation, random seeds, numerical stability tricks (clipping, log-sum-exp).
- Testing approach (unit tests in `tests/`).

## 3. Evaluation metrics
- Definitions and formulas; when to prefer balanced accuracy / F1 over accuracy.

## 4. Algorithms
For **each** algorithm use the same sub-headings:

### 4.x <Algorithm>
1. **Theory:** model, loss function, derivation of the gradient / update rule
2. **Implementation:** key design choices, complexity (time/memory), pitfalls hit
3. **Experiments:** dataset, hyperparameters tried, results table, plots
4. **Discussion:** what worked, what didn't, comparison with a reference (optional)

- 4.1 Linear & Polynomial Regression
- 4.2 Logistic Regression
- 4.3 K-Nearest Neighbours
- 4.4 K-Means Clustering
- 4.5 Decision Tree
- 4.6 Neural Network (include a gradient-check result)

## 5. Optimizers (if done)
- Momentum, RMSProp, Adam: equations, loss-curve comparison on the same network.

## 6. Bonus: Batch Normalization & Dropout (if done)

## 7. Conclusion & future work

## References
