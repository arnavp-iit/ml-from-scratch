# 📓 Notebooks

One demo notebook per algorithm: the "show, don't tell" part of the project.
Start each one by copying [`00_template.ipynb`](00_template.ipynb).

```bash
uv run jupyter lab
```

The library is installed into `.venv` by `uv sync`, so `from mlscratch... import ...` just works.
No `sys.path` hacks needed.

| Notebook | Suggested dataset | Must show |
|---|---|---|
| `01_linear_regression.ipynb` | California Housing | loss curves for several α · GD vs normal equation · degree vs overfitting · ridge |
| `02_logistic_regression.ipynb` | Breast Cancer Wisconsin | decision boundary (2 features) · threshold vs precision/recall |
| `03_knn.ipynb` | Iris / Wine | accuracy vs k · scaled vs unscaled · vectorised speed-up |
| `04_kmeans.ipynb` | synthetic blobs · Mall Customers | iterations plot · elbow · random vs k-means++ |
| `05_decision_tree.ipynb` | Titanic | depth vs train/test accuracy · Gini vs entropy · printed rules |
| `06_neural_network.ipynb` | MNIST digits | **gradient check** · architectures · optimizers compared |

Datasets: Kaggle and the UCI ML Repository. Save CSVs to a local `data/` folder. It's git-ignored, so datasets never get committed.

## Notebook hygiene

- Restart & Run All before committing, so outputs appear in order and nothing depends on hidden state.
- Keep outputs (plots!) in the committed file. Reviewers read notebooks on GitHub without running them.
- Set seeds (`random_state=42`) so results are reproducible.
- Markdown cells should explain *why*, not just label code.
- Plotting libraries are allowed. scikit-learn may be used **only to compare** against your implementation (confirm with the club).
