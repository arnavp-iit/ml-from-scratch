# 🗺️ Roadmap

Live checklist for the project. Tick boxes as you go and commit the change: the history becomes your progress log.

## Timeline (plan, adjust as real dates are announced)

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
gantt
    title ML Library Track: winter plan
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Prep
    Setup uv · git · GitHub          :done,   s0, 2026-12-18, 1d
    Mid-evaluation study             :active, s1, 2026-12-18, 4d
    Mid evaluation online · date TBC :milestone, m1, 2026-12-21, 0d
    section Library
    Metrics + utils                  :l1, 2026-12-21, 2d
    Linear & polynomial regression   :l2, after l1, 3d
    Logistic regression              :l3, after l2, 2d
    KNN                              :l4, after l3, 2d
    K-Means                          :l5, after l4, 2d
    Decision tree                    :l6, after l5, 3d
    Neural network                   :l7, after l6, 6d
    Optimizers                       :l8, after l7, 2d
    Bonus BatchNorm + Dropout        :l9, after l8, 3d
    section Write-up
    Notebooks (alongside each algo)  :w1, 2026-12-23, 20d
    Library report polish            :w2, after l8, 3d
    section Evaluation
    End evaluation on campus (TBC)   :milestone, m2, 2027-01-15, 0d
```

## Milestones

### v0.1: Skeleton ✅
- [x] Repository structure, uv project, CI, docs, tests

### v0.2: Foundations
- [ ] `metrics.py`: MSE, R², accuracy, confusion matrix, balanced accuracy, F1
- [ ] `utils.py`: train/test split, StandardScaler, polynomial features, one-hot

### v0.3: Regression
- [ ] `LinearRegression`: gradient descent
- [ ] `LinearRegression`: normal equation + ridge
- [ ] `PolynomialRegression`
- [ ] Notebook `01_linear_regression__california_housing.ipynb`
- [ ] Report §4.1

### v0.4: Classification
- [ ] `LogisticRegression`
- [ ] Notebook `02_logistic_regression__breast_cancer.ipynb` · Report §4.2

### v0.5: Distance-based
- [ ] `pairwise_distances` (vectorised) · `KNNClassifier` · `KNNRegressor`
- [ ] `KMeans` with k-means++
- [ ] Notebooks 03, 04 · Report §4.3, §4.4

### v0.6: Trees
- [ ] `gini`, `entropy`, `DecisionTreeClassifier`
- [ ] Notebook 05 · Report §4.5

### v0.7: Neural network
- [ ] Forward/backward for any `layer_sizes`
- [ ] Binary, multiclass and regression tasks
- [ ] Gradient check notebook
- [ ] Notebook 06 (MNIST) · Report §4.6

### v0.8: Optimizers *(optional in the brief)*
- [ ] SGD, Momentum, RMSProp, Adam · Report §5

### v0.9: Bonus
- [ ] Dropout · Batch Normalization · Report §6

### v1.0: Submission
- [ ] All tests green, CI green
- [ ] Remove the temporary `F401` lint exception in `pyproject.toml`, then fix any unused imports
- [ ] Reports exported to PDF
- [ ] README status table updated
- [ ] Tag `v1.0.0`

### 🏆 Kaggle
- [ ] Competition details filled in `competitions/kaggle/README.md`
- [ ] EDA → baseline → iterate (log every experiment)
- [ ] Final report
