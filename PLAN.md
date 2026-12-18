# 🗓️ Arnav's Winter Plan: 18 Dec → 8 Jan ✈️

**Goal:** fly back to college on **Fri 8 Jan** with the library built, tested, explained, and published on
**GitHub + Kaggle**, ready for the club's code review.

> How to use this file: tick boxes by changing `- [ ]` to `- [x]`, then commit
> (`git commit -am "docs(plan): day 5 done"`). The commit history becomes your progress diary.

---

## 📌 Ground rules

- [ ] I write every line in `src/` myself. Docs and Dad explain; **I implement**.
- [ ] Before coding an algorithm, I derive its maths **on paper** and explain it out loud.
- [ ] I commit at least once a day, with a proper message (`feat(knn): …`).
- [ ] If stuck for more than 30 minutes, I ask, or switch to another branch of the [learning path](docs/README.md).
- [ ] Phone away during build sessions.

## ⏰ Daily rhythm

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    A["🌅 Morning · 1 h<br/>TEACH with Dad<br/>whiteboard the maths"] --> B["☀️ Late morning + afternoon · 3–4 h<br/>BUILD<br/>code until tests pass"]
    B --> C["🌇 Evening · 30 min<br/>EXPLAIN BACK<br/>teach it to Dad"]
    C --> D["🌙 Night · 10 min<br/>COMMIT + tick boxes"]
```

**Explain-back rule (Feynman technique):** if I can't explain it simply to Dad without notes, I don't understand it
yet. Dad asks the ✅ *Self-check* questions at the bottom of each algorithm doc.

---

## Phase 0: Setup & mid-evaluation (Fri 18 – Sun 20 Dec)

### Fri 18 Dec · Day 0: Get set up
- [ ] Install **Git**, **uv**, **VS Code** on my laptop ([guide](docs/guides/getting-started.md))
- [ ] `git config --global user.name "Arnav"` and `user.email "370582232+arnavp-iit@users.noreply.github.com"`
- [ ] `git clone https://github.com/arnavp-iit/ml-from-scratch.git` → `cd ml-from-scratch` → `uv sync`
- [ ] `uv run pytest` shows the progress table (1/48)
- [ ] VS Code: select the `.venv` interpreter; install the Python, Jupyter, Ruff and Mermaid extensions
- [ ] Read the [README](README.md), [docs home](docs/README.md) and [project brief](docs/project-brief.md)
- [ ] Get the **mid-evaluation topics PDF** and the exact date from the club

### Sat 19 Dec · Day 1: Accounts & foundations
**Kaggle account**
- [ ] Sign up at [kaggle.com](https://www.kaggle.com) with **my** email; username close to `arnavp-iit`
- [ ] Verify my phone number (needed to enable internet in notebooks and to submit to competitions)
- [ ] Profile: photo, "B.Tech Mathematics & Computing, IIT (ISM) Dhanbad", link to my GitHub
- [ ] Settings → API → **Create New Token** → save `kaggle.json` to `C:\Users\<me>\.kaggle\` (never commit it!)
- [ ] `uv tool install kaggle` → `kaggle datasets list -s housing` works

**GitHub profile**
- [ ] Profile photo, name, bio, "IIT (ISM) Dhanbad"
- [ ] Pin `ml-from-scratch` on my profile
- [ ] (Optional) profile README: create a public repo named `arnavp-iit` with a short intro

**👨‍🏫 Teach:** [Math for ML](docs/foundations/math-for-ml.md), sections 1–4 (shapes, derivatives, chain rule, gradient descent)
- [ ] On paper: derive the gradient of $(w-3)^2$ and simulate 3 GD steps with α = 0.1
- [ ] Explain why α = 1.05 diverges (Proof 2)
- [ ] NumPy warm-up in `uv run python`: broadcasting, `X.T @ e`, `axis=0` vs `axis=1`

### Sun 20 Dec · Day 2: Mid-eval revision + first code
- [ ] Work through the [mid-evaluation study guide](docs/guides/study-guide-mid-evaluation.md) against the club's PDF
- [ ] **👨‍🏫 Teach:** [Metrics](docs/algorithms/00-metrics.md): confusion matrix, the "lazy doctor"
- [ ] Create branch `feat/metrics`; implement `mean_squared_error`, `r2_score`, `accuracy_score`
- [ ] Commit + push

> 📍 **Mid evaluation (3rd week of Dec, online):** on that day skip the build tasks and focus on the evaluation.
> Shift the rest of the plan by one day.
> - [ ] Mid evaluation done · date: ________ · notes on what they asked: ________________

---

## Phase 1: Foundations & regression (Mon 21 – Fri 25 Dec)

### Mon 21 Dec · Day 3: Finish metrics + utils
- [ ] `confusion_matrix`, `balanced_accuracy_score`, `f1_score` → `uv run pytest tests/test_metrics.py` **10/10**
- [ ] Open a PR `feat/metrics` → main, read my own diff, CI green, merge ✅
- [ ] **👨‍🏫 Teach:** train/test split, data leakage, standardisation (math doc §4–5)
- [ ] `utils.py`: `train_test_split`, `StandardScaler`, `polynomial_features`, `one_hot` → **6/6**
- [ ] Explain back: *"Why fit the scaler on train only?"*

### Tue 22 Dec · Day 4: Linear regression (gradient descent)
- [ ] **👨‍🏫 Teach:** [Linear regression](docs/algorithms/01-linear-regression.md) §1–3: derive ∇w and ∂b on the whiteboard
- [ ] Implement `_fit_gradient_descent` + `predict`
- [ ] Tests `test_recovers_true_weights[gd]` and `test_loss_decreases` pass
- [ ] Explain back: *"What does Xᵀe mean, in words?"*

### Wed 23 Dec · Day 5: Normal equation, polynomial, ridge + first notebook
- [ ] **👨‍🏫 Teach:** normal equation derivation + the convexity proof (§4)
- [ ] Implement `_fit_normal_equation` (with ridge), `PolynomialRegression` → **5/5**
- [ ] Notebook `01_linear_regression.ipynb` on California Housing: loss curves for 4 learning rates, GD vs normal equation, degree vs overfitting
- [ ] Draft report §4.1 in [`reports/library-report.md`](reports/library-report.md)

### Thu 24 Dec · Day 6: Logistic regression
- [ ] **👨‍🏫 Teach:** [Logistic regression](docs/algorithms/02-logistic-regression.md): sigmoid derivative proof, why the gradient is `Xᵀ(p − y)/n`
- [ ] Implement `sigmoid`, `fit`, `predict_proba`, `predict` → **4/4**
- [ ] Explain back: *"Why cross-entropy and not MSE?"*

### Fri 25 Dec · Day 7 🎄: Light day: notebook + first Kaggle publication
- [ ] Notebook `02_logistic_regression.ipynb` (Breast Cancer): decision boundary, threshold vs precision/recall
- [ ] **Kaggle:** publish notebook 01 as a public Kaggle Notebook (see [Publishing on Kaggle](#-publishing-on-kaggle))
- [ ] Tag the release: `git tag -a v0.3.0 -m "Regression"` → `git push --tags`; add a CHANGELOG entry

---

## Phase 2: Distance-based models & trees (Sat 26 – Wed 30 Dec)

### Sat 26 Dec · Day 8: KNN
- [ ] **👨‍🏫 Teach:** [KNN](docs/algorithms/03-knn.md): the ‖a‖² + ‖b‖² − 2a·b trick, the curse of dimensionality
- [ ] `pairwise_distances` (vectorised!), `KNNClassifier`, `KNNRegressor` → **4/4**
- [ ] Time loop vs vectorised distances and note the speed-up for the report

### Sun 27 Dec · Day 9: K-Means + weekly review
- [ ] **👨‍🏫 Teach:** [K-Means](docs/algorithms/04-kmeans.md): why the mean is optimal, the convergence proof, k-means++
- [ ] Implement `KMeans` with both inits and empty-cluster handling → **4/4**
- [ ] **🔁 Weekly review with Dad:** re-derive linear and logistic gradients from memory; answer 5 random self-check questions

### Mon 28 Dec · Day 10: Notebooks + Kaggle
- [ ] Notebook `03_knn.ipynb`: accuracy vs k, scaled vs unscaled
- [ ] Notebook `04_kmeans.ipynb`: iterations plot, elbow, random vs k-means++ (100 seeds)
- [ ] Report §4.3, §4.4
- [ ] **Kaggle:** publish notebooks 02–04

### Tue 29 Dec · Day 11: Decision tree (part 1)
- [ ] **👨‍🏫 Teach:** [Decision tree](docs/algorithms/05-decision-tree.md): Gini vs entropy, the information-gain worked example *by hand*
- [ ] `gini`, `entropy`, `_best_split`
- [ ] Explain back: *"Why weight child impurity by size?"*

### Wed 30 Dec · Day 12: Decision tree (part 2)
- [ ] `_grow` (recursion), `predict`, `depth` → **5/5**
- [ ] Notebook `05_decision_tree.ipynb` (Titanic): depth vs train/test accuracy, printed rules
- [ ] Report §4.5 · tag `v0.6.0`

---

## Phase 3: Neural network & optimizers (Thu 31 Dec – Tue 5 Jan)

### Thu 31 Dec · Day 13 🎆: Backprop on paper (no coding)
- [ ] **👨‍🏫 Teach:** [Neural network](docs/algorithms/06-neural-network.md) §1–5
- [ ] By hand: forward + backward pass for a [2, 2, 1] network with actual numbers
- [ ] Prove `softmax + cross-entropy → p − y` without looking
- [ ] Count the parameters of [784, 128, 64, 10]

### Fri 1 Jan · Day 14: 🎉 Rest / buffer
- [ ] Catch up on anything unticked above (or take the day off!)

### Sat 2 Jan · Day 15: NN forward pass
- [ ] Activations + derivatives, `_init_params` (He/Xavier), `_forward`, `_prepare_targets`
- [ ] `test_dynamic_architecture_shapes` passes

### Sun 3 Jan · Day 16: NN backward pass + gradient check
- [ ] `_backward`, `_loss`, `fit` (with SGD for now)
- [ ] Gradient-check notebook: relative error < 1e-7 ✅
- [ ] **🔁 Weekly review:** Dad picks any algorithm, and I whiteboard it in 5 minutes

### Mon 4 Jan · Day 17: NN on real data
- [ ] All NN tests pass (XOR, multiclass, regression) → **5/5**
- [ ] Notebook `06_neural_network.ipynb`: MNIST, depth/width experiments
- [ ] Report §4.6

### Tue 5 Jan · Day 18: Optimizers
- [ ] **👨‍🏫 Teach:** [Optimizers](docs/algorithms/07-optimizers.md): momentum as a ball, Adam's bias-correction proof
- [ ] `SGD`, `Momentum`, `RMSProp`, `Adam` → **5/5** 🎯 **48/48 total!**
- [ ] Compare optimizers on MNIST in notebook 06 · Report §5 · tag `v0.8.0`

---

## Phase 4: Polish & departure (Wed 6 – Fri 8 Jan)

### Wed 6 Jan · Day 19: Mock code review 🎤
Dad plays the club reviewer for 45 minutes:
- [ ] Open any file → explain any line he points at
- [ ] Live change: add L2 regularisation to `LogisticRegression` (or entropy → Gini, or a new activation)
- [ ] Derive one gradient on the whiteboard with no notes
- [ ] "What would you do differently?" → note the answers for the report's conclusion
- [ ] Fix whatever the mock review exposed

### Thu 7 Jan · Day 20: Release v1.0 + pre-flight checklist
- [ ] Remove the temporary `F401` lint exception in `pyproject.toml`; `uv run ruff check .` clean
- [ ] All notebooks: Restart & Run All, outputs saved, committed
- [ ] Report: re-read, export to PDF
- [ ] README: tick the status table; ROADMAP boxes updated
- [ ] `git tag -a v1.0.0 -m "Library complete"` → `git push --tags`
- [ ] **Kaggle:** notebooks 05–06 published; `mlscratch` uploaded as a Kaggle Dataset
- [ ] Everything pushed: `git status` is clean, and GitHub shows the latest commit with CI ✅
- [ ] Laptop: charger, `kaggle.json` in place, repo cloned and `uv sync` works **offline-ready**

### Fri 8 Jan · Day 21 ✈️: Fly back
- [ ] Safe travels! On campus: watch for the end-evaluation date and the Kaggle competition announcement

---

## 🏆 Publishing on Kaggle

Kaggle doesn't host code repositories. Instead you publish **notebooks** (Kaggle's portfolio format) and **datasets**.

### A. Upload the library as a Kaggle Dataset (once, then update)
- [ ] Kaggle → **Datasets → New Dataset** → upload the `src/mlscratch/` folder → title "mlscratch: ML from scratch (NumPy)"
- [ ] Description: one paragraph + link to the GitHub repo
- [ ] Each later update: **New Version** with a note ("v0.6: decision tree")

### B. Publish each demo notebook
- [ ] **Code → New Notebook** → **Add Input**: the dataset you need (e.g. *California Housing*) **and** your `mlscratch` dataset
- [ ] First cell:
  ```python
  import sys; sys.path.append("/kaggle/input/<your-dataset-name>")  # the folder that CONTAINS mlscratch/
  from mlscratch.linear_regression import LinearRegression
  ```
  *(Alternative once the repo is public: turn on Internet, then `!pip install git+https://github.com/arnavp-iit/ml-from-scratch.git`.)*
- [ ] Paste the notebook content, **Save Version → Save & Run All**, set to **Public**
- [ ] Title format: *"Linear Regression from Scratch (NumPy only)"* · tags: `numpy`, `regression`, `beginner`, `tutorial`
- [ ] Put the GitHub link at the top of every notebook

| # | Notebook | Kaggle dataset to attach | Published |
|---|---|---|---|
| 01 | Linear & polynomial regression | California Housing Prices | ⬜ |
| 02 | Logistic regression | Breast Cancer Wisconsin (Diagnostic) | ⬜ |
| 03 | KNN | Iris / Wine Quality | ⬜ |
| 04 | K-Means | Mall Customer Segmentation | ⬜ |
| 05 | Decision tree | Titanic (competition data) | ⬜ |
| 06 | Neural network | Digit Recognizer (MNIST) | ⬜ |

### C. Practise for the club's competition
- [ ] Join **Titanic: Machine Learning from Disaster** and submit predictions from *my own* decision tree
- [ ] Join **Digit Recognizer** and submit from *my own* neural network
- [ ] Log both in [`competitions/kaggle/experiment_log.md`](competitions/kaggle/experiment_log.md): a dress rehearsal for the real one

---

## 📊 Progress tracker

| Module | Tests | Notebook | Report | Kaggle |
|---|---|---|---|---|
| metrics | ⬜ 10/10 | — | ⬜ | — |
| utils | ⬜ 6/6 | — | — | — |
| linear regression | ⬜ 5/5 | ⬜ | ⬜ | ⬜ |
| logistic regression | ⬜ 4/4 | ⬜ | ⬜ | ⬜ |
| KNN | ⬜ 4/4 | ⬜ | ⬜ | ⬜ |
| K-Means | ⬜ 4/4 | ⬜ | ⬜ | ⬜ |
| decision tree | ⬜ 5/5 | ⬜ | ⬜ | ⬜ |
| neural network | ⬜ 5/5 | ⬜ | ⬜ | ⬜ |
| optimizers | ⬜ 5/5 | (in 06) | ⬜ | — |

> Tables can't hold real checkboxes. Replace ⬜ with ✅ as you finish each item.

## 📝 Notes & questions for Dad

-
-
