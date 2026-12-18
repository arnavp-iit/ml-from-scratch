# 🛠️ Getting Started

From a fresh laptop to running tests in about 15 minutes.

## 1. Install the tools

| Tool | What it does | Install |
|---|---|---|
| **Git** | Version control: saves snapshots of your code | https://git-scm.com/downloads |
| **uv** | Installs Python, manages packages and virtual environments | see below |
| **VS Code** | Editor | https://code.visualstudio.com |

Install **uv**:

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close and reopen the terminal, then check: `uv --version`.

Useful VS Code extensions: **Python**, **Jupyter**, **Ruff**, **Markdown Preview Mermaid Support**, **GitLens**.

## 2. Get the code

```bash
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"    # same email as your GitHub account

git clone https://github.com/arnavp-iit/ml-from-scratch.git
cd ml-from-scratch
uv sync
```

That's it. `uv sync` read `pyproject.toml` and `uv.lock`, downloaded Python 3.12 if needed,
created `.venv/`, and installed everything.

## 3. What is uv actually doing?

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    pv[".python-version<br/><i>which Python</i>"] --> sync
    pp["pyproject.toml<br/><i>what you asked for</i><br/>numpy>=2.0"] --> sync
    lock["uv.lock<br/><i>exact versions resolved</i><br/>numpy==2.3.x"] --> sync
    sync(["uv sync"]) --> venv[".venv/<br/>Python + packages<br/>+ mlscratch (editable)"]
    venv --> run(["uv run pytest<br/>uv run jupyter lab"])
```

| File | Who edits it | Committed to git? | Analogy |
|---|---|---|---|
| `pyproject.toml` | **you** (via `uv add`) | ✅ | The shopping list: "some milk" |
| `uv.lock` | **uv** (never by hand) | ✅ | The receipt: "Amul Gold 500 ml, batch #4471" |
| `.python-version` | you | ✅ | Which kitchen to cook in |
| `.venv/` | uv | ❌ (rebuilt any time) | The kitchen itself |

The lockfile is why "works on my machine" problems disappear. Your laptop, the CI server and a
reviewer's laptop all get **identical** versions.

## 4. Everyday commands

| I want to… | Command |
|---|---|
| Run all tests (+ progress table) | `uv run pytest` |
| Run one test file, verbose | `uv run pytest tests/test_metrics.py -v` |
| Run tests whose name matches | `uv run pytest -k xor` |
| Stop at first failure, show locals | `uv run pytest -x -l` |
| Lint (find style issues and bugs) | `uv run ruff check .` |
| Auto-fix + format | `uv run ruff check --fix . && uv run ruff format .` |
| Open notebooks | `uv run jupyter lab` |
| Quick Python shell with the library | `uv run python` |
| Add a library dependency | `uv add <pkg>` *(only NumPy/Pandas allowed in `src/`!)* |
| Add a dev tool | `uv add --dev <pkg>` |
| Add a notebook-only package | `uv add --group notebooks <pkg>` |
| Upgrade everything in the lockfile | `uv lock --upgrade && uv sync` |
| Nuke and rebuild the environment | delete `.venv/`, then `uv sync` |

> **Why `uv run`?** It runs the command *inside* `.venv` without you needing to "activate" anything.
> You can still activate it if you like: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`.

## 5. Your first green test

1. Open `src/mlscratch/metrics.py`. `mean_absolute_error` is a worked example.
2. Run `uv run pytest tests/test_metrics.py`. 1 passes, the rest say **"not implemented yet"**.
3. Implement `mean_squared_error`. Re-run. Watch the progress bar move. 🎉
4. Commit (see [git workflow](git-workflow.md)).

## 6. Using VS Code with the environment

`Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.venv`.
Then the Testing panel (flask icon) shows every test with a ▶ button, and notebooks pick the right kernel.

## 7. Google Colab / Kaggle (when you need a GPU or the competition data)

```python
!pip install git+https://github.com/arnavp-iit/ml-from-scratch.git
from mlscratch.linear_regression import LinearRegression
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uv: command not found` | Reopen terminal; check uv's install folder is on PATH |
| `ModuleNotFoundError: mlscratch` | You ran plain `python`. Use `uv run python` or select `.venv` in VS Code |
| Notebook can't import `mlscratch` | Kernel isn't `.venv`. Top-right of notebook → select kernel |
| Tests pass locally, fail on GitHub | You forgot to commit a file, or `uv.lock` is stale: run `uv lock` and commit |
