# 🌿 Git Workflow

How professional teams work, scaled down for a one-person project.
Building the habit now pays off at every internship.

## The big picture

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
gitGraph
    commit id: "chore: project skeleton"
    branch feat/metrics
    checkout feat/metrics
    commit id: "feat(metrics): MSE"
    commit id: "feat(metrics): R²"
    commit id: "feat(metrics): F1 + balanced acc"
    checkout main
    merge feat/metrics tag: "v0.2.0"
    branch feat/linear-regression
    checkout feat/linear-regression
    commit id: "feat(linreg): gradient descent"
    commit id: "feat(linreg): normal equation"
    commit id: "docs(notebook): housing demo"
    checkout main
    merge feat/linear-regression tag: "v0.3.0"
```

- `main` is always working: tests pass, CI is green.
- Every piece of work happens on a **branch**, then merges back through a **pull request (PR)**.

## Daily loop

```bash
git switch main && git pull                   # 1. start from the latest main
git switch -c feat/linear-regression          # 2. new branch for the task

# … write code, run `uv run pytest` often …

git add src/mlscratch/linear_regression.py    # 3. stage what you changed
git commit -m "feat(linreg): implement gradient descent fit"
git push -u origin feat/linear-regression     # 4. upload the branch
```

Then on GitHub: **Compare & pull request** → read your own diff → wait for CI ✅ → **Squash and merge**.

> Reviewing your own PR feels silly, but you **will** catch bugs reading the diff on GitHub that you
> missed in the editor. It's also exactly what the club's code reviewers will see.

## Commit messages: Conventional Commits

Format: `type(scope): short summary in imperative mood`

| Type | Use for | Example |
|---|---|---|
| `feat` | new functionality | `feat(knn): add manhattan distance` |
| `fix` | bug fix | `fix(kmeans): handle empty clusters` |
| `test` | adding/changing tests | `test(tree): cover max_depth=0` |
| `docs` | docs, notebooks, reports | `docs(report): linear regression section` |
| `refactor` | restructure without behaviour change | `refactor(nn): extract activation table` |
| `perf` | speed-ups | `perf(knn): vectorise distance matrix` |
| `chore` | tooling, deps, config | `chore: bump numpy in uv.lock` |

✅ `fix(logreg): clip probabilities to avoid log(0)`
❌ `update`, `asdf`, `final final v2`

**Commit small and often.** One logical change per commit. A history of 60 clear commits
tells reviewers a story about how you think. One commit called "done" tells them nothing.

## Branch names

`feat/<thing>`, `fix/<thing>`, `docs/<thing>`, `exp/<idea>` (for experiments you might throw away).

## Tags and releases

When a milestone lands, tag it and add an entry to [CHANGELOG.md](../../CHANGELOG.md):

```bash
git tag -a v0.3.0 -m "Linear & polynomial regression"
git push --tags
```

## Undo cheatsheet

| Oops | Fix |
|---|---|
| Changed a file, want the old version back | `git restore <file>` |
| Staged something by mistake | `git restore --staged <file>` |
| Typo in last commit message (not pushed) | `git commit --amend` |
| Want to see what changed | `git diff` (unstaged) · `git diff --staged` |
| What did I do recently? | `git log --oneline --graph -15` |
| Experiment went badly, abandon branch | `git switch main && git branch -D exp/<idea>` |

## Never commit

Datasets, `.venv/`, API keys / `kaggle.json`, huge notebook outputs. `.gitignore` already
blocks most of these. Check with `git status` before every commit.
