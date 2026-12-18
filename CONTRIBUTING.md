# Contributing & Development Guide

This is a solo project, but it follows the same workflow a professional team would.

## Setup

See [docs/guides/getting-started.md](docs/guides/getting-started.md). In short: `uv sync`.

## Definition of done

A module is **done** when all of these are true:

```mermaid
%%{init: {'theme':'base','themeVariables':{'primaryColor':'#FFF9DB','primaryBorderColor':'#C9A227','primaryTextColor':'#333333','lineColor':'#666666','secondaryColor':'#FFFDF0','tertiaryColor':'#F5F5F5','fontFamily':'Helvetica, Arial, sans-serif','fontSize':'14px'}}}%%
flowchart LR
    A["📖 Read the<br/>algorithm doc"] --> B["✍️ Derive the maths<br/>on paper"]
    B --> C["💻 Implement<br/>(NumPy only)"]
    C --> D["🧪 uv run pytest<br/>module DONE"]
    D --> E["📓 Demo notebook<br/>on real data"]
    E --> F["📝 Report<br/>section"]
    F --> G["🔀 PR → CI green<br/>→ merge"]
```

- [ ] `uv run pytest tests/test_<module>.py` passes
- [ ] `uv run ruff check .` is clean
- [ ] No Python loops over samples where NumPy can vectorise
- [ ] Docstrings explain parameters, shapes and return values
- [ ] Demo notebook committed, **with outputs** so reviewers can read it without running it
- [ ] Report section written
- [ ] ROADMAP box ticked, CHANGELOG entry added

## Coding standards

| Rule | Why |
|---|---|
| Only `numpy` / `pandas` in `src/` | Project rule; CI checks it |
| `fit()` returns `self` | lets you chain `Model().fit(X, y).predict(X)` |
| Learned attributes are set in `fit()`, not `__init__` | `__init__` only stores hyperparameters ([design doc 0001](docs/design/0001-library-api.md)) |
| Accept array-likes; convert with `np.asarray(X, dtype=float)` | users pass lists or DataFrames |
| Seeded randomness: `np.random.default_rng(random_state)` | reproducible results |
| Comment the *why*, not the *what* | `# clip to avoid log(0)` beats `# clip p` |
| Write the shape next to non-obvious lines | `dW = A.T @ dZ   # (h_prev, h)` |

## Commits & branches

Conventional Commits (`feat(knn): …`, `fix(tree): …`) on feature branches, merged by PR.
Full details: [docs/guides/git-workflow.md](docs/guides/git-workflow.md).

## Changing the public API

Write a short design doc first, in [docs/design/](docs/design/), using the template there.
