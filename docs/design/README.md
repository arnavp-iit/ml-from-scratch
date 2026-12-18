# Design Docs

Engineering teams (Google famously) write a short **design doc** before building anything non-trivial.
It forces clear thinking, records *why* a decision was made, and is great evidence in a code review.

| # | Title | Status |
|---|---|---|
| [0001](0001-library-api.md) | Library API: the estimator contract | Accepted |

Copy [`0000-template.md`](0000-template.md) to start a new one. Ideas for future docs:

- 0002: How the neural network stores layers (lists vs Layer objects)
- 0003: Optimizer interface and in-place updates
- 0004: Dropout/BatchNorm integration (train vs eval mode)
