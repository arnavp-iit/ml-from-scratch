"""Let a notebook run end-to-end before every algorithm is implemented.

    with pending("LinearRegression.fit"):
        model = LinearRegression().fit(X_train, y_train)

If the library raises NotImplementedError, a friendly banner is shown and the notebook carries on
(EDA and other sections still work). Later cells that need a result from a skipped step are skipped
too. Real bugs are NEVER hidden: any other exception, or a NameError when nothing was skipped
(i.e. a typo), is raised as usual.
"""
from __future__ import annotations

from contextlib import contextmanager

from IPython.display import Markdown, display

_skipped: list[str] = []


@contextmanager
def pending(what: str):
    try:
        yield
    except NotImplementedError:
        _skipped.append(what)
        display(Markdown(
            f"> ⏳ **Waiting for your implementation:** `{what}` still raises `NotImplementedError`.  \n"
            f"> Implement it in `src/mlscratch/`, check with `uv run pytest`, then **Restart & Run All**."))
    except NameError as e:
        if not _skipped:
            raise  # nothing was skipped earlier, so this is a genuine mistake in the notebook
        display(Markdown(
            f"> ⏳ **Skipped:** needs a result from an unfinished step (`{_skipped[0]}`). ({e})"))
