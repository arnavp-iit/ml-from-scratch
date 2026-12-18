"""Data understanding and data *contracts*.

`data_card` describes a DataFrame at a glance. The `expect_*` functions are validation
checks that **stop the notebook** with a clear message when the data isn't what we assumed.
Silent bad data is the #1 cause of wrong ML results.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


class DataContractError(AssertionError):
    """Raised when the data breaks an assumption the analysis depends on."""


def data_card(df: pd.DataFrame, target: str | None = None) -> pd.DataFrame:
    """One row per column: type, missing, unique values, range and an example value.

    Shows a one-line summary first, then returns the table (so it renders nicely in Jupyter).
    """
    n = len(df)
    mem = df.memory_usage(deep=True).sum() / 1e6
    dups = int(df.duplicated().sum())
    print(f"{n:,} rows × {df.shape[1]} columns · {mem:.2f} MB · {dups} duplicate rows"
          + (f" · target = '{target}'" if target else ""))
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        rows.append({
            "column": col + (" 🎯" if col == target else ""),
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing %": round(100 * s.isna().mean(), 1),
            "unique": int(s.nunique()),
            "min": s.min() if numeric else "",
            "median": s.median() if numeric else "",
            "max": s.max() if numeric else "",
            "example": s.dropna().iloc[0] if s.notna().any() else None,
        })
    return pd.DataFrame(rows).set_index("column")


def _fail(msg: str) -> None:
    raise DataContractError("❌ Data contract broken: " + msg)


def expect_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        _fail(f"missing columns {missing}")
    print(f"✅ all {len(list(columns))} expected columns present")


def expect_rows(df: pd.DataFrame, minimum: int) -> None:
    if len(df) < minimum:
        _fail(f"expected at least {minimum} rows, got {len(df)}")
    print(f"✅ {len(df):,} rows (≥ {minimum:,})")


def expect_no_missing(df: pd.DataFrame, columns: Iterable[str] | None = None) -> None:
    cols = list(columns) if columns is not None else list(df.columns)
    bad = {c: int(df[c].isna().sum()) for c in cols if df[c].isna().any()}
    if bad:
        _fail(f"missing values in {bad}")
    print(f"✅ no missing values in {len(cols)} columns")


def expect_unique(df: pd.DataFrame, column: str) -> None:
    d = int(df[column].duplicated().sum())
    if d:
        _fail(f"'{column}' should be unique but has {d} duplicates")
    print(f"✅ '{column}' is unique")


def expect_between(df: pd.DataFrame, column: str, low: float, high: float) -> None:
    s = df[column].dropna()
    out = int(((s < low) | (s > high)).sum())
    if out:
        _fail(f"{out} values of '{column}' outside [{low}, {high}] (min {s.min()}, max {s.max()})")
    print(f"✅ '{column}' within [{low}, {high}]")


def expect_values(df: pd.DataFrame, column: str, allowed: Iterable) -> None:
    allowed = set(allowed)
    extra = set(df[column].dropna().unique()) - allowed
    if extra:
        _fail(f"unexpected values in '{column}': {sorted(map(str, extra))}")
    print(f"✅ '{column}' only contains {sorted(map(str, allowed))}")


def expect_disjoint(train_idx: Iterable, test_idx: Iterable) -> None:
    """Leakage check: no sample may be in both train and test."""
    overlap = set(np.asarray(train_idx).tolist()) & set(np.asarray(test_idx).tolist())
    if overlap:
        _fail(f"{len(overlap)} samples appear in BOTH train and test (data leakage)")
    print("✅ train and test sets are disjoint (no leakage)")


def expect_finite(X, name: str = "X") -> None:
    X = np.asarray(X, dtype=float)
    bad = int((~np.isfinite(X)).sum())
    if bad:
        _fail(f"{name} contains {bad} NaN/inf values; clean or impute before modelling")
    print(f"✅ {name} {X.shape} is all finite")
