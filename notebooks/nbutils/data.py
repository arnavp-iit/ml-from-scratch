"""Dataset loaders: download once, cache in <repo>/data/ (git-ignored), return pandas objects.

Every loader returns a *raw* DataFrame (or arrays for images), exactly as published,
so the notebooks can show real data-cleaning work.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SOURCES = {
    "housing.csv": "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
    "wdbc.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data",
    "wine.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data",
    "penguins.csv": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv",
    "titanic.csv": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
    "mnist.npz": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
}


def fetch(name: str) -> Path:
    """Download `name` into DATA_DIR if it isn't there yet; return its path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    if not path.exists():
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "Mozilla/5.0 (mlscratch notebooks)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return path


def load_housing() -> pd.DataFrame:
    """California Housing (1990 census, 20,640 districts). Target: `median_house_value` (USD).

    Raw quirks kept on purpose: missing `total_bedrooms`, a text column `ocean_proximity`,
    and the target is capped at 500,001.
    """
    return pd.read_csv(fetch("housing.csv"))


WDBC_FEATURES = [f"{stat}_{f}" for stat in ("mean", "se", "worst") for f in (
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave_points", "symmetry", "fractal_dimension")]


def load_breast_cancer() -> pd.DataFrame:
    """Breast Cancer Wisconsin (Diagnostic), 569 tumours × 30 cell-nucleus measurements.

    Target: `diagnosis` ("M" = malignant, "B" = benign).
    """
    df = pd.read_csv(fetch("wdbc.data"), header=None, names=["id", "diagnosis", *WDBC_FEATURES])
    return df


WINE_FEATURES = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium", "total_phenols",
                 "flavanoids", "nonflavanoid_phenols", "proanthocyanins", "color_intensity", "hue",
                 "od280_od315", "proline"]


def load_wine() -> pd.DataFrame:
    """UCI Wine: 178 wines from 3 cultivars × 13 chemical measurements. Target: `cultivar` (1, 2, 3)."""
    return pd.read_csv(fetch("wine.data"), header=None, names=["cultivar", *WINE_FEATURES])


def load_penguins() -> pd.DataFrame:
    """Palmer Penguins: 344 penguins, 3 species, 3 islands (Antarctica). Has missing values."""
    return pd.read_csv(fetch("penguins.csv"))


def load_titanic() -> pd.DataFrame:
    """Titanic passengers (891 rows, the Kaggle 'train' file). Target: `Survived` (0/1)."""
    return pd.read_csv(fetch("titanic.csv"))


def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """MNIST handwritten digits. Returns (X_train, y_train, X_test, y_test).

    Images are uint8 arrays of shape (n, 28, 28); labels are ints 0–9.
    60,000 train / 10,000 test.
    """
    with np.load(fetch("mnist.npz")) as f:
        return f["x_train"], f["y_train"], f["x_test"], f["y_test"]
