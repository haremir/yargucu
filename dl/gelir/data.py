"""Veri: yargucu ile aynı ön işleme, aynı resmi test dosyası, ek olarak doğrulama ayrımı."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from yargucu.data.loader import load_raw_data, load_test_data
from yargucu.data.preprocess import clean_and_encode

ROOT = Path(__file__).resolve().parents[2]
SPLIT_SEED = 42
VAL_SIZE = 0.2
NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
SKEWED = ["capital-gain", "capital-loss"]


@dataclass
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_full: np.ndarray  # train + val (resmi adult.data)
    y_full: np.ndarray
    features: list[str]


def load_split() -> Split:
    """adult.data -> train/val (stratified, sabit seed); adult.test -> test.

    Ön işleme bellekte yapılır; Yapay Öğrenme projesinin dosyalarına yazılmaz.
    """
    train_df = clean_and_encode(load_raw_data(ROOT / "data/raw/adult.data"), is_train=True)
    test_df = clean_and_encode(load_test_data(ROOT / "data/raw/adult.test"), is_train=False)
    features = [c for c in train_df.columns if c != "income"]

    X_full = train_df[features].to_numpy(dtype=float)
    y_full = train_df["income"].to_numpy(dtype=int)
    train_idx, val_idx = train_test_split(
        np.arange(len(y_full)), test_size=VAL_SIZE, stratify=y_full, random_state=SPLIT_SEED
    )
    return Split(
        X_train=X_full[train_idx],
        y_train=y_full[train_idx],
        X_val=X_full[val_idx],
        y_val=y_full[val_idx],
        X_test=test_df[features].to_numpy(dtype=float),
        y_test=test_df["income"].to_numpy(dtype=int),
        X_full=X_full,
        y_full=y_full,
        features=features,
    )


CATEGORICAL = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]


def columns_of(features: list[str], variable: str) -> list[int]:
    """Orijinal bir değişkene ait sütunlar (one-hot ise birden fazla)."""
    return [i for i, name in enumerate(features) if name == variable or name.startswith(variable + "_")]


def make_transform(split: Split, log1p: bool = True):
    """Ham matrisi MLP girdisine çeviren fonksiyon; istatistikler yalnızca train'den."""
    numeric = [split.features.index(name) for name in NUMERIC]
    skewed = [split.features.index(name) for name in SKEWED] if log1p else []
    reference = split.X_train.copy()
    reference[:, skewed] = np.log1p(reference[:, skewed])
    mean, std = reference[:, numeric].mean(axis=0), reference[:, numeric].std(axis=0)

    def transform(X: np.ndarray) -> np.ndarray:
        out = X.copy()
        out[:, skewed] = np.log1p(out[:, skewed])
        out[:, numeric] = (out[:, numeric] - mean) / std
        return out.astype(np.float32)

    return transform


def make_embedding_transform(split: Split, log1p: bool = False):
    """Embedding girdisi: [5 sayısal sütun, 8 kategori kodu] ve kategori sayıları.

    Kodlar aynı one-hot matristen geri üretilir (drop_first: hepsi 0 -> kod 0),
    böylece iki MLP birebir aynı bilgiyi görür.
    """
    scale = make_transform(split, log1p)
    numeric = [split.features.index(name) for name in NUMERIC]
    groups = [columns_of(split.features, name) for name in CATEGORICAL]

    def transform(X: np.ndarray) -> np.ndarray:
        codes = [np.where(X[:, cols].any(axis=1), X[:, cols].argmax(axis=1) + 1, 0) for cols in groups]
        return np.column_stack([scale(X)[:, numeric], *codes]).astype(np.float32)

    return transform, [len(cols) + 1 for cols in groups]
