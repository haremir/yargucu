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


def scale_for_mlp(split: Split, log1p: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sayısal sütunları yalnızca train istatistikleriyle standartlaştırır."""
    parts = [split.X_train.copy(), split.X_val.copy(), split.X_test.copy()]
    if log1p:
        for name in SKEWED:
            j = split.features.index(name)
            for part in parts:
                part[:, j] = np.log1p(part[:, j])
    for name in NUMERIC:
        j = split.features.index(name)
        mean, std = parts[0][:, j].mean(), parts[0][:, j].std()
        for part in parts:
            part[:, j] = (part[:, j] - mean) / std
    return tuple(part.astype(np.float32) for part in parts)
