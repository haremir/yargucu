import numpy as np
import pytest

from gelir.data import NUMERIC, load_split, scale_for_mlp
from gelir.models import yargucu_proba
from yargucu.tree.decision_tree import DecisionTreeClassifier


@pytest.fixture(scope="module")
def split():
    return load_split()


def test_split_sizes_and_stratification(split):
    assert len(split.y_train) + len(split.y_val) == len(split.y_full) == 32561
    assert len(split.y_test) == 16281
    assert abs(split.y_train.mean() - split.y_val.mean()) < 0.001


def test_scaling_uses_train_statistics_only(split):
    X_train, X_val, _ = scale_for_mlp(split)
    cols = [split.features.index(name) for name in NUMERIC]
    np.testing.assert_allclose(X_train[:, cols].mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(X_train[:, cols].std(axis=0), 1, atol=1e-5)
    assert not np.allclose(X_val[:, cols].mean(axis=0), 0, atol=1e-5)


@pytest.mark.parametrize("class_weight", ["balanced", None])
def test_leaf_probability_matches_tree_prediction(split, class_weight):
    X, y = split.X_train[:3000], split.y_train[:3000]
    tree = DecisionTreeClassifier(max_depth=4, class_weight=class_weight).fit(X, y)
    proba = yargucu_proba(tree, X, y, split.X_val)
    np.testing.assert_array_equal((proba > 0.5).astype(int), tree.predict(split.X_val))
