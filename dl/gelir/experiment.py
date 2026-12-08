"""Deney akışı: (1) seçim yalnızca val'de, (2) test yalnızca final ölçümde."""

import itertools
import time

import numpy as np
from sklearn.tree import DecisionTreeClassifier as SklearnTree
from xgboost import XGBClassifier

from gelir.data import CATEGORICAL, NUMERIC, Split, columns_of, make_embedding_transform, make_transform
from gelir.models import EmbeddingMLP, build_mlp, mlp_proba, train_mlp, yargucu_proba
from gelir.scoring import best_f1_threshold, mean_std, score
from yargucu.tree.decision_tree import DecisionTreeClassifier

SEEDS = [0, 1, 2, 3, 4]

TREE_COURSE = {"max_depth": 5, "min_samples_leaf": 1, "criterion": "entropy"}
TREE_GRID = [
    {"max_depth": d, "min_samples_leaf": leaf, "criterion": c}
    for d, leaf, c in itertools.product([5, 8, 10, 12], [1, 20, 50], ["entropy", "gini"])
]
XGB_COURSE = {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1}
XGB_GRID = [{"max_depth": d, "learning_rate": lr} for d, lr in itertools.product([3, 5, 7], [0.05, 0.1])]

MLP_BASE = {"hidden": (128, 64), "dropout": 0.25, "pos_weight": True, "log1p": True}
# Her satır taban ayardan tek bir şeyi değiştirir.
MLP_ABLATION = {
    "taban (128-64, dropout 0,25)": {},
    "class weight kapalı": {"pos_weight": False},
    "dropout yok": {"dropout": 0.0},
    "dropout 0,5": {"dropout": 0.5},
    "tek katman (64)": {"hidden": (64,)},
    "geniş-derin (256-128-64)": {"hidden": (256, 128, 64)},
    "log1p kapalı": {"log1p": False},
}

EMB_BASE = {
    "kind": "embedding", "hidden": (128, 64), "dropout": 0.25,
    "pos_weight": True, "log1p": False, "max_dim": 16,
}
EMB_CANDIDATES = {
    "embedding (boyut ≤16)": {},
    "embedding (boyut ≤2)": {"max_dim": 2},
    "embedding + log1p": {"log1p": True},
}


def evaluate(split: Split, proba_val: np.ndarray, proba_test: np.ndarray) -> dict:
    threshold = best_f1_threshold(split.y_val, proba_val)
    return {
        "threshold": threshold,
        "test": score(split.y_test, proba_test),
        "test_tuned_threshold": score(split.y_test, proba_test, threshold),
    }


def fit_tree(kind: str, split: Split, params: dict):
    """Ağacı train'de eğitir; (model, süre, olasılık fonksiyonu) döndürür."""
    if kind == "yargucu":
        model = DecisionTreeClassifier(class_weight="balanced", **params)
    elif kind == "sklearn":
        model = SklearnTree(class_weight="balanced", random_state=42, **params)
    else:
        ratio = (split.y_train == 0).sum() / (split.y_train == 1).sum()
        extra = {"early_stopping_rounds": 20} if params.get("early_stop") else {}
        clean = {k: v for k, v in params.items() if k != "early_stop"}
        model = XGBClassifier(
            scale_pos_weight=ratio, eval_metric="logloss", random_state=42, **clean, **extra
        )

    start = time.perf_counter()
    if kind == "xgboost" and params.get("early_stop"):
        model.fit(split.X_train, split.y_train, eval_set=[(split.X_val, split.y_val)], verbose=False)
    else:
        model.fit(split.X_train, split.y_train)
    fit_time = time.perf_counter() - start

    if kind == "yargucu":
        return model, fit_time, lambda X: yargucu_proba(model, split.X_train, split.y_train, X)
    return model, fit_time, lambda X: model.predict_proba(X)[:, 1]


def run_tree(kind: str, split: Split, log) -> dict:
    """Ders ayarı ve val PR-AUC ile seçilen ayar; ikisi de test'te ölçülür."""
    if kind == "xgboost":
        course = XGB_COURSE
        grid = [{**p, "n_estimators": 2000, "early_stop": True} for p in XGB_GRID]
    else:
        course, grid = TREE_COURSE, TREE_GRID

    trials = []
    for params in grid:
        _, _, proba = fit_tree(kind, split, params)
        pr_auc = score(split.y_val, proba(split.X_val))["pr_auc"]
        trials.append({"params": params, "val_pr_auc": pr_auc})
    best = max(trials, key=lambda t: t["val_pr_auc"])["params"]
    log(f"{kind}: {len(grid)} aday, seçilen {best}")

    out = {"n_candidates": len(grid), "trials": trials}
    for name, params in [("course", course), ("tuned", best)]:
        times = []
        for _ in range(3):
            model, fit_time, proba = fit_tree(kind, split, params)
            times.append(fit_time)
        proba_val, proba_test = proba(split.X_val), proba(split.X_test)
        out[name] = {
            "params": params,
            "fit_time": float(np.median(times)),
            **evaluate(split, proba_val, proba_test),
            "_proba_test": proba_test,
            "_proba_fn": proba,
            "_model": model,
        }
        if kind == "xgboost" and params.get("early_stop"):
            out[name]["best_iteration"] = int(model.best_iteration) + 1
    return out


def train_variant(split: Split, config: dict, seed: int):
    """MLP'yi eğitir; (model, bilgi, ham matrisi girdiye çeviren fonksiyon) döndürür."""
    if config.get("kind") == "embedding":
        transform, cards = make_embedding_transform(split, log1p=config["log1p"])

        def build():
            return EmbeddingMLP(cards, len(NUMERIC), config["max_dim"], config["hidden"], config["dropout"])
    else:
        transform = make_transform(split, log1p=config["log1p"])

        def build():
            return build_mlp(len(split.features), config["hidden"], config["dropout"])

    model, info = train_mlp(
        transform(split.X_train), split.y_train, transform(split.X_val), split.y_val,
        build=build, pos_weight=config["pos_weight"], seed=seed,
    )
    return model, info, transform


def run_ablation(split: Split, variants: dict, base: dict, log) -> dict:
    """Varyantlar yalnızca val'de ölçülür; böylece test seçim için kullanılmaz."""
    results = {}
    for name, change in variants.items():
        config = {**base, **change}
        rows, infos = [], []
        for seed in SEEDS:
            model, info, transform = train_variant(split, config, seed)
            rows.append(score(split.y_val, mlp_proba(model, transform(split.X_val))))
            infos.append(info)
        results[name] = {
            "config": config,
            "val": mean_std(rows),
            "n_params": infos[0]["n_params"],
            "best_epoch": float(np.mean([i["best_epoch"] for i in infos])),
        }
        v = results[name]["val"]
        log(f"val [{name}]: PR-AUC {v['pr_auc']['mean']:.4f} ± {v['pr_auc']['std']:.4f}, "
            f"F1 {v['f1']['mean']:.4f}, recall {v['recall']['mean']:.4f}")
    return results


def run_mlp_final(split: Split, config: dict, log) -> dict:
    runs, first = [], None
    for seed in SEEDS:
        model, info, transform = train_variant(split, config, seed)
        first = first or (model, transform)
        proba_test = mlp_proba(model, transform(split.X_test))
        runs.append({
            "seed": seed,
            "fit_time": info["fit_time"],
            "best_epoch": info["best_epoch"],
            "history": info["history"],
            "n_params": info["n_params"],
            **evaluate(split, mlp_proba(model, transform(split.X_val)), proba_test),
            "_proba_test": proba_test,
        })
        log(f"{config.get('kind', 'one-hot')} seed {seed}: epoch {info['best_epoch']}, "
            f"test F1 {runs[-1]['test']['f1']:.4f}")
    first_model, first_transform = first
    return {
        "config": config,
        "n_params": runs[0]["n_params"],
        "fit_time": float(np.median([r["fit_time"] for r in runs])),
        "threshold": float(np.mean([r["threshold"] for r in runs])),
        "test": mean_std([r["test"] for r in runs]),
        "test_tuned_threshold": mean_std([r["test_tuned_threshold"] for r in runs]),
        "runs": runs,
        "_model": first_model,
        "_transform": first_transform,
        "_proba_fn": lambda X: mlp_proba(first_model, first_transform(X)),
    }


def permutation_importance(split: Split, proba_fn, repeats: int = 5) -> dict:
    """Bir değişken val'de karıştırılınca PR-AUC ne kadar düşüyor?

    One-hot sütunları birlikte karıştırılır; sonuç orijinal 13 değişken içindir.
    """
    rng = np.random.default_rng(0)
    baseline = score(split.y_val, proba_fn(split.X_val))["pr_auc"]
    drops = {}
    for variable in NUMERIC + CATEGORICAL:
        cols = columns_of(split.features, variable)
        losses = []
        for _ in range(repeats):
            X = split.X_val.copy()
            X[:, cols] = X[rng.permutation(len(X))][:, cols]
            losses.append(baseline - score(split.y_val, proba_fn(X))["pr_auc"])
        drops[variable] = float(np.mean(losses))
    return drops
