"""MLP eğitimi ve ağaç modelleri için olasılık üretimi."""

import copy
import time

import numpy as np
import torch
from torch import nn

from yargucu.tree.decision_tree import DecisionTreeClassifier

MAX_EPOCHS = 200
PATIENCE = 10
BATCH = 256
LR = 1e-3


def build_mlp(n_in: int, hidden: tuple[int, ...], dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in hidden:
        layers += [nn.Linear(n_in, width), nn.ReLU(), nn.Dropout(dropout)]
        n_in = width
    layers.append(nn.Linear(n_in, 1))
    return nn.Sequential(*layers)


class EmbeddingMLP(nn.Module):
    """Her kategorik değişken için öğrenilen vektör + sayısal sütunlar -> aynı MLP gövdesi."""

    def __init__(self, cardinalities: list[int], n_numeric: int, max_dim: int, hidden, dropout: float):
        super().__init__()
        self.n_numeric = n_numeric
        dims = [min(max_dim, (n + 1) // 2) for n in cardinalities]
        self.embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(cardinalities, dims))
        self.body = build_mlp(n_numeric + sum(dims), hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        codes = x[:, self.n_numeric :].long()
        vectors = [emb(codes[:, i]) for i, emb in enumerate(self.embeddings)]
        return self.body(torch.cat([x[:, : self.n_numeric], *vectors], dim=1))


def train_mlp(X, y, X_val, y_val, *, build, pos_weight: bool, seed: int):
    """Val kaybında erken durdurma; en iyi epoch'un ağırlıkları geri yüklenir."""
    torch.manual_seed(seed)
    start = time.perf_counter()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    Xv, yv = torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32))

    weight = torch.tensor(float((y == 0).sum() / (y == 1).sum())) if pos_weight else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    model = build()  # seed ayarlandıktan sonra kurulur
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = {"train": [], "val": []}
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = 0.0
        for batch in torch.randperm(len(Xt)).split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(model(Xt[batch]).squeeze(1), yt[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xv).squeeze(1), yv).item()
        history["train"].append(total / len(Xt))
        history["val"].append(val_loss)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    info = {
        "fit_time": time.perf_counter() - start,
        "best_epoch": best_epoch + 1,
        "history": history,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    return model, info


def mlp_proba(model: nn.Module, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X)).squeeze(1)).numpy()


def yargucu_proba(model: DecisionTreeClassifier, X_fit, y_fit, X) -> np.ndarray:
    """Yaprak olasılığı: yaprağa düşen eğitim örneklerinde ağırlıklı pozitif oranı.

    yargucu yalnızca sınıf döndürür; ağacın koduna dokunmadan, eğitilmiş `root_`
    üzerinde gezerek olasılık hesaplanır.
    """
    weights = np.ones(len(y_fit))
    if model.class_weight == "balanced":
        counts = np.bincount(y_fit)
        weights = (len(y_fit) / (2 * counts))[y_fit]

    proba = np.empty(len(X))

    def walk(node, fit_idx, query_idx):
        if node.is_leaf:
            w = weights[fit_idx]
            proba[query_idx] = w[y_fit[fit_idx] == 1].sum() / w.sum()
            return
        fit_left = X_fit[fit_idx, node.feature_index] <= node.threshold
        query_left = X[query_idx, node.feature_index] <= node.threshold
        walk(node.left, fit_idx[fit_left], query_idx[query_left])
        walk(node.right, fit_idx[~fit_left], query_idx[~query_left])

    walk(model.root_, np.arange(len(y_fit)), np.arange(len(X)))
    return proba
