"""Réseaux de la phase 4 : MLP et attention transversale (PyTorch).

Ne jamais importer LightGBM dans le même processus (conflit OpenMP, voir volatility/gbm.py).

Protocole pré-inscrit (journal, phase 4) : perte MSE sur le rang centré du rendement du
mois suivant, Adam, weight decay 1e-3, dropout 0,2. L'arrêt précoce (patience 5) sur la
perte de validation choisit le nombre d'époques ; le réseau est ensuite ré-entraîné sur
toute la fenêtre avec ce nombre d'époques, comme les modèles de 2B (précision commitée
avant tout résultat).

Les deux modèles partagent la même boucle : un « lot » est une liste d'indices de lignes.
Pour le MLP, 512 lignes tirées au hasard ; pour l'attention, toutes les actions d'une date.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_THREADS = 4
MAX_EPOCHS = 50
PATIENCE = 5
BATCH_ROWS = 512


class MLP(nn.Module):
    """16 → 32 → 16 → 1. Chaque action est traitée indépendamment des autres."""

    def __init__(self, n_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(16, 1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CrossAttention(nn.Module):
    """Auto-attention entre les actions d'une même date. Pas d'encodage de position :
    l'ordre des actions dans le mois ne doit avoir aucune influence."""

    def __init__(self, n_in: int, d: int = 32):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_in, d), nn.ReLU())
        layer = nn.TransformerEncoderLayer(
            d, nhead=2, dim_feedforward=2 * d, dropout=0.2, batch_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.out = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.enc(self.embed(x).unsqueeze(0)).squeeze(0)).squeeze(-1)


def build(kind: str, n_in: int) -> nn.Module:
    return {"mlp": MLP, "attention": CrossAttention}[kind](n_in)


def date_groups(dates: np.ndarray) -> list[np.ndarray]:
    """Indices des lignes de chaque date, dans l'ordre chronologique."""
    _, inv = np.unique(dates, return_inverse=True)
    return [np.where(inv == k)[0] for k in range(inv.max() + 1)]


def _predict(model: nn.Module, x: torch.Tensor, groups: list[np.ndarray]) -> np.ndarray:
    model.eval()
    out = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for g in groups:
            out[g] = model(x[g]).numpy()
    return out


def predict(model: nn.Module, x: np.ndarray, dates: np.ndarray) -> np.ndarray:
    return _predict(model, torch.from_numpy(x), date_groups(dates))


def _setup(kind: str, n_in: int, seed: int):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(N_THREADS)
    model = build(kind, n_in)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    return model, opt, np.random.default_rng(seed)


def _epoch(kind, model, opt, rng, x, y, groups) -> None:
    model.train()
    if kind == "mlp":
        order = rng.permutation(len(x))
        batches = [order[k : k + BATCH_ROWS] for k in range(0, len(order), BATCH_ROWS)]
    else:
        batches = [groups[k] for k in rng.permutation(len(groups))]
    for b in batches:
        loss = ((model(x[b]) - y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def select_epochs(
    kind: str,
    x_fit: np.ndarray, y_fit: np.ndarray, d_fit: np.ndarray,
    x_val: np.ndarray, y_val: np.ndarray, d_val: np.ndarray,
    seed: int,
) -> dict:  # fmt: skip
    """Arrêt précoce : nombre d'époques de la meilleure perte de validation."""
    model, opt, rng = _setup(kind, x_fit.shape[1], seed)
    xf, yf, xv = map(torch.from_numpy, (x_fit, y_fit, x_val))
    fit_groups, val_groups = date_groups(d_fit), date_groups(d_val)
    best, best_epoch = np.inf, 1
    for epoch in range(1, MAX_EPOCHS + 1):
        _epoch(kind, model, opt, rng, xf, yf, fit_groups)
        val = float(np.mean((_predict(model, xv, val_groups) - y_val) ** 2))
        if val < best:
            best, best_epoch = val, epoch
        elif epoch - best_epoch >= PATIENCE:
            break
    return {"best_epoch": best_epoch, "val_mse": best}


def fit(
    kind: str, x: np.ndarray, y: np.ndarray, d: np.ndarray, epochs: int, seed: int
) -> nn.Module:
    """Entraînement final sur toute la fenêtre, nombre d'époques fixé."""
    model, opt, rng = _setup(kind, x.shape[1], seed)
    xt, yt, groups = torch.from_numpy(x), torch.from_numpy(y), date_groups(d)
    for _ in range(epochs):
        _epoch(kind, model, opt, rng, xt, yt, groups)
    return model
