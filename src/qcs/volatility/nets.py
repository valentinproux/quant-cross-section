"""Réseaux de prévision de log-volatilité (phase 3B) : LSTM et transformer temporel.

Ne jamais importer LightGBM dans le même processus (voir gbm.py).
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from qcs.volatility.sequences import SEQ_LEN, SequenceData

SEED = 42
N_THREADS = 8


class LSTMNet(nn.Module):
    def __init__(self, n_seq: int, n_static: int, n_out: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden + n_static, n_out)

    def forward(self, seq, static):
        out, _ = self.lstm(seq)
        return self.head(torch.cat([self.drop(out[:, -1]), static], dim=1))


class TransformerNet(nn.Module):
    def __init__(self, n_seq: int, n_static: int, n_out: int, d_model: int = 32):
        super().__init__()
        self.inp = nn.Linear(n_seq, d_model)
        self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead=2, dim_feedforward=64, dropout=0.1, batch_first=True
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model + n_static, n_out)

    def forward(self, seq, static):
        h = self.enc(self.inp(seq) + self.pos)
        return self.head(torch.cat([h.mean(dim=1), static], dim=1))


def masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = torch.where(mask, pred - torch.nan_to_num(y), torch.zeros_like(pred))
    return (diff**2).sum() / mask.sum().clamp(min=1)


def set_determinism() -> None:
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(N_THREADS)


def _loss_on(model, data: SequenceData, idx: np.ndarray, mask: np.ndarray, bs: int = 4096) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            b = idx[k : k + bs]
            seq, st = map(torch.from_numpy, data.batch(b))
            m = torch.from_numpy(mask[k : k + bs])
            loss = masked_mse(model(seq, st), torch.from_numpy(data.y[b]), m)
            tot += float(loss) * int(m.sum())
            n += int(m.sum())
    return tot / max(n, 1)


def train_net(
    kind: str,
    data: SequenceData,
    fit_idx: np.ndarray,
    fit_mask: np.ndarray,
    val_idx: np.ndarray,
    val_mask: np.ndarray,
    *,
    epochs: int = 10,
    patience: int = 2,
    batch_size: int = 1024,
) -> tuple[nn.Module, dict]:
    """Entraîne un réseau (« lstm » ou « transformer ») avec arrêt précoce sur la validation."""
    set_determinism()
    n_seq, n_st, n_out = data.seq.shape[1], data.static.shape[1], data.y.shape[1]
    model = LSTMNet(n_seq, n_st, n_out) if kind == "lstm" else TransformerNet(n_seq, n_st, n_out)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(SEED)
    best, best_state, bad, history = np.inf, None, 0, []
    t0 = time.time()
    for _epoch in range(epochs):
        model.train()
        order = rng.permutation(len(fit_idx))
        for k in range(0, len(order), batch_size):
            sel = order[k : k + batch_size]
            seq, st = map(torch.from_numpy, data.batch(fit_idx[sel]))
            loss = masked_mse(model(seq, st), torch.from_numpy(data.y[fit_idx[sel]]),
                              torch.from_numpy(fit_mask[sel]))  # fmt: skip
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = _loss_on(model, data, val_idx, val_mask)
        history.append(val)
        if val < best - 1e-6:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"epochs": len(history), "val_loss": best, "seconds": time.time() - t0}


def predict_net(
    model: nn.Module, data: SequenceData, idx: np.ndarray, bs: int = 4096
) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            seq, st = map(torch.from_numpy, data.batch(idx[k : k + bs]))
            out.append(model(seq, st).numpy())
    return np.concatenate(out) if out else np.empty((0, data.y.shape[1]), dtype=np.float32)
