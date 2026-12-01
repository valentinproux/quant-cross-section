import numpy as np
import pandas as pd
import pytest

from qcs.volatility.features import STALE_WINDOW, is_stale
from qcs.volatility.sequences import SEQ_LEN, make_sequences


def test_stale_filter_uses_share_of_zero_returns():
    df = pd.DataFrame({"stale_share": [0.0, 0.20, 0.21, np.nan]})
    assert is_stale(df).tolist() == [False, False, True, False]
    assert STALE_WINDOW == 63


def _table(n_per=100, tickers=("A", "B"), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in tickers:
        x = rng.normal(size=n_per)
        rows.append(pd.DataFrame({"ticker": t, "i": np.arange(n_per), "x": x,
                                  "s": 1.0, "y": np.r_[x[1:], np.nan]}))  # fmt: skip
    return pd.concat(rows, ignore_index=True)


def test_sequence_windows_are_past_only_and_within_ticker():
    t = _table()
    data = make_sequences(t, ["i"], ["s"], ["y"], stats_rows=np.arange(len(t)))
    # Une séquence n'est valide qu'après SEQ_LEN lignes de la même action.
    assert not data.valid_start[SEQ_LEN - 2] and data.valid_start[SEQ_LEN - 1]
    assert not data.valid_start[100 + SEQ_LEN - 2]  # début de B : pas de mélange avec A
    seq, _ = data.batch(np.array([99]))
    raw = t["i"].to_numpy()
    # La fenêtre de la ligne 99 = lignes 34 … 99 (passé et présent, jamais le futur).
    expected = (raw[34:100] - raw.mean()) / raw.std()
    assert np.allclose(seq[0, :, 0], expected, atol=1e-5)


def test_standardization_uses_only_given_rows():
    t = _table()
    data = make_sequences(t, ["x"], ["s"], ["y"], stats_rows=np.arange(50))
    mu, sd = t["x"].iloc[:50].mean(), t["x"].iloc[:50].std(ddof=0)
    assert data.seq[10, 0] == pytest.approx((t["x"].iloc[10] - mu) / sd, rel=1e-5)


# PyTorch et LightGBM embarquent chacun leur runtime OpenMP : dans un même processus,
# PyTorch se bloque une fois LightGBM initialisé (constaté le 2026-11-30). Les tests des
# réseaux tournent donc dans un sous-processus isolé.
NET_CHECK = """
import numpy as np, pandas as pd, sys
import torch
from qcs.volatility.nets import masked_mse, predict_net, train_net
from qcs.volatility.sequences import make_sequences
y_ = torch.tensor([[1.0, float("nan")], [5.0, 4.0]])
p_ = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
assert abs(masked_mse(p_, y_, ~torch.isnan(y_)).item() - 4 / 3) < 1e-6
kind = sys.argv[1]
# Le transformer (moyenne sur 66 positions) a besoin de plus d'exemples que le LSTM pour
# apprendre que seules les dernières positions comptent (corrélation 0,25 avec 6 000
# exemples, 0,999 avec 30 000 : mesuré le 2026-11-30).
n, epochs = (6000, 4) if kind == "lstm" else (30000, 10)
rng = np.random.default_rng(1)
x = rng.normal(size=n)
t = pd.DataFrame({"ticker": "A", "x": x, "s": 0.0, "y": pd.Series(x).rolling(5).mean()})
cut = n * 2 // 3
data = make_sequences(t, ["x"], ["s"], ["y"], stats_rows=np.arange(cut))
idx = np.where(data.valid_start & ~np.isnan(data.y[:, 0]))[0]
fit, val = idx[idx < cut], idx[idx >= cut]
fm, vm = ~np.isnan(data.y[fit]), ~np.isnan(data.y[val])
m1, info = train_net(kind, data, fit, fm, val, vm, epochs=epochs, batch_size=256)
m2, _ = train_net(kind, data, fit, fm, val, vm, epochs=epochs, batch_size=256)
p1, p2 = predict_net(m1, data, val), predict_net(m2, data, val)
assert np.array_equal(p1, p2), "non déterministe"
assert np.corrcoef(p1[:, 0], data.y[val, 0])[0, 1] > 0.5, "n'apprend pas"
print("OK", info["epochs"])
"""


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["lstm", "transformer"])
def test_networks_are_deterministic_and_learn(kind):
    import subprocess
    import sys

    res = subprocess.run(
        [sys.executable, "-c", NET_CHECK, kind], capture_output=True, text=True, timeout=600
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.startswith("OK")


def test_lightgbm_early_stopping_and_duan():
    from qcs.volatility.gbm import fit_lgb

    rng = np.random.default_rng(2)
    n = 20000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = 0.5 * df["a"] + rng.normal(0, 1, n)
    model, smear = fit_lgb(df.iloc[:15000], df.iloc[15000:], ["a", "b"], "y")
    assert model.best_iteration < 2000
    assert smear > 1.0  # E[exp(e)] > 1 pour des résidus centrés
