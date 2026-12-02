import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qcs.backtest.bootstrap import ann_sharpe, block_indices, interval, mean


def test_blocks_are_consecutive_and_deterministic():
    idx = block_indices(155)
    assert idx.shape == (2000, 155) and idx.min() >= 0 and idx.max() < 155
    inside = np.arange(1, 155) % 12 != 0  # frontières de blocs exclues
    assert (np.diff(idx, axis=1)[:, inside] == 1).all()
    assert np.array_equal(idx, block_indices(155))


def test_interval_contains_truth_and_detects_paired_difference():
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.05, 155)
    a = pd.Series(common + rng.normal(0.01, 0.005, 155))
    b = pd.Series(common + rng.normal(0.0, 0.005, 155))
    r = interval(a, mean)
    assert r["lo"] < 0.01 < r["hi"] and r["lo"] < r["estimate"] < r["hi"]
    # Séries très bruitées mais appariées : la différence est nettement détectée.
    d = interval(a, mean, b)
    assert d["lo"] > 0
    same = interval(a, ann_sharpe, a)
    assert same["estimate"] == same["lo"] == same["hi"] == 0.0


# PyTorch dans un sous-processus isolé (conflit OpenMP avec LightGBM).
CHECK = """
import sys, numpy as np, torch
from qcs.models.deep import fit, predict, select_epochs
kind = sys.argv[1]
rng = np.random.default_rng(0)
n_dates, n = 60, 100
d = np.repeat(np.arange(n_dates), n)
x = rng.uniform(-0.5, 0.5, (n_dates * n, 4)).astype(np.float32)
y = (0.8 * x[:, 0] + rng.normal(0, 0.1, len(x))).astype(np.float32)
f, v = d < 40, d >= 40
ep = select_epochs(kind, x[f], y[f], d[f], x[v], y[v], d[v], seed=0)["best_epoch"]
a = fit(kind, x[f], y[f], d[f], ep, seed=0)
b = fit(kind, x[f], y[f], d[f], ep, seed=0)
pa, pb = predict(a, x[v], d[v]), predict(b, x[v], d[v])
assert np.array_equal(pa, pb), "non deterministe"
assert np.corrcoef(pa, y[v])[0, 1] > 0.7, "n'apprend pas"
# Une date ne doit pas influencer les predictions d'une autre date.
x2 = x[v].copy(); other = d[v] == 59; x2[other] = 0.3
p2 = predict(a, x2, d[v])
assert np.allclose(pa[~other], p2[~other], atol=1e-6), "fuite entre dates"
# L'ordre des actions dans une date ne doit avoir aucune influence.
one = x[:n]; perm = rng.permutation(n); z = np.zeros(n)
assert np.allclose(predict(a, one, z)[perm], predict(a, one[perm], z), atol=1e-5), "ordre"
# L'attention voit les autres actions du mois ; le MLP non.
m = one.copy(); m[1:] = 0.4
changed = abs(predict(a, m, z)[0] - predict(a, one, z)[0]) > 1e-7
assert changed == (kind == "attention")
print("OK")
"""


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["mlp", "attention"])
def test_networks(kind):
    res = subprocess.run(
        [sys.executable, "-c", CHECK, kind], capture_output=True, text=True, timeout=600
    )
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip().endswith("OK")
