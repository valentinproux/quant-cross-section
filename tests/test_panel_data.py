"""Contrôles sur les panels réellement construits (data/processed).

Lancer avec :  pytest -m data
Ignorés si les panels n'ont pas encore été construits (python -m qcs.pipeline).
"""

import json

import pandas as pd
import pytest

from qcs.config import load_config

pytestmark = pytest.mark.data

CFG = load_config()
P = CFG.paths.processed


def _need(path):
    if not path.exists():
        pytest.skip(f"{path.name} absent : construire les panels d'abord")
    return path


def test_truncation_check_has_no_difference():
    t = pd.read_csv(_need(P / "truncation_check.csv"))
    assert len(t) >= 8
    assert t["same_rows"].all()
    assert (t["n_diff"] == 0).all()


def test_all_panel_checks_pass():
    report = json.loads(_need(P / "panel_checks.json").read_text())
    failed = {k: v for k, v in report.items() if not v["ok"]}
    assert not failed, failed


def test_targets_never_used_as_features():
    m = pd.read_parquet(_need(P / "panel_monthly.parquet"))
    from qcs.features.panel import FEATURES

    assert not any(c.startswith("target") for c in FEATURES)
    # Une feature ne doit pas être (quasi) identique à la cible.
    for c in FEATURES:
        x = m[[c, "target_ret"]].dropna()
        assert abs(x[c].corr(x["target_ret"])) < 0.5, c


def test_one_row_per_date_and_ticker():
    m = pd.read_parquet(_need(P / "panel_monthly.parquet"), columns=["date", "ticker"])
    assert not m.duplicated().any()
    d = pd.read_parquet(_need(P / "panel_daily.parquet"), columns=["date", "ticker"])
    assert not d.duplicated().any()
