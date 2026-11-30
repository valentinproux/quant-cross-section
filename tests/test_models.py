import numpy as np
import pandas as pd
import pytest

from qcs.models.estimators import LGB_GRID, RIDGE_GRID, Composite, LGBModel, RidgeModel
from qcs.models.walk_forward import annual_splits

T = pd.Timestamp
DATES = pd.date_range("2009-12-31", "2025-11-30", freq="ME")


def test_split_respects_embargo_and_test_year():
    splits = annual_splits(DATES, 2013, T("2025-11-30"))
    s = splits[0]
    assert s.test_year == 2013
    assert s.test_dates[0] == T("2013-01-31") and s.test_dates[-1] == T("2013-12-31")
    # Cible de novembre 2012 connue fin décembre, + 1 mois d'embargo : dernier mois = octobre.
    assert s.train_dates[-1] == T("2012-10-31")
    assert s.train_dates[0] == T("2009-12-31")  # fenêtre croissante depuis le début
    assert splits[-1].test_dates[-1] == T("2025-11-30")
    assert splits[-1].train_dates[-1] == T("2024-10-31")


def test_no_overlap_between_train_and_test():
    for s in annual_splits(DATES, 2013, T("2025-11-30")):
        assert s.train_dates.max() < s.test_dates.min()
        gap = s.test_dates.min().to_period("M") - s.train_dates.max().to_period("M")
        assert gap.n >= 3  # octobre → janvier


def test_validation_purge():
    for s in annual_splits(DATES, 2013, T("2025-11-30")):
        assert len(s.val_dates) == 24
        assert s.val_dates[-1] == s.train_dates[-1]
        gap = s.val_dates[0].to_period("M") - s.fit_dates[-1].to_period("M")
        assert (
            gap.n == 2
        )  # un mois entre la cible de la dernière date d'apprentissage et la validation


def test_too_short_window_raises():
    with pytest.raises(ValueError, match="trop courte"):
        annual_splits(DATES, 2011, T("2025-11-30"))


def _toy(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(-0.5, 0.5, (n, 3)), columns=["a", "b", "c"])
    y = pd.Series(0.3 * X["a"] - 0.1 * X["b"] + rng.normal(0, 0.3, n))
    return X, y


def test_composite_is_mean_of_features():
    X, y = _toy(10)
    assert np.allclose(Composite(["a", "b"]).fit(X, y).predict(X), X[["a", "b"]].mean(axis=1))


def test_ridge_recovers_signs():
    X, y = _toy()
    coef = RidgeModel(alpha=1.0).fit(X, y).coefficients()
    assert coef["a"] > 0.2 and coef["b"] < -0.05 and abs(coef["c"]) < 0.05


def test_lightgbm_is_deterministic_and_learns():
    X, y = _toy()
    p1 = LGBModel(7, 200).fit(X, y).predict(X)
    p2 = LGBModel(7, 200).fit(X, y).predict(X)
    assert np.array_equal(p1, p2)
    assert np.corrcoef(p1, 0.3 * X["a"] - 0.1 * X["b"])[0, 1] > 0.8


def test_grids_match_preregistration():
    assert [g["alpha"] for g in RIDGE_GRID] == [1.0, 10.0, 100.0, 1_000.0, 10_000.0]
    assert len(LGB_GRID) == 4
