import pandas as pd
import pytest

from qcs.data.fundamentals import (
    Concept,
    as_of,
    available_dates,
    extract_facts,
    load_concepts,
    restatement_stats,
    value_as_of,
)

NI = Concept("net_income", "duration", "USD", ("us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss"))
EQ = Concept("book_equity", "instant", "USD", ("us-gaap:StockholdersEquity",))
T = pd.Timestamp


def fact(val, end, filed, form="10-K", start=None, accn=None):
    d = {"end": end, "val": val, "accn": accn or f"a-{filed}", "fy": 2099, "fp": "FY",
         "form": form, "filed": filed}  # fmt: skip
    if start:
        d["start"] = start
    return d


def companyfacts(us_gaap):
    return {"cik": 1, "facts": {"us-gaap": us_gaap}}


# Bénéfice 2008 d'Apple : 4,834 Md$ (10-K 2009-10-27) puis 6,119 Md$ (10-K/A 2010-01-25).
APPLE_LIKE = companyfacts(
    {
        "NetIncomeLoss": {
            "units": {
                "USD": [
                    fact(4834, "2008-09-27", "2009-10-27", start="2007-09-30"),
                    fact(6119, "2008-09-27", "2010-01-25", form="10-K/A", start="2007-09-30"),
                    fact(6119, "2008-09-27", "2010-10-27", start="2007-09-30"),  # comparatif
                    fact(1229, "2009-06-27", "2009-07-22", form="10-Q", start="2009-03-29"),
                    fact(999, "2008-09-27", "2009-11-02", form="S-4", start="2007-09-30"),
                ]
            }
        },
        "StockholdersEquity": {"units": {"USD": [fact(100, "2009-09-26", "2009-10-27")]}},
    }
)

# Calendrier : jours ouvrés (le vendredi 2009-10-30 est suivi du lundi 2009-11-02).
CAL = pd.bdate_range("2009-01-01", "2011-12-31")


@pytest.fixture
def facts():
    f = extract_facts(APPLE_LIKE, 1, [NI, EQ])
    f["available"] = available_dates(f["filed"], CAL)
    return f


def test_non_periodic_forms_dropped(facts):
    assert "S-4" not in set(facts["form"])


def test_all_versions_kept(facts):
    ni_2008 = facts[(facts["concept"] == "net_income") & (facts["end"] == "2008-09-27")]
    assert sorted(ni_2008["val"]) == [4834, 6119, 6119]


def test_available_is_next_trading_day():
    filed = pd.Series([T("2009-10-27"), T("2009-10-30")])  # mardi, vendredi
    out = available_dates(filed, CAL)
    assert list(out) == [T("2009-10-28"), T("2009-11-02")]  # mercredi, lundi


def test_as_of_before_and_after_amendment(facts):
    # Jour du dépôt : pas encore disponible.
    assert value_as_of(facts, 1, "net_income", "2009-10-27") is None
    # Le lendemain : la valeur d'origine.
    assert value_as_of(facts, 1, "net_income", "2009-10-28") == 4834
    # Après le 10-K/A : la valeur corrigée (connue à cette date, donc légitime).
    assert value_as_of(facts, 1, "net_income", "2010-01-26") == 6119


def test_quarterly_flows_ignored_for_annual(facts):
    a = as_of(facts, "2009-08-01")
    assert a.empty  # seul un 10-Q trimestriel était connu : aucun exercice complet


def test_instant_uses_latest_balance_sheet(facts):
    assert value_as_of(facts, 1, "book_equity", "2009-10-28") == 100


def test_fallback_tag_priority():
    cf = companyfacts(
        {
            "ProfitLoss": {
                "units": {"USD": [fact(50, "2010-12-31", "2011-02-01", start="2010-01-01")]}
            },
            "NetIncomeLoss": {
                "units": {"USD": [fact(45, "2010-12-31", "2011-02-01", start="2010-01-01")]}
            },
        }
    )
    f = extract_facts(cf, 1, [NI])
    f["available"] = available_dates(f["filed"], CAL)
    # NetIncomeLoss est prioritaire sur ProfitLoss.
    assert value_as_of(f, 1, "net_income", "2011-03-01") == 45
    only_fallback = f[f["tag"] == "us-gaap:ProfitLoss"]
    assert value_as_of(only_fallback, 1, "net_income", "2011-03-01") == 50


def test_succession_chain_uses_predecessor_filings():
    # Google Inc (1) dépose l'exercice 2014 ; Alphabet (2) n'a encore rien déposé fin 2015.
    pred = extract_facts(
        companyfacts(
            {
                "NetIncomeLoss": {
                    "units": {"USD": [fact(14, "2014-12-31", "2015-02-06", start="2014-01-01")]}
                }
            }
        ),  # fmt: skip
        1,
        [NI],
    )
    f = pred.assign(
        available=available_dates(pred["filed"], pd.bdate_range("2015-01-01", "2016-12-31"))
    )
    assert value_as_of(f, 2, "net_income", "2015-11-30") is None
    assert value_as_of(f, [1, 2], "net_income", "2015-11-30") == 14


def test_restatement_stats(facts):
    rs = restatement_stats(facts).set_index("concept")
    # Bénéfice : 2 périodes (exercice 2008, trimestre 2009) ; 1 révisée.
    assert rs.loc["net_income", "periods"] == 2
    assert rs.loc["net_income", "revised_share"] == 0.5


def test_load_concepts_validates(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("concepts:\n  x:\n    kind: flow\n    unit: USD\n    tags: [us-gaap:A]\n")
    with pytest.raises(ValueError, match="kind"):
        load_concepts(p)
    p.write_text("concepts:\n  x:\n    kind: instant\n    unit: USD\n    tags: [Assets]\n")
    with pytest.raises(ValueError, match="taxonomie"):
        load_concepts(p)
