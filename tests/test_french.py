import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from qcs.data.build_factors import compounding_gap
from qcs.data.french import crsp_vintage, parse_french_csv, precise_daily_rf, read_zip_csv

MONTHLY = """This file was created using the 202609 CRSP database.
The 1-month TBill rate data until 202405 are from Ibbotson Associates.

,Mkt-RF,SMB,HML,RMW,CMA,RF
201001,   -3.36,    0.40,    0.43,   -1.27,    0.44,    0.00
201002,    3.40,    1.19,    3.23,   -0.27,    1.42,  -99.99

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
  2010,   17.37,   13.75,   -4.88,    5.10,   -1.76,    0.12

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

DAILY_MOM = """This file was created by using the 202609 CRSP database.

,Mom
20100104,   -1.08
20100105,    0.33
"""


def test_monthly_first_section_only_percent_to_decimal_month_end():
    df = parse_french_csv(MONTHLY, "monthly")
    assert list(df.columns) == ["date", "mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert len(df) == 2  # la section annuelle est ignorée
    assert list(df["date"]) == [pd.Timestamp("2010-01-31"), pd.Timestamp("2010-02-28")]
    assert df.loc[0, "mkt_rf"] == pytest.approx(-0.0336)


def test_missing_code_becomes_nan():
    df = parse_french_csv(MONTHLY, "monthly")
    assert np.isnan(df.loc[1, "rf"])


def test_daily_dates_and_column_names():
    df = parse_french_csv(DAILY_MOM, "daily")
    assert list(df.columns) == ["date", "mom"]
    assert df.loc[0, "date"] == pd.Timestamp("2010-01-04")


def test_frequency_mismatch_rejected():
    with pytest.raises(ValueError, match="format inattendu"):
        parse_french_csv(DAILY_MOM, "monthly")


def test_vintage():
    assert crsp_vintage(MONTHLY) == "202609"
    assert crsp_vintage("no vintage here") is None


def test_read_zip_csv_requires_single_csv():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F.csv", MONTHLY)
    assert read_zip_csv(buf.getvalue()).startswith("This file")
    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as z:
        z.writestr("a.csv", "x")
        z.writestr("b.csv", "y")
    with pytest.raises(ValueError, match="Un seul CSV"):
        read_zip_csv(buf2.getvalue())


def _daily_monthly():
    dates = pd.bdate_range("2019-01-01", "2019-02-28")
    daily = pd.DataFrame({"date": dates, "rf": 0.0001})  # arrondi grossier
    monthly = pd.DataFrame(
        {"date": [pd.Timestamp("2019-01-31"), pd.Timestamp("2019-02-28")], "rf": [0.0018, 0.0016]}
    )
    return daily, monthly


def test_precise_daily_rf_compounds_exactly_to_monthly():
    daily, monthly = _daily_monthly()
    daily["rf_precise"] = precise_daily_rf(daily, monthly)
    gap = compounding_gap(daily, monthly.assign(rf_precise=monthly["rf"]), "rf_precise")
    assert gap.abs().max() < 1e-12
    # Le RF arrondi, lui, ne compose pas vers le chiffre mensuel.
    assert compounding_gap(daily, monthly, "rf").abs().max() > 1e-4
