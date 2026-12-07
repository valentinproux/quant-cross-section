import numpy as np
import pandas as pd

from qcs.report.build import fmt, macro_name, pct, table
from qcs.reproduce import compare


def test_numbers_are_formatted_for_latex():
    assert fmt(-0.123) == "$-$0.12"
    assert fmt(0.5, 1, sign=True) == "+0.5"
    assert fmt(float("nan")) == "--"
    assert pct(0.052) == "5.2\\%"
    # Les noms de macros LaTeX n'acceptent que des lettres.
    assert macro_name("LstmDM22") == "LstmDMtwotwo"
    t = table([["a", "1"]], ["x", "y"], "lr")
    assert t.startswith("\\begin{tabular}{lr}") and "a & 1 \\\\" in t


def test_compare_detects_identical_and_different_results(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    df = pd.DataFrame({"name": ["x", "y"], "v": [1.0, np.nan]})
    df.to_csv(a / "same.csv", index=False)
    df.to_csv(b / "same.csv", index=False)
    df.to_csv(a / "changed.csv", index=False)
    df.assign(v=[1.0 + 1e-6, np.nan]).to_csv(b / "changed.csv", index=False)
    df.to_csv(a / "missing.csv", index=False)
    res = {r["file"]: r for r in compare(a, b)}
    assert res["same.csv"]["status"] == "identique"
    assert res["changed.csv"]["status"] == "différent"
    assert np.isclose(res["changed.csv"]["max_abs_diff"], 1e-6)
    assert res["missing.csv"]["status"] == "absent"
