import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qcs.text.parse import chunks, clean, cosine_counts, parse, section, words


def test_clean_removes_markup_scripts_and_ixbrl_header():
    raw = (
        b"<html><style>.a{}</style><script>var x=1</script><ix:header>hidden</ix:header>"
        b"<!-- note --><p>Our&nbsp;Revenue</p><td>12,345</td>\n growth</html>"
    )
    assert clean(raw) == "our revenue 12,345 growth"
    assert words(clean(raw)) == ["our", "revenue", "growth"]


def _doc(body1a=600, body7=700):
    toc = "item 1a. risk factors 12 item 1b. unresolved item 7. md&a 40 item 7a. market risk "
    return (
        toc + "item 1a. risk factors " + "risk " * body1a + "item 1b. unresolved none "
        "item 7. discussion " + "sales " * body7 + "item 7a. market risk " + "rate " * 50
    )


def test_section_skips_table_of_contents():
    s = section(_doc(), "1a")
    assert s.count("risk") == 601 and "sales" not in s
    assert section(_doc(), "7").count("sales") == 700
    assert section(_doc(body1a=100), "1a") is None  # moins de 500 mots


def test_cosine_counts():
    a = {"x": 1, "y": 2}
    assert cosine_counts(a, a) == pytest.approx(1.0)
    assert cosine_counts(a, {"z": 3}) == 0.0
    assert np.isnan(cosine_counts(a, {}))
    assert parse(b"<p>a a b 7</p>")["counts"] == {"a": 2, "b": 1}


def test_chunks_limit_is_evenly_spaced():
    ws = [str(i) for i in range(1000)]
    assert len(chunks(ws)) == 5
    c = chunks(ws, limit=3)
    assert [x.split()[0] for x in c] == ["0", "400", "800"]


T = pd.Timestamp


def _inv():
    return pd.DataFrame(
        {
            "entity": 1, "cik": 1, "accn": ["a10", "a11", "a12", "a14"],
            "filed": pd.to_datetime(["2010-02-20", "2011-02-22", "2012-02-21", "2014-02-20"]),
            "available": pd.to_datetime(["2010-02-22", "2011-02-23", "2012-02-22", "2014-02-21"]),
        }
    )  # fmt: skip


def test_pairs_require_previous_report_in_window():
    from qcs.text.signals import pair_filings

    p = pair_filings(_inv()).set_index("accn")["prev_accn"]
    assert pd.isna(p["a10"]) and p["a11"] == "a10" and p["a12"] == "a11"
    assert pd.isna(p["a14"])  # dépôt précédent vieux de deux ans


def test_signal_uses_latest_available_report_and_expires():
    from qcs.text.signals import attach_signal

    pairs = _inv().assign(sim=[np.nan, 0.9, 0.5, np.nan])
    dates = pd.to_datetime(["2012-02-21", "2012-02-22", "2013-04-30", "2014-03-31"])
    panel = pd.DataFrame({"date": dates, "ticker": "A", "cik": 1})
    s = attach_signal(panel, pairs, "sim").tolist()
    assert s[0] == 0.9  # déposé le 21, disponible le 22 : pas encore utilisable
    assert s[1] == 0.5
    assert np.isnan(s[2])  # plus de 425 jours après le dépôt
    assert np.isnan(s[3])  # dernier rapport sans précédent : pas de repli sur l'ancien


def test_fama_macbeth_recovers_marginal_effect():
    from qcs.backtest.fama_macbeth import fama_macbeth

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"date": np.repeat(np.arange(60), 200), "x": rng.normal(size=12000)})
    d["z"] = 0.8 * d["x"] + 0.6 * rng.normal(size=12000)  # corrélé à x, sans effet propre
    d["y"] = 0.1 * d["x"] + rng.normal(size=12000)
    alone = fama_macbeth(d, "y", ["z"]).loc["z"]
    both = fama_macbeth(d, "y", ["z", "x"])
    assert alone["t"] > 5 and abs(both.loc["z", "t"]) < 3
    assert both.loc["x", "mean"] == pytest.approx(0.1, abs=0.03)
    # Un indicateur constant tous les mois n'est jamais estimé : NaN, sans erreur.
    const = fama_macbeth(d.assign(k=1.0), "y", ["x", "k"])
    assert np.isnan(const.loc["k", "t"]) and const.loc["k", "months"] == 0


CHECK = """
import numpy as np
from qcs.config import load_config
from qcs.text.embed import Embedder
d = load_config().paths.raw / "models" / "all-MiniLM-L6-v2"
t = ["the company faces intense competition", "we face strong competitors", "rainfall in peru"]
cpu = Embedder(d, "cpu").encode(t)
assert np.allclose(np.linalg.norm(cpu, axis=1), 1, atol=1e-5)
assert cpu[0] @ cpu[1] > 0.5 > cpu[0] @ cpu[2]
dev = Embedder(d).encode(t)
assert np.allclose(cpu, dev, atol=1e-3)
print("OK")
"""


@pytest.mark.slow
def test_embedder_is_sane_and_matches_cpu():
    res = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-1500:]
