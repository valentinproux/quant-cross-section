"""Figures, tables and numbers of the report, read from results/ (never typed by hand).

Usage : python -m qcs.report.build
Outputs : report/figures/*.pdf (report), docs/figures/*.png (README),
report/generated/*.tex (LaTeX tables and \\newcommand macros).

Phase 6 runs no new experiment : every number comes from a registered trial or from
the descriptive outputs of phases 1 to 5.
"""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qcs.backtest.metrics import deflated_sharpe  # noqa: E402
from qcs.backtest.registry import Registry  # noqa: E402
from qcs.backtest.run_single_factors import RESULTS  # noqa: E402
from qcs.config import PROJECT_ROOT, load_config  # noqa: E402

log = logging.getLogger(__name__)

REPORT = PROJECT_ROOT / "report"
FIG_PDF = REPORT / "figures"
FIG_PNG = PROJECT_ROOT / "docs" / "figures"
GEN = REPORT / "generated"

FAMILY_LABELS = {
    "single_factor": "Single signals (2A)",
    "model": "ML models (2B)",
    "optimized": "Optimized (2C)",
    "vol_risk": "Vol. in risk model (3C)",
    "deep": "Deep learning (4)",
    "text": "10-K text (5)",
}
FEATURE_LABELS = {
    "size": "Size",
    "book_to_market": "Book-to-market",
    "op_profitability": "Operating profitability",
    "asset_growth": "Asset growth",
    "accruals": "Accruals",
    "momentum_12_1": "Momentum 12-1",
    "reversal_1m": "Reversal 1m",
    "volatility_3m": "Volatility 3m",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    }
)
COLORS = ["#1f4e79", "#c0504d", "#4f8f3a", "#8064a2", "#d68a1a", "#4bacc6"]


# ---------------------------------------------------------------- formatting


def fmt(x: float, digits: int = 2, sign: bool = False) -> str:
    """Number for LaTeX: minus sign in math mode, NaN as a dash."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return s.replace("-", "$-$")


def pct(x: float, digits: int = 1) -> str:
    return fmt(100 * x, digits) + "\\%"


def macro_name(key: str) -> str:
    """LaTeX macro names accept letters only."""
    digits = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    out = "".join(digits[int(c)] if c.isdigit() else c for c in key)
    return "".join(c for c in out if c.isalpha())


def save(fig, name: str) -> None:
    fig.savefig(FIG_PDF / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(FIG_PNG / f"{name}.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


def table(rows: list[list[str]], header: list[str], align: str) -> str:
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\"]
    lines.append("\\midrule")
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- data


TRIAL_TABLES = [
    "phase2a/single_factors", "phase2b/models", "phase2c/comparison",
    "phase3c/comparison", "phase4/models", "phase5/models",
]  # fmt: skip


def final_dsr(reg: pd.DataFrame) -> pd.DataFrame:
    """Deflated Sharpe of every trial recomputed with the final number of trials.

    The registry stores the DSR computed when each trial ran, with the trial count of the
    time (16 for phase 2A). The honest figure for the report uses all trials. Descriptive
    recomputation from stored statistics: no backtest is rerun.
    """
    cols = ["trial_id", "sr_monthly", "months", "skew", "kurt"]
    rows = pd.concat([pd.read_csv(RESULTS / f"{t}.csv") for t in TRIAL_TABLES])
    stats = rows.loc[rows["trial_id"].isin(reg["trial_id"]), cols].drop_duplicates("trial_id")
    if len(stats) != len(reg):
        raise ValueError(f"{len(reg)} registered trials, {len(stats)} with statistics")
    n, var = len(stats), float(stats["sr_monthly"].var())
    stats["dsr_final"] = [
        deflated_sharpe(x.sr_monthly, x.months, x.skew, x.kurt, n, var) for x in stats.itertuples()
    ]
    out = reg.merge(stats[["trial_id", "dsr_final", "sr_monthly", "months", "skew", "kurt"]],
                    on="trial_id")  # fmt: skip
    out.attrs["var_sr"] = var
    return out


def load() -> dict:
    r = {
        "a": pd.read_csv(RESULTS / "phase2a" / "single_factors.csv"),
        "french": pd.read_csv(RESULTS / "phase2a" / "french_comparison.csv"),
        "b": pd.read_csv(RESULTS / "phase2b" / "models.csv"),
        "c": pd.read_csv(RESULTS / "phase2c" / "comparison.csv"),
        "cal": pd.read_csv(RESULTS / "phase2c" / "calibration.csv"),
        "va": pd.read_csv(RESULTS / "phase3a" / "losses.csv"),
        "va_sum": pd.read_csv(RESULTS / "phase3a" / "analysis_summary.csv", index_col=0),
        "vb": pd.read_csv(RESULTS / "phase3b" / "losses.csv"),
        "vb_dm": pd.read_csv(RESULTS / "phase3b" / "diebold_mariano.csv"),
        "vb_gk": pd.read_csv(RESULTS / "phase3b" / "har_gk_posthoc.csv"),
        "vc": pd.read_csv(RESULTS / "phase3c" / "comparison.csv"),
        "d": pd.read_csv(RESULTS / "phase4" / "models.csv"),
        "d_ci": pd.read_csv(RESULTS / "phase4" / "confidence_intervals.csv"),
        "t": pd.read_csv(RESULTS / "phase5" / "models.csv"),
        "t_fm": pd.read_csv(RESULTS / "phase5" / "fama_macbeth.csv"),
        "t_ic": pd.read_csv(RESULTS / "phase5" / "ic.csv"),
        "t_ci": pd.read_csv(RESULTS / "phase5" / "confidence_intervals.csv"),
        "t_corr": pd.read_csv(RESULTS / "phase5" / "signal_correlations.csv", index_col=0),
        "registry": final_dsr(Registry(RESULTS / "registry.jsonl").results()),
    }
    return r


# ---------------------------------------------------------------- figures


def fig_trials(reg: pd.DataFrame) -> None:
    """Every registered trial: net Sharpe and deflated Sharpe, by family."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    fams = list(FAMILY_LABELS)
    rng = np.random.default_rng(0)
    for k, fam in enumerate(fams):
        g = reg[reg["family"] == fam]
        y = k + rng.uniform(-0.18, 0.18, len(g))
        axes[0].scatter(g["sharpe_net_20bps"], y, s=14, color=COLORS[k], alpha=0.8)
        axes[1].scatter(g["dsr_final"], y, s=14, color=COLORS[k], alpha=0.8)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[1].axvline(0.95, color="black", lw=0.8, ls="--")
    axes[1].text(0.94, len(fams) - 0.6, "significance\nthreshold 0.95", ha="right", fontsize=7)
    axes[0].set_yticks(range(len(fams)), [FAMILY_LABELS[f] for f in fams])
    axes[0].set_xlabel("Annualized Sharpe, net of 20 bp")
    axes[1].set_xlabel(f"Deflated Sharpe ratio ({len(reg)} trials)")
    axes[1].set_xlim(-0.02, 1.0)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    save(fig, "fig_trials")


def fig_cumulative() -> None:
    """Value-weighted decile long-short, net of 20 bp, from 2013-01 formations."""
    a = pd.read_parquet(RESULTS / "phase2a" / "returns.parquet")
    b = pd.read_parquet(RESULTS / "phase2b" / "returns.parquet")
    d = pd.read_parquet(RESULTS / "phase4" / "returns.parquet")
    t = pd.read_parquet(RESULTS / "phase5" / "returns.parquet")
    series = {
        "Operating profitability (2A)": a[("op_profitability", "value", "net_20bps")],
        "LightGBM (2B)": b[("lightgbm", "value", "net_20bps")],
        "Ridge (2B)": b[("ridge", "value", "net_20bps")],
        "MLP (4)": d[("mlp", "value", "net_20bps")],
        "Cross-sectional attention (4)": d[("attention", "value", "net_20bps")],
        "10-K embeddings T2 (5)": t[("t2", "value", "net_20bps")],
    }
    start = b.index[0]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for k, (name, s) in enumerate(series.items()):
        s = s[s.index >= start].fillna(0.0)
        ax.plot(s.index, (1 + s).cumprod(), label=name, color=COLORS[k], lw=1.3)
    ax.axhline(1, color="black", lw=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_yticks([0.2, 0.3, 0.5, 1, 2, 3])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig_cumulative")


def fig_volatility(vb: pd.DataFrame, gk: pd.DataFrame) -> None:
    """QLIKE improvement over pooled HAR (Duan), by horizon."""
    models = [
        ("lightgbm", "LightGBM"),
        ("lstm", "LSTM"),
        ("transformer", "Transformer"),
        ("gjr", "GJR-GARCH"),
    ]
    hs = [1, 5, 22]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    width = 0.17
    for k, (m, label) in enumerate(models):
        v = [vb.loc[(vb["h"] == h) & (vb["model"] == m), "gain_vs_bench_pct"].item() for h in hs]
        ax.bar(np.arange(3) + (k - 2) * width, v, width, label=label, color=COLORS[k])
    hgk = [gk.loc[(gk["h"] == h) & (gk["model"] == "har_gk_duan"), "gain_vs_har_pct"].item()
           for h in hs]  # fmt: skip
    ax.bar(np.arange(3) + 2 * width, hgk, width, label="HAR + Garman-Klass (post hoc)",
           color="white", edgecolor=COLORS[0], hatch="///")  # fmt: skip
    gjr = models.index(("gjr", "GJR-GARCH"))
    for i, h in enumerate(hs):
        v = vb.loc[(vb["h"] == h) & (vb["model"] == "gjr"), "gain_vs_bench_pct"].item()
        if v < -20:  # barre coupée : on écrit la valeur
            ax.text(i + (gjr - 2) * width, -19.5, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7, color="white")  # fmt: skip
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(3), [f"{h} day{'s' if h > 1 else ''}" for h in hs])
    ax.set_ylabel("QLIKE gain vs HAR (%)")
    ax.set_ylim(-20, 20)
    ax.legend(fontsize=7, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.0))
    save(fig, "fig_volatility")


def fig_survivorship() -> None:
    cfg = load_config()
    cov = pd.read_csv(cfg.paths.interim / "prices" / "coverage_by_year.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(cov["year"], 100 * cov["coverage"], marker="o", ms=3, color=COLORS[0])
    ax.set_ylim(50, 100)
    ax.set_ylabel("Members with usable prices (%)")
    ax.set_xlabel("Year-end S&P 500 snapshot")
    save(fig, "fig_survivorship")


def fig_calibration(vc: pd.DataFrame) -> None:
    """Bias statistic (realized / predicted vol) of optimized portfolios, by risk model."""
    p = vc.pivot(index="signal", columns="variant", values="bias")
    order = p.sort_values("R0").index
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    y = np.arange(len(order))
    for k, (v, label) in enumerate(
        [("R0", "Factor model"), ("R2", "+ HAR specific vol"), ("R1", "+ LSTM specific vol")]
    ):
        ax.scatter(p.loc[order, v], y, s=16, color=COLORS[k], label=label, zorder=3)
    ax.axvline(1, color="black", lw=0.8)
    labels = {**FEATURE_LABELS, "composite": "Composite", "ridge": "Ridge", "lightgbm": "LightGBM"}
    ax.set_yticks(y, [labels[s] for s in order], fontsize=7)
    ax.set_xlabel("Bias statistic (1 = calibrated)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_calibration")


# ---------------------------------------------------------------- tables


def tab_single(a: pd.DataFrame, dsr: pd.Series) -> str:
    """dsr : final deflated Sharpe by trial_id."""
    v = a[a["weighting"] == "value"].set_index("feature")
    e = a[a["weighting"] == "equal"].set_index("feature")
    rows = []
    for f, label in FEATURE_LABELS.items():
        rows.append([
            label, fmt(v.loc[f, "ic_mean"], 3), fmt(v.loc[f, "ic_t"], 1),
            fmt(v.loc[f, "sharpe"]), fmt(v.loc[f, "sharpe_net_20bps"]),
            fmt(e.loc[f, "sharpe_net_20bps"]), fmt(v.loc[f, "alpha_t"], 1),
            fmt(v.loc[f, "traded_mean"]), fmt(dsr[v.loc[f, "trial_id"]]),
        ])  # fmt: skip
    head = ["Signal", "IC", "$t$", "SR gross", "SR net", "SR net EW", "$t_\\alpha$",
            "Turnover", "DSR"]  # fmt: skip
    return table(rows, head, "lrrrrrrrr")


def tab_models(b, c, d, t, t_ic, dsr: pd.Series) -> str:
    """Best final DSR over the constructions of each model."""
    rows = []

    def best(prefix: str) -> str:
        return fmt(dsr[dsr.index.str.startswith(prefix)].max())

    bv = b.set_index(["model", "weighting"])
    for m, label in [("composite", "Composite"), ("ridge", "Ridge"), ("lightgbm", "LightGBM")]:
        opt = c[(c["signal"] == m) & (c["construction"] == "optimized")]
        k1 = opt[opt["trial_id"].str.contains("-k1-")].iloc[0]
        rows.append([
            label + " (2B)", fmt(bv.loc[(m, "value"), "ic_mean"], 3),
            fmt(bv.loc[(m, "value"), "ic_t"], 1), fmt(bv.loc[(m, "equal"), "sharpe_net_20bps"]),
            fmt(bv.loc[(m, "value"), "sharpe_net_20bps"]), fmt(k1["sharpe_net_20bps"]),
            fmt(bv.loc[(m, "value"), "traded_mean"]),
            best(f"2B-{m}-"),
        ])  # fmt: skip
    dv = d.set_index(["model", "construction"])
    for m, label in [("mlp", "MLP (4)"), ("attention", "Attention (4)")]:
        rows.append([
            label, fmt(dv.loc[(m, "value"), "ic_mean"], 3), fmt(dv.loc[(m, "value"), "ic_t"], 1),
            fmt(dv.loc[(m, "equal"), "sharpe_net_20bps"]),
            fmt(dv.loc[(m, "value"), "sharpe_net_20bps"]),
            fmt(dv.loc[(m, "optimized"), "sharpe_net_20bps"]),
            fmt(dv.loc[(m, "value"), "traded_mean"]), best(f"4-{m}-"),
        ])  # fmt: skip
    tv = t.set_index(["signal", "construction"])
    for s, label in [("t1", "10-K words T1 (5)"), ("t2", "10-K embeddings T2 (5)")]:
        rows.append([
            label,
            fmt(t_ic.set_index(["signal", "period"]).loc[(s, "all"), "ic"], 3),
            fmt(t_ic.set_index(["signal", "period"]).loc[(s, "all"), "t"], 1),
            fmt(tv.loc[(s, "equal"), "sharpe_net_20bps"]),
            fmt(tv.loc[(s, "value"), "sharpe_net_20bps"]),
            fmt(tv.loc[(s, "optimized"), "sharpe_net_20bps"]),
            fmt(tv.loc[(s, "value"), "traded_mean"]), best(f"5-{s}-"),
        ])  # fmt: skip
    head = ["Model", "IC", "$t$", "SR net EW", "SR net VW", "SR net opt.", "Turnover",
            "best DSR"]  # fmt: skip
    return table(rows, head, "lrrrrrrr")


def tab_vol(va, vb, dm) -> str:
    names = [
        ("naive", "Random walk"),
        ("garch", "GARCH(1,1)"),
        ("gjr", "GJR-GARCH"),
        ("har_pooled_duan", "HAR, pooled (benchmark)"),
        ("lightgbm", "LightGBM"),
        ("lstm", "LSTM"),
        ("transformer", "Transformer"),
    ]
    rows = []
    for m, label in names:
        row = [label]
        for h in (1, 5, 22):
            src = va if m == "garch" else vb
            q = src.loc[(src["h"] == h) & (src["model"] == m), "qlike"].item()
            row.append(fmt(q, 3))
            sel = dm[(dm["h"] == h) & (dm["model"] == m) & (dm["loss"] == "qlike")]
            row.append(fmt(sel["t"].item(), 1) if len(sel) else "")
        rows.append(row)
    head = ["Model", "1d", "DM $t$", "5d", "DM $t$", "22d", "DM $t$"]
    return table(rows, head, "lrrrrrr")


def tab_text(fm, ic) -> str:
    rows = []
    for s, label in [("t1", "T1, word counts"), ("t2", "T2, embeddings")]:
        for p, plabel in [("all", "2013--2025 (155 m.)"), ("contaminated", "before 2021-09"),
                          ("clean", "2021-09 onwards (51 m.)")]:  # fmt: skip
            i = ic[(ic["signal"] == s) & (ic["period"] == p)].iloc[0]
            f = fm[(fm["signal"] == s) & (fm["period"] == p)].set_index("spec")
            rows.append([
                label if p == "all" else "", plabel, fmt(i["ic"], 4), fmt(i["t"], 2),
                fmt(f.loc["with_controls", "mean"], 4), fmt(f.loc["with_controls", "t"], 2),
            ])  # fmt: skip
    head = ["Signal", "Period", "IC", "$t$", "FM coef.", "FM $t$"]
    return table(rows, head, "llrrrr")


# ---------------------------------------------------------------- macros


def macros(r: dict) -> str:
    a, b, c, d, t, reg = r["a"], r["b"], r["c"], r["d"], r["t"], r["registry"]
    prof_id = "2A-op_profitability-value-v1"
    m: dict[str, str] = {}
    av = a.set_index(["feature", "weighting"])
    prof = av.loc[("op_profitability", "value")]
    assert prof["trial_id"] == prof_id
    m["NTrials"] = str(len(reg))
    m["ProfICt"] = fmt(prof["ic_t"], 1)
    m["ProfIC"] = fmt(prof["ic_mean"], 3)
    m["ProfSRnet"] = fmt(prof["sharpe_net_20bps"])
    m["ProfSRgross"] = fmt(prof["sharpe"])
    m["ProfAlpha"] = pct(prof["alpha_annual"])
    m["ProfAlphat"] = fmt(prof["alpha_t"], 1)
    m["ProfDSR"] = fmt(prof["dsr"])
    m["BestDSRrun"] = fmt(reg["dsr"].max())
    m["BestDSRall"] = fmt(reg["dsr_final"].max())
    m["BestDSRid"] = reg.loc[reg["dsr_final"].idxmax(), "trial_id"].replace("_", "\\_")
    m["ProfDSRfinal"] = fmt(reg.set_index("trial_id").loc[prof["trial_id"], "dsr_final"])
    # Profitability alone (2B reference, never registered) deflated with the final count.
    po = b[(b["model"] == "profitability_only") & (b["weighting"] == "value")].iloc[0]
    m["ProfOnlyDSRfinal"] = fmt(
        deflated_sharpe(
            po["sr_monthly"], po["months"], po["skew"], po["kurt"], len(reg), reg.attrs["var_sr"]
        )
    )
    m["NDSRaboveHalf"] = str(int((reg["dsr_final"] > 0.5).sum()))
    m["ShareNegNet"] = pct((reg["sharpe_net_20bps"] < 0).mean(), 0)
    prof_b = b[b["model"] == "profitability_only"].set_index("weighting")
    m["ProfOnlyDSR"] = fmt(prof_b["dsr"].max())
    bv = b.set_index(["model", "weighting"])
    m["LgbIC"] = fmt(bv.loc[("lightgbm", "value"), "ic_mean"], 3)
    m["LgbICt"] = fmt(bv.loc[("lightgbm", "value"), "ic_t"], 1)
    m["ModelTurnover"] = fmt(b[b["model"] != "profitability_only"]["traded_mean"].mean(), 1)
    # 2C : decile vs optimized (kappa = 1), all 11 signals.
    dec = c[c["construction"] == "deciles_vw"].set_index("signal")["sharpe_net_20bps"]
    opt = c[c["trial_id"].fillna("").str.contains("-k1-")].set_index("signal")
    gain = opt["sharpe_net_20bps"] - dec.reindex(opt.index)
    m["OptGain"] = fmt(gain.mean(), 2, sign=True)
    m["OptImproved"] = f"{int((gain > 0).sum())}/{len(gain)}"
    m["OptProfSR"] = fmt(opt.loc["op_profitability", "sharpe_net_20bps"])
    m["DecProfSR"] = fmt(dec.loc["op_profitability"])
    turn = dec.index.map(lambda s: c[(c["signal"] == s) & (c["construction"] == "deciles_vw")]
                         ["traded_mean"].item())  # fmt: skip
    m["DecTurnRev"] = fmt(turn[list(dec.index).index("reversal_1m")])
    m["OptTurnRev"] = fmt(opt.loc["reversal_1m", "traded_mean"])
    # Biais des portefeuilles optimisés (R0 = modèle factoriel de 2C), pas l'annexe déciles.
    r0 = r["vc"][r["vc"]["variant"] == "R0"]["bias"]
    m["BiasMin"], m["BiasMax"] = fmt(r0.min()), fmt(r0.max())
    # 3A
    s = r["va_sum"]
    m["LongMemD"] = fmt(s.loc["d_long_memory", "median_stocks"])
    # 3B
    vb = r["vb"].set_index(["h", "model"])
    for h, w in [(1, "One"), (5, "Five"), (22, "TwentyTwo")]:
        m[f"Lstm{w}"] = fmt(vb.loc[(h, "lstm"), "gain_vs_bench_pct"], 1)
        dm = r["vb_dm"]
        sel = dm[(dm["h"] == h) & (dm["model"] == "lstm") & (dm["loss"] == "qlike")]
        m[f"LstmDM{w}"] = fmt(sel["t"].item(), 1)
        gk = r["vb_gk"].set_index(["h", "model"])
        m[f"LstmOverGK{w}"] = fmt(gk.loc[(h, "lstm"), "gain_vs_har_gk_pct"], 1)
        m[f"HarGK{w}"] = fmt(gk.loc[(h, "har_gk_duan"), "gain_vs_har_pct"], 1)
    # 3C
    vc = r["vc"]
    err = vc.assign(e=(vc["bias"] - 1).abs()).groupby("variant")["e"].mean()
    m["CalErrRzero"], m["CalErrLstm"], m["CalErrHar"] = (fmt(err[v]) for v in ("R0", "R1", "R2"))
    # 4
    dv = d.set_index(["model", "construction"])
    ci = r["d_ci"]
    for mod, w in [("mlp", "Mlp"), ("attention", "Att")]:
        m[f"{w}IC"] = fmt(dv.loc[(mod, "value"), "ic_mean"], 3)
        m[f"{w}ICt"] = fmt(dv.loc[(mod, "value"), "ic_t"], 1)
        row = ci[(ci["model"] == mod) & (ci["stat"] == "sharpe_net")
                 & (ci["construction"] == "value") & ci["vs"].isna()].iloc[0]  # fmt: skip
        m[f"{w}SR"] = fmt(row["estimate"])
        m[f"{w}SRlo"], m[f"{w}SRhi"] = fmt(row["lo"]), fmt(row["hi"])
    # 5
    fm = r["t_fm"]
    for s, w in [("t1", "One"), ("t2", "Two")]:
        sel = fm[(fm["signal"] == s) & (fm["spec"] == "with_controls")].set_index("period")
        m[f"TextFMt{w}"] = fmt(sel.loc["all", "t"], 2)
        m[f"TextFMclean{w}"] = fmt(sel.loc["clean", "t"], 2)
        ids = t.loc[t["signal"] == s, "trial_id"]
        m[f"TextDSR{w}"] = fmt(reg.set_index("trial_id").loc[ids, "dsr_final"].max())
    m["TextCorr"] = fmt(r["t_corr"].loc["t1", "t2"])
    m["TextMaxCorr"] = fmt(r["t_corr"].drop(["t1", "t2"]).abs().max().max())
    fr = r["french"].set_index("feature")
    m["FrenchProfCorr"] = fmt(fr.loc["op_profitability", "correlation"])
    m["FrenchBMdiff"] = pct(fr.loc["book_to_market", "diff_mean_annual"])
    m["FrenchBMt"] = fmt(fr.loc["book_to_market", "diff_t"], 1)
    lines = [f"\\newcommand{{\\{macro_name(k)}}}{{{v}}}" for k, v in sorted(m.items())]
    return "% Generated by python -m qcs.report.build -- do not edit.\n" + "\n".join(lines) + "\n"


def tab_trials(reg: pd.DataFrame) -> str:
    rows = []
    for _, g in reg.groupby("family", sort=False):
        for x in g.itertuples():
            rows.append([x.trial_id.replace("_", "\\_"), fmt(x.sharpe_net_20bps),
                         fmt(x.dsr_final)])  # fmt: skip
    half = (len(rows) + 1) // 2
    left, right = rows[:half], rows[half:] + [["", "", ""]] * (2 * half - len(rows))
    merged = [lr + rr for lr, rr in zip(left, right, strict=True)]
    head = ["Trial", "SR net", "DSR"] * 2
    return table(merged, head, "lrr|lrr")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for p in (FIG_PDF, FIG_PNG, GEN):
        p.mkdir(parents=True, exist_ok=True)
    r = load()
    fig_trials(r["registry"])
    fig_cumulative()
    fig_volatility(r["vb"], r["vb_gk"])
    fig_survivorship()
    fig_calibration(r["vc"])
    dsr = r["registry"].set_index("trial_id")["dsr_final"]
    outputs = {
        "numbers.tex": macros(r),
        "tab_single.tex": tab_single(r["a"], dsr),
        "tab_models.tex": tab_models(r["b"], r["c"], r["d"], r["t"], r["t_ic"], dsr),
        "tab_vol.tex": tab_vol(r["va"], r["vb"], r["vb_dm"]),
        "tab_text.tex": tab_text(r["t_fm"], r["t_ic"]),
        "tab_trials.tex": tab_trials(r["registry"]),
    }
    for name, text in outputs.items():
        (GEN / name).write_text(text)
    log.info("Figures : %s ; tables : %s", sorted(p.name for p in FIG_PDF.glob("*.pdf")),
             sorted(outputs))  # fmt: skip


if __name__ == "__main__":
    main()
