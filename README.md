# What survives? Cross-sectional returns, volatility & portfolio construction — free data only

[![tests](https://github.com/valentinproux/quant-cross-section/actions/workflows/tests.yml/badge.svg)](https://github.com/valentinproux/quant-cross-section/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

A point-in-time research pipeline on S&P 500 constituents (2010 → 2025), built exclusively on
free data (SEC EDGAR, Yahoo Finance, Kenneth French Data Library). Every experiment was
pre-registered in the research log before its results were computed, and all 89 strategy
trials are kept in an append-only registry.

**Report (9 pages):** [`report/report.pdf`](report/report.pdf)

## Key findings

1. **Monthly returns: almost nothing survives.** Among eight classic signals, only operating
   profitability is positive net of costs (Sharpe 0.64 net of 20 bp, rank-IC t = 2.9), and its
   deflated Sharpe ratio falls to **0.43** once all 89 trials are counted. Ridge, LightGBM, an
   MLP, a cross-sectional attention network and 10-K text similarity add nothing.
2. **Volatility: machine learning works, but much of the gain is information.** A global LSTM
   beats a pooled HAR by 5 / 13 / 15 % in QLIKE at 1 / 5 / 22 days (Diebold-Mariano t from −8.7
   to −14). Giving the linear HAR the same intraday-range inputs recovers most of the gain at
   short horizons; the network keeps a genuine +9 % edge at 22 days.
3. **A better volatility forecast is not a better risk model.** Plugging LSTM forecasts into a
   factor risk model *worsens* the calibration of optimized portfolios: common risk dominates,
   and the optimizer exploits forecast noise.

![All registered trials: net Sharpe and deflated Sharpe](docs/figures/fig_trials.png)

*Left: net Sharpe of every registered trial. Right: deflated Sharpe ratio with the final
number of trials; none comes close to the 0.95 threshold.*

![QLIKE gain over HAR by horizon](docs/figures/fig_volatility.png)

## How it is built

- **Point-in-time everywhere.** Accounting data are dated by their SEC filing date (available
  the next trading day), every reported version is kept, and a truncation test recomputes all
  features after deleting the future: 0 differences on 10,444 rows.
- **Survivorship measured, not ignored.** Historical index membership, ticker → CIK mapping
  with ticker-reuse detection and 19 sourced CIK successions; free sources still lack prices
  for 37 % of index members at end-2009 (3 % at end-2025). See [`docs/biais.md`](docs/biais.md).
- **Pre-registration and a trial registry.** Each phase starts with a commit containing only
  the protocol, the trials to be counted and numbered expectations. Results are confronted with
  them, misses included. Post-hoc analyses are labelled as such.
- **Honest statistics.** Walk-forward with embargo and purged validation, transaction costs and
  delayed execution, Newey-West t-statistics, deflated Sharpe ratios, paired block-bootstrap
  intervals, Diebold-Mariano tests, Fama-MacBeth regressions for marginal contributions.
- **LLM features without look-ahead.** The language model only measures how similar two
  annual reports of the same firm are (never a judgment), a model-free control runs alongside,
  and conclusions are restricted to the months after the model's publication.
- **Reproducible.** Seeds, YAML configs, write-once raw cache, and `python -m qcs.reproduce`
  reruns any phase into a separate folder and compares every output file with `results/`
  (phases 2A and 2B: bit-for-bit identical). 146 fast tests run in CI.

## Results by phase

| Phase | Question | Main result |
|---|---|---|
| 1 | Point-in-time data | 77,175 stock-months, 0 look-ahead violations, market correlation 0.991 |
| 2A | Single signals | Only profitability survives costs; deflated Sharpe 0.43 (89 trials) |
| 2B | Ridge, LightGBM | Rank IC ≤ 0.008, turnover ≈ 2/month, negative net Sharpe |
| 2C | Optimized portfolios | Turnover ÷5-10, net Sharpe +0.20 on average, mostly to ≈ 0 |
| 3A | Volatility benchmarks | HAR robust; GARCH better at the median but fails on a few stocks |
| 3B | ML / DL volatility | LSTM −5 / −13 / −15 % QLIKE vs HAR, part of it from richer inputs |
| 3C | Vol. forecasts in the risk model | Calibration worse (mean \|bias − 1\| 0.18 → 0.24) |
| 4 | Deep learning on returns | MLP and attention: IC ≈ 0, net Sharpe −0.33 and −0.96 |
| 5 | 10-K text (LLM embeddings) | No marginal information: Fama-MacBeth t = 0.9 and −0.5 |

<details>
<summary>Phase-by-phase details</summary>

*Deflated Sharpe ratios below are those computed when each phase ran, with the number of trials
registered at that time; the report recomputes them with all 89 trials.*

**Phase 2A (single signals, 2011-2025, S&P 500)** — pre-registered expectations, append-only
trial registry, deflated Sharpe. Only operating profitability survives costs (rank IC t = 2.9,
FF5+momentum alpha 5.2%/yr, Sharpe 0.70 gross / 0.64 net of 20 bp), but its deflated Sharpe is
0.74 (16 trials): promising, not proven. Value, momentum, size and low volatility are flat or
negative; short-term reversal is wiped out by costs. Details: [`docs/journal.md`](docs/journal.md).

**Phase 2B (walk-forward models, 2013-2025)** — composite, ridge and LightGBM with annual
expanding-window retraining, 1-month embargo and purged internal validation. None adds value
net of costs (best: LightGBM, rank IC 0.008, t = 1.0); turnover ≈ 2 per month kills them,
while profitability alone keeps a 0.7 net Sharpe. With ~400 stocks per month and ICs around
0.01, hyperparameter selection is noise and combining signals dilutes the only useful one.

**Phase 2C (optimized portfolios, 2013-2025)** — the same pre-registered optimizer (FF6 factor
risk model, Grinold alphas, beta-neutral, 2% caps, 10% vol target, turnover penalty) applied
to all 11 previously registered signals, to avoid picking the winner after the fact.
Optimization cuts turnover by 5-10× for fast signals and raises net Sharpe by +0.20 on
average (7/11 improved), but mostly from negative to zero: it stops destroying value rather
than creating it. On profitability it slightly hurts (0.69 → 0.61 net). The factor risk
model underestimates realized risk (bias statistic 1.0-1.5: the optimizer's curse).

**Phase 2 conclusion** — on the S&P 500 with free data and realistic costs: only
profitability predicts returns net of costs, and it is not significant after correcting for
the 55 registered trials (deflated Sharpe ≤ 0.84); ML models add nothing; optimization
neutralizes losing strategies without creating performance.

**Phase 3A (volatility benchmarks, 548 stocks, 2013-2025)** — realized-variance targets at
1, 5 and 22 days, QLIKE and Diebold-Mariano tests. Log-volatility is mean-reverting with long
memory (d ≈ 0.33). HAR wins on average at 5 and 22 days, but GJR-GARCH is slightly better in
the median stock-year: GARCH models occasionally fail badly (stale prices, small caps) while
HAR never does. Two documented post-hoc amendments: the pre-registered Jensen correction was
wrong for log-χ² errors at 1 day (fixed with Duan's smearing), and robust (median) losses.

**Phase 3B (learned volatility models, 2013-2025)** — global LightGBM, LSTM and temporal
transformer (PyTorch), walk-forward with embargo, against pooled HAR (Duan). Deep learning
works here, unlike for returns: the LSTM beats HAR by 5% / 13% / 15% in QLIKE at 1, 5 and
22 days (Diebold-Mariano t from −8.7 to −14). A post-hoc decomposition shows much of the
gain comes from information (Garman-Klass intraday range) rather than the model: a linear
HAR with the same inputs recovers most of it at 1 and 5 days, while sequential networks keep
a genuine +7-9% edge at 22 days.

**Phase 3C (volatility forecasts in the portfolio risk model)** — scaling each stock's
specific variance by the LSTM (or HAR) 22-day forecast does *not* fix the risk model's
underestimation: calibration of optimized portfolios gets worse with the LSTM (mean
|bias − 1| 0.18 → 0.24), Sharpe unchanged. In a diversified portfolio, common (factor) risk
dominates and the optimizer exploits forecast fluctuations: a better single-stock forecast
does not make a better portfolio risk model. A pre-registered exact-equality check also
caught a reproducibility bug (hash-randomized `set` ordering), now fixed.

**Phase 4 (deep learning on returns, 2013-2025)** — MLP and cross-sectional attention
(5-seed ensembles, same inputs and walk-forward as 2B, block-bootstrap confidence intervals).
Neither predicts returns: rank IC −0.003 (t = −0.3) and −0.007 (t = −0.7), net Sharpe (VW
deciles) −0.33 [−0.76, 0.11] and −0.96 [−1.36, −0.35]. Validation losses are close to a
constant prediction. Scope: 8 features, about 400 large caps, one architecture per family.

**Phase 5 (10-K text, 2013-2025)** — "Lazy Prices": year-over-year similarity of annual
reports, 7,231 10-Ks from EDGAR. A model-free word-count control (T1) and sentence embeddings
of Items 1A and 7 (T2, `all-MiniLM-L6-v2`), with conclusions for T2 restricted to the 51
months after the model's release, to rule out a language model "knowing the future". Neither
adds information beyond the 8 classic signals: Fama-MacBeth t = 0.9 (T1) and −0.5 (T2); the
post-release window is underpowered, hence inconclusive. Best deflated Sharpe 0.16 (89 trials).

</details>

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
cp .env.example .env   # then set SEC_USER_AGENT (name + email, required by the SEC)
```

## Reproduce

```bash
python -m qcs.pipeline            # phase-1 data (~1h30 first run, cached afterwards)
python -m qcs.reproduce --list    # every phase, with indicative durations
python -m qcs.reproduce --only 2a 2b   # rerun into results_repro/ and compare with results/
python -m qcs.report.build        # figures and tables of the report, from results/
cd report && tectonic report.tex  # compile the PDF
pytest                            # fast tests; -m data / -m slow / -m network for the rest
```

Raw API responses are cached in dated snapshots under `data/raw` (write-once). Data files are
not versioned (size, and Yahoo's terms forbid redistribution); `results/` holds only derived
statistics and strategy returns.

## Layout

```
configs/            YAML config, sourced manual corrections, XBRL concept map
src/qcs/
  data/             download clients, point-in-time construction, panel checks
  features/         market and accounting features, panel assembly
  backtest/         backtest engine, metrics, trial registry, bootstrap, Fama-MacBeth
  models/           ridge, LightGBM, MLP and attention (walk-forward)
  portfolio/        factor risk model and optimizer
  volatility/       HAR, GARCH, LightGBM, LSTM, transformer forecasts
  text/             10-K download, parsing, text similarity signals
  report/           figures and tables of the report
  pipeline.py       phase-1 pipeline;  reproduce.py  all phases + comparison
results/            registered trials (registry.jsonl) and per-phase outputs
report/             report.tex, generated tables, figures, report.pdf
docs/               plain-language guide (FR), bias inventory, research log
tests/
```

## License

Code under the MIT license. Data are not redistributed: each source keeps its own terms.
