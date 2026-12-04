# Cross-sectional returns, volatility & portfolio construction — free data only

Research pipeline on US equities (S&P 500 historical constituents, 2010 → 2025), built
exclusively on free data (SEC EDGAR XBRL, Yahoo Finance, Kenneth French Data Library,
Open Source Asset Pricing), with strict point-in-time construction.

- Research questions and methodology: [`CADRAGE.md`](CADRAGE.md)
- Data biases, measured and documented: [`docs/biais.md`](docs/biais.md)
- Plain-language guide to the project and every concept (FR): [`docs/guide.md`](docs/guide.md)
- Research log: [`docs/journal.md`](docs/journal.md)

## Status

**Phase 1 (data) — complete.** Daily and monthly panels, validated by look-ahead tests.

| | |
|---|---|
| Universe | Historical S&P 500 membership (1996 → 2026), 877 membership intervals over 2009-2025 |
| Identifiers | Ticker → SEC CIK over time, with ticker-reuse detection and 19 sourced CIK successions (e.g. Google → Alphabet) |
| Prices | 2.68 M daily rows (Yahoo), total returns, split-unadjusted historical prices, two-stage identity check (dates, liquidity) |
| Fundamentals | 1.2 M SEC XBRL facts, **every reported version kept**, available from the trading day after filing |
| Factors | Fama-French 5 factors + momentum (CRSP vintage 202609), rounding-corrected daily risk-free rate |
| Monthly panel | 77,175 rows (Dec 2009 → Nov 2025), 8 features, next-month targets |
| Daily panel | 1.70 M rows |

**Look-ahead tests** (see [`docs/biais.md`](docs/biais.md) §8):
- truncation test: features recomputed after deleting all data posterior to the formation
  date are identical on 24 random dates (0 differences on 10,444 rows);
- no accounting figure available after the formation date (0 violations on 77,175 rows);
- value-weighted return of the panel vs the Fama-French market: correlation 0.991.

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

**Main data limitation**: survivorship. Free sources have no prices for delisted firms:
37% of index members lack usable prices at end-2009, 3% at end-2025. Measured by year and
to be quantified against full-universe academic portfolios in phase 2.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then set SEC_USER_AGENT (name + email, required by the SEC)
```

## Reproduce

```bash
python -m qcs.pipeline       # full phase-1 pipeline (~1h30 first run, cached afterwards)
pytest                       # unit tests
pytest -m data               # checks on the built panels
```

Raw API responses are cached in dated snapshots under `data/raw` (write-once). Data files
are not versioned (size, and Yahoo's terms forbid redistribution).

## Layout

```
configs/            YAML config, sourced manual corrections, XBRL concept map
src/qcs/
  data/             download clients, point-in-time construction, panel checks
  features/         market and accounting features, panel assembly
  models/           (phase 2+) ridge, LightGBM, neural nets
  text/             (phase 5) 10-K download, parsing, text similarity signals
  volatility/       (phase 3) HAR, GARCH, ML / DL volatility forecasts
  portfolio/        (phase 2) decile and optimized portfolio construction
  backtest/         (phase 2) backtest engine with transaction costs
  pipeline.py       one-command phase-1 pipeline
tests/
data/{raw,interim,processed}   not versioned; raw is write-once
docs/               guide, bias inventory, research log
```
