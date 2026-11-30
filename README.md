# Cross-sectional returns, volatility & portfolio construction — free data only

Research pipeline on US equities (S&P 500 historical constituents, 2010 →), built
exclusively on free data (SEC EDGAR XBRL, Yahoo Finance / Stooq, Kenneth French Data
Library, Open Source Asset Pricing), with strict point-in-time construction.

Research questions and methodology: see [`CADRAGE.md`](CADRAGE.md).
Data biases and their measurement: see [`docs/biais.md`](docs/biais.md).
Plain-language guide to the project and every concept (FR): see [`docs/guide.md`](docs/guide.md).

> Work in progress — phase 1 (data pipeline).

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then set SEC_USER_AGENT
pytest
```

## Layout

```
configs/            YAML configs (seeds, period, paths, API limits)
src/qcs/
  data/             download clients and point-in-time data construction
  features/         return predictors
  models/           ridge, LightGBM, neural nets
  volatility/       HAR, GARCH, ML / DL volatility forecasts
  portfolio/        decile and optimized portfolio construction
  backtest/         backtest engine with transaction costs
tests/
data/{raw,interim,processed}   not versioned; raw is write-once
docs/               research log, bias inventory
```
