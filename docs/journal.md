# Journal de recherche

Chaque entrée : date, ce qui a été fait, décisions, prochaine étape.
Les essais de modèles y sont aussi consignés (registre anti-surapprentissage).

## 2026-11-30 — Phase 1, étape 1 : structure du dépôt

**Fait**
- Paquet `src/qcs/` avec les sous-modules `data`, `features`, `models`, `volatility`, `portfolio`, `backtest`.
- Config YAML (`configs/base.yaml`) chargée dans des dataclasses immuables et validées (`qcs.config`).
- `qcs.io.write_once` : écriture atomique, sans écrasement et en lecture seule, pour `data/raw`.
- `qcs.reproducibility.set_global_seed`.
- Environnement : Python 3.12 (venv), pandas, pyarrow, duckdb, requests ; pytest, ruff.

**Décisions**
- Espace de noms `qcs` plutôt que `src/data` en paquet de premier niveau : on évite les collisions (`import data`, `import models`).
- Tout `data/` est hors git : volume, et redistribution interdite par les conditions de Yahoo.
- Python 3.12 et non 3.15 : les roues de torch, lightgbm et cvxpy suivent les nouvelles versions de Python avec du retard.
- Dépendances ML, économétrie et optimisation regroupées en extras (`.[ml]`, `.[econ]`, `.[portfolio]`), installés à la phase concernée.

**Prochaine étape** : client SEC (étape 2).
