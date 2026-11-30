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

## 2026-11-30 — Phase 1, étape 2 : client SEC

**Fait**
- `qcs.data.sec_client.SecClient` : `company_tickers`, `submissions`, `submissions_page`, `companyfacts`.
- Limite de débit par fenêtre glissante (8 req/s, sous la limite SEC de 10) ; retries avec backoff exponentiel et `Retry-After` sur 403/429/5xx ; pas de retry sur 404.
- Cache gzip versionné par date de téléchargement (`data/raw/sec/<YYYY-MM-DD>/`), en écriture unique, avec métadonnées (url, date, sha256). `pinned_snapshot` permet de rejouer un run hors ligne.
- 11 tests sans réseau ; un test réel marqué `network` (`pytest -m network`).

**Décisions**
- Le client ne fait aucun parsing : le JSON brut est conservé tel quel.
- Une réponse non JSON (page HTML d'erreur servie en 200) n'entre pas en cache.

**Risque de fuite signalé (étape 4)** : ne pas utiliser l'API `frames` ni une déduplication « dernière valeur », qui renvoient des chiffres révisés après coup. Le point-in-time sera reconstruit entrée par entrée, à partir de `filed` et `accn`.

**Prochaine étape** : table d'identifiants CIK ↔ tickers dans le temps (étape 3).
