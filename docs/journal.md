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

## 2026-11-30 — Phase 1, étapes 3 + 5 : univers S&P 500 et identifiants

**Fait**
- `qcs.data.universe` : téléchargement de la composition historique du S&P 500 (fja05680/sp500, MIT, figée au commit `a2430f2`), format long (date, ticker), intervalles d'appartenance [start, end), `members_on(date)` sans fuite.
- `qcs.data.identifiers` : table ticker → CIK par intervalle, avec validation par les dépôts 10-K/10-Q pendant l'intervalle, des corrections manuelles sourcées (`configs/ticker_overrides.csv`) et un rapport de couverture.
- `python -m qcs.data.build_identifiers` : pipeline complet (≈ 6 min au premier lancement, puis tout vient du cache).
- 16 nouveaux tests (36 au total).

**Résultats**
- 877 intervalles dans la fenêtre 2009 → 2025 : 604 résolus, 29 rejetés (tickers réutilisés), 244 non résolus.
- Couverture : 64 % des membres en 2009 → 98 % en 2025 (signature du biais de survie, voir `docs/biais.md`).

**Décisions**
- Étapes 3 et 5 fusionnées : impossible de savoir quels tickers traduire sans l'univers.
- Intervalles recalculés depuis la donnée brute plutôt que repris du fichier dérivé du dépôt source.
- La correspondance SEC actuelle sert à *identifier* les sociétés, jamais à *choisir* l'univers.
- Fenêtre d'étude élargie d'un an avant 2010 (historique nécessaire au momentum 12-1).

**Constaté** : la liste source contient des tickers renommés après coup (`AABA` dès 2015 au lieu de `YHOO`).

**Prochaine étape** : résoudre les 273 intervalles restants (méthode à choisir), puis les fondamentaux XBRL (étape 4).

## 2026-11-30 — Disponibilité des prix et correction du contrôle d'identité

**Fait**
- Sondage de Yahoo sur les 853 tickers de l'univers (données mensuelles légères) : 650 répondent, 203 renvoient une erreur 404.
- Correction du contrôle ticker → CIK : activité exigée au début ET à la fin de l'intervalle. Nouveaux chiffres : 584 résolus, 49 rejetés, 244 non résolus.
- 2 nouveaux tests (38 au total).

**Constats**
- Yahoo n'a aucun prix pour les sociétés disparues : 35 % de l'univers manque en 2009, 2 % en 2025.
- Les sociétés sans CIK sont presque exactement celles sans prix : résoudre leurs CIK est inutile tant qu'on n'a pas d'autre source de prix.
- Un ticker réutilisé renvoie les prix de la nouvelle société (`S` → SentinelOne, `FB` → un produit coté en 2025).
- Stooq bloque désormais les téléchargements automatiques.
- Bug trouvé grâce aux prix partiels : `IR`, `FOX`, `FOXA` étaient associés au mauvais CIK.
- Une vingtaine de rejets sont des réorganisations en holding (Google → Alphabet…) : même entreprise, nouveau CIK. Il faudra une table de successions avant l'étape 4.

**Leçon** : croiser deux sources indépendantes (SEC et Yahoo) a révélé une erreur qu'aucune des deux ne montrait seule.

**Prochaine étape** : plan de l'étape 6 (prix quotidiens) à valider.

## 2026-11-30 — Phase 1, étape 6 : prix quotidiens

**Fait**
- `qcs.data.http` : limiteur, retries et cache par snapshot factorisés (partagés par les clients SEC et Yahoo).
- `qcs.data.yahoo_client` : API chart de Yahoo, 1 requête/s, réponses « pas de données » mises en cache.
- `qcs.data.prices` : lecture des réponses, rendement total, cours réel d'époque (`close_raw`), contrôle d'identité par les dates (`price_validity`) puis par la liquidité (`flag_illiquid`).
- `qcs.data.price_quality` : jours manquants, sauts, cours figés, OHLC incohérents, recoupement avec `adjclose`.
- `python -m qcs.data.build_prices` : 854 tickers, 2,68 M lignes, 74 Mo en cache brut (≈ 25 min au premier lancement).
- 14 nouveaux tests (52 au total).

**Décisions**
- Client maison plutôt que `yfinance` : même cache, même traçabilité que la SEC.
- Rendement total calculé nous-mêmes : (close + dividende) / close de la veille − 1, la définition de CRSP. On le recoupe avec `adjclose`.
- Conventions Yahoo vérifiées sur AAPL (split 4:1 du 31/08/2020) : `close`, dividendes et volumes sont ajustés des splits. Le cours réel d'époque (`close_raw`), indispensable pour la taille, est reconstruit en défaisant les splits postérieurs.
- Seuil de liquidité de 5 M$/jour (médiane) pour écarter les séries d'une autre société. C'est une heuristique, choisie d'après la distribution observée.

**Constats** : voir `docs/biais.md` §4. Couverture : 63 % en 2009, 97 % en 2025. Yahoo efface l'historique dès la radiation : la date de téléchargement change l'échantillon.

**Prochaine étape** : facteurs Fama-French (étape 7), puis table des successions de CIK et fondamentaux XBRL (étape 4).

## 2026-11-30 — Phase 1, étape 7 : facteurs Fama-French

**Fait**
- `qcs.data.french` : téléchargement (cache daté, zip brut conservé), lecture robuste du format French (première section seulement, % → décimales, −99,99 → NaN, mois datés au dernier jour), version CRSP enregistrée.
- `python -m qcs.data.build_factors` : 5 facteurs + momentum, quotidiens et mensuels (1963 → 2026-09-30, version CRSP 202609), plus les contrôles de cohérence dans `checks.json`.
- 7 nouveaux tests (59 au total).

**Constats**
- Le RF quotidien publié est arrondi à 0,01 % (3 valeurs possibles) : jusqu'à 22 % d'erreur relative mensuelle. Ajout de `rf_precise`, recalculé à partir du RF mensuel (connu en début de mois, donc sans fuite).
- SPY (Yahoo) face au marché de French (CRSP) : corrélation 0,995, écart −0,29 %/an, tracking error 1,9 %/an. Deux sources indépendantes concordent.

**Décisions**
- Garder `rf` (publié) et `rf_precise` ; utiliser `rf_precise` pour nos rendements en excès quotidiens.
- Open Source Asset Pricing reporté à la phase 2 (comparaison des signaux).

**Prochaine étape** : table des successions de CIK, puis fondamentaux XBRL (étape 4).

## 2026-11-30 — Phase 1, étape 4 (partie A) : successions de CIK

**Fait**
- `configs/cik_successions.csv` : 19 successions vérifiées sur EDGAR (nom du prédécesseur, rapports jusqu'à la date du 8-K12B). Chaîne à deux maillons pour AVGO (Avago → Broadcom Ltd → Broadcom Inc).
- La table ticker → CIK découpe chaque intervalle aux dates de succession ; chaque morceau est validé par les dépôts de son propre CIK. Résultat : 36 morceaux résolus au lieu de 19 rejets.
- `CCEP` traité par une correction manuelle (période entièrement sous Coca-Cola Enterprises).
- `configs/price_overrides.csv` : Yahoo `DD` avant 2017-09 = historique de Dow Chemical. L'intervalle DuPont est forcé en `other_company`.
- 6 nouveaux tests (65 au total).

**Leçon** : vérifier un cas à la main contre un chiffre connu (le cours de clôture d'une date précise) a révélé une erreur qu'aucun contrôle automatique ne pouvait détecter.

**Prochaine étape** : fondamentaux XBRL (partie B).

## 2026-11-30 — Phase 1, étape 4 (partie B) : fondamentaux XBRL

**Fait**
- `configs/xbrl_concepts.yaml` : 10 concepts (bilan et flux), avec leurs étiquettes de repli par ordre de préférence.
- `qcs.data.fundamentals` : table longue de toutes les versions de chaque chiffre, date de disponibilité = séance suivant le dépôt, requête `as_of` (période la plus récente, version la plus récente disponible, étiquette la plus prioritaire), union des CIK d'une succession, mesure des retraitements.
- `python -m qcs.data.build_fundamentals` : 604 CIK, 1,2 M lignes, 200 Mo de cache SEC (≈ 20 min au premier lancement).
- 10 nouveaux tests (75 au total), dont le cas Apple 2008 (avant/après le 10-K/A) et le dépôt du vendredi soir.

**Constats** (détails dans `docs/biais.md` §6)
- Flux annuels quasi absents en 2009 (XBRL obligatoire seulement depuis mi-2009) : les features comptables ne sont fiables qu'à partir de 2011.
- 5 à 16 % des périodes sont révisées selon le concept, 2 à 9 % de plus de 1 %.
- Repli `SalesRevenueGoodsNet` ajouté après mesure : couverture du chiffre d'affaires 2015 de 83 % à 92 %.

**Décisions**
- Flux en exercices complets uniquement (version 1), comme Fama-French. Les flux trimestriels glissants viendront plus tard si besoin.
- Le champ `fy` de la SEC n'est jamais utilisé (il désigne l'exercice du dépôt).

**Question ouverte** : démarrer l'étude en 2011 plutôt qu'en 2010 ? À trancher avant la phase 2.

**Prochaine étape** : assemblage des panels quotidien et mensuel (étape 8).

## 2026-11-30 — Phase 1, étape 8 : panels quotidien et mensuel

**Fait**
- `qcs.features.market` : rendements mensuels (mois complets uniquement), momentum 12-1, reversal 1 mois, volatilité 3 mois.
- `qcs.features.accounting` : B/M, rentabilité opérationnelle, croissance de l'actif, accruals, nombre d'actions nettoyé.
- `qcs.features.panel` : entrées réunies dans `PanelInputs`, `truncate(inputs, t)`, panels quotidien et mensuel, cibles du mois t+1 (`target_ret`, `_excess`, `_mkt`, `target_rank`), test de troncature.
- `python -m qcs.data.build_panels` (≈ 25 min) : 77 175 lignes mensuelles, 1,7 M lignes quotidiennes.
- 12 nouveaux tests (87 au total), dont le test de troncature sur données construites.

**Résultats**
- Test de troncature sur les vraies données : 0 différence sur 8 dates.
- Toutes les features présentes : 5 % (déc. 2009), 50 % (2010), 70-76 % (2011+).
- Cible présente à 100 % : symptôme du biais de survie (aucune radiation observable).

**Corrections trouvées en route**
- Dépôts de filiale d'un prédécesseur après la succession (Medtronic Inc à 100 actions) : exclus.
- Nombre d'actions : valeurs fictives et erreurs d'unité (165 sauts ×1 000 ou ×10⁶) : nettoyage point-in-time.
- Rentabilité d'Exxon à 2,19 : le coût des ventes est maintenant exigé (repli : résultat opérationnel).
- Berkshire : actions A × cours B ; capitalisation < 200 M$ rejetée.

**Décision proposée** : panel conservé dès décembre 2009 ; évaluation des modèles à features comptables à partir de 2011.

**Prochaine étape** : étape 9 (tests de cohérence des panels : rendements quotidiens vs mensuels, couverture minimale, sauts de prix), puis finalisation de `biais.md` (étape 10).

## 2026-11-30 — Phase 1, étapes 9 et 10 : validation des panels et clôture

**Fait**
- `qcs.data.check_panels` : 4 familles de contrôles (non-fuite comptable ligne par ligne, cohérence quotidien/mensuel et recoupement avec le marché, couverture minimale, sauts de prix), rapport `panel_checks.json`.
- Test de troncature étendu à 24 dates : 0 différence sur 10 444 lignes.
- `tests/test_checks.py` (unitaires) et `tests/test_panel_data.py` (marqueur `data`, sur les vrais panels).
- `python -m qcs.pipeline` : toute la phase 1 en une commande.
- `docs/biais.md` v1 : synthèse en tête (12 biais, mesure, sens de l'effet, traitement) et inventaire des corrections manuelles. README réécrit.
- 98 tests (93 unitaires + 5 sur données), tous verts.

**Corrigé grâce aux contrôles**
- Nettoyage du nombre d'actions : la référence ignorait les valeurs rejetées, donc une première déclaration fausse (Sempra, ×10⁶) bloquait toutes les suivantes. Référence = médiane des 4 dernières déclarations. Capitalisation plafonnée à 5 000 Md$. Corrélation avec le marché : 0,945 → 0,991.

**Décisions**
- `period.evaluation_start = 2011-01-01` (validé).
- Seuils de couverture fixés avant mesure et non ajustés (lignes complètes : 60,2 % pour un seuil de 60 %).

**Critère de fin de phase 1 atteint** : panels quotidien et mensuel validés par des tests de non-fuite.

**Prochaine étape** : phase 2. Baselines rendements (ridge, LightGBM), moteur de backtest avec coûts, portefeuilles par déciles puis optimisés, comparaison aux portefeuilles French / Open Source Asset Pricing pour estimer le biais de survie.

## 2026-11-30 — Phase 2A : PRÉ-INSCRIPTION des attentes (écrite avant tout calcul de performance)

Aucun rendement de stratégie n'a encore été calculé sur nos données. Ces attentes viennent de la littérature (anomalies sur grandes capitalisations, 2010-2025) et servent de référence : on les comparera aux résultats sans les modifier.

**Protocole figé**
- Univers : panel mensuel, dates de formation de 2011-01 à 2025-11 (`period.evaluation_start`).
- Signal : rang transversal de chaque feature, avec le signe de la littérature (long le haut du rang).
- Portefeuilles : long-short décile 10 − décile 1, pondération égale et par capitalisation ; rééquilibrage mensuel à la clôture de la date de formation ; coûts de 0, 10, 20 et 30 pb par unité de rotation ; robustesse : exécution décalée d'une séance.
- Mesures : IC de rang (t de Newey-West, 6 retards), Sharpe annualisé, alpha Fama-French 5 + momentum, perte maximale, rotation.

**Signes retenus** (long = le côté supposé gagnant) : petite taille (−size), value (+B/M), rentabilité (+), faible investissement (−asset growth), faibles accruals (−), momentum (+), reversal (−rendement du mois), faible volatilité (−).

**Attentes (S&P 500, 2011-2025)**
1. **Value** : nulle ou négative (« décennie perdue » 2010-2020, rebond partiel en 2022).
2. **Taille** (petites − grandes au sein du S&P 500) : négative (domination des méga-capitalisations 2015-2025).
3. **Momentum** : faiblement positif, très volatil.
4. **Rentabilité** : positive (la « qualité » a fonctionné).
5. **Investissement** et **accruals** : faiblement positifs ou nuls.
6. **Reversal 1 mois** : faiblement positif brut, **détruit par les coûts** (rotation la plus élevée).
7. **Faible volatilité** : nulle ou négative (rallyes des valeurs technologiques à fort bêta en 2020-2021 et 2023-2024).
8. **Amplitude** : |IC moyen| < 0,03 pour la plupart des signaux ; aucun Sharpe net > 0,5 attendu.
9. **Biais de survie** : nos facteurs maison feront mieux que les jambes « grandes capitalisations » des facteurs French correspondants (univers complet, radiations comprises).

## 2026-11-30 — Phase 2A : résultats (confrontés à la pré-inscription)

**Fait**
- `qcs.features.preprocess` : rangs transversaux centrés, signes de la littérature.
- `qcs.backtest.engine` : portefeuilles par quantiles, rendements de détention entre deux exécutions (standard ou décalée d'une séance), rotation après dérive, coûts.
- `qcs.backtest.metrics` : IC de rang, t de Newey-West, Sharpe, perte maximale, alpha FF5 + momentum, Sharpe dégonflé.
- `qcs.backtest.registry` : registre des essais en ajout seul (`results/registry.jsonl`). 16 essais inscrits avant calcul.
- Contrôle : la détention standard redonne exactement `target_ret` (73 018 lignes, écart 0).
- 16 nouveaux tests (104 au total).

**Les 8 signaux** (long-short décile 10 − décile 1, 2011-01 → 2025-11, 179 mois)

| Signal | IC (t) | Sharpe brut EW / VW | Sharpe net 20 pb EW / VW | Alpha VW (t) | Rotation | DSR max |
|---|---|---|---|---|---|---|
| Taille (petites) | −0,002 (−0,2) | +0,04 / −0,11 | −0,02 / −0,16 | −0,8 % (−0,3) | 0,34 | 0,03 |
| Value | −0,009 (−0,7) | −0,07 / −0,24 | −0,13 / −0,29 | −1,6 % (−0,6) | 0,39 | 0,01 |
| **Rentabilité** | **+0,019 (+2,9)** | **+0,69 / +0,70** | **+0,61 / +0,64** | **+5,2 % (+2,7)** | 0,28 | **0,74** |
| Investissement (faible) | +0,002 (+0,3) | +0,20 / −0,08 | +0,09 / −0,15 | +2,8 % (+1,0) | 0,48 | 0,10 |
| Accruals (faibles) | +0,001 (+0,1) | +0,26 / +0,32 | +0,14 / +0,25 | +2,5 % (+0,7) | 0,41 | 0,21 |
| Momentum | +0,001 (+0,1) | −0,01 / +0,08 | −0,16 / −0,08 | −2,3 % (−1,1) | 1,45 | 0,04 |
| Reversal 1 mois | +0,010 (+0,9) | −0,02 / −0,15 | −0,52 / −0,61 | −2,9 % (−0,6) | 3,65 | 0,02 |
| Faible volatilité | +0,003 (+0,2) | −0,13 / −0,31 | −0,24 / −0,43 | −2,1 % (−0,5) | 1,26 | 0,01 |

**Confrontation aux attentes pré-inscrites**
1. Value nulle ou négative : ✅ (négative).
2. Taille négative : ✅ (≈ 0 en EW, négative en VW).
3. Momentum faiblement positif : ❌ (nul).
4. Rentabilité positive : ✅, et plus forte que prévu.
5. Investissement et accruals faibles ou nuls : ✅.
6. Reversal détruit par les coûts : ✅ (brut ≈ 0, net 20 pb ≈ −0,55 ; rotation 3,6 sur 4 possibles).
7. Faible volatilité nulle ou négative : ✅ (négative).
8. |IC| < 0,03 : ✅. Aucun Sharpe net > 0,5 : ❌ (rentabilité 0,61-0,64).
9. Nos facteurs meilleurs que French « Big » (biais de survie) : ❌ (voir ci-dessous).

**Lecture**
- Seule la **rentabilité** a un signal robuste : IC t = 2,9, alpha de 5,2 %/an *après* contrôle par les facteurs FF (dont RMW), résistance à l'exécution décalée (Sharpe 0,67) et aux coûts. Mais son **Sharpe dégonflé vaut 0,74** : avec 16 essais, la probabilité que son vrai Sharpe soit positif est de 74 %, sous le seuil de 95 %. C'est un résultat prometteur, pas une preuve.
- Les anomalies « classiques » (value, momentum, taille, faible volatilité) ne fonctionnent pas dans le S&P 500 sur 2011-2025. C'est cohérent avec la littérature récente sur les grandes capitalisations.

**Biais de survie, première mesure** (nos facteurs 30/30 pondérés contre les jambes « Big » de French, 179 mois)

| Facteur | Nous | French Big | Écart (t) | Corrélation |
|---|---|---|---|---|
| Value | −4,9 % | −1,6 % | −3,3 % (−2,2) | 0,93 |
| Rentabilité | +6,2 % | +4,0 % | +2,2 % (+0,9) | 0,37 |
| Investissement | −0,7 % | −1,5 % | +0,8 % (+0,4) | 0,71 |
| Momentum | +0,3 % | −0,4 % | +0,7 % (+0,4) | 0,92 |

- Attente n° 9 non confirmée : les écarts sont petits et non significatifs, sauf pour la value, où nous faisons *moins bien* (le sens inverse de celui que prédit le biais de survie).
- Conclusion prudente : pour ces long-short, l'effet du biais de survie n'est pas détectable face aux différences de construction (rééquilibrage mensuel contre annuel, dernière information contre comptes de l'année précédente) et d'univers.
- La faible corrélation de la rentabilité (0,37) révèle une différence de définition notable avec French. **À investiguer** avant de s'appuyer sur ce signal.

**Prochaine étape** : sous-étape B (walk-forward, composite, ridge, LightGBM). Prérequis : `brew install libomp` pour LightGBM.

## 2026-11-30 — Phase 2B : PRÉ-INSCRIPTION (commitée seule, avant tout code et tout calcul)

**Limite assumée de cette pré-inscription.** Elle n'est pas « à l'aveugle » : les résultats de la phase 2A (signaux pris un par un, 2011-2025) recouvrent la période de test de 2B, et je les connais. Les attentes ci-dessous en tiennent compte. En contrepartie, **rien de ce qui a été fixé avant 2A n'est modifié** : mêmes 8 features, mêmes signes de la littérature, mêmes définitions. On n'ajoute ni ne retire aucune feature au vu de 2A. Les modèles, eux, n'apprennent que sur leur fenêtre d'entraînement.

**Protocole figé**
- Entrées : les 8 rangs transversaux signés et leurs 8 indicateurs de valeur manquante (16 colonnes).
- Cible d'entraînement : `target_rank` centré dans [−0,5 ; +0,5].
- Walk-forward : un modèle par année de test Y (2013 → 2025), entraîné sur les dates de formation de décembre 2009 à **octobre Y−1**. La cible de novembre Y−1 n'est connue qu'à fin décembre ; on ajoute un mois d'embargo. Fenêtre d'entraînement croissante.
- Choix des hyperparamètres : uniquement dans la fenêtre d'entraînement. Les 24 derniers mois servent de validation (1 mois d'écart avec la sous-fenêtre d'apprentissage), et on retient la configuration de meilleur IC de rang moyen. On ré-entraîne ensuite sur toute la fenêtre.
- Modèles :
  - **M0 composite** : moyenne des 8 rangs signés, sans apprentissage ;
  - **M1 ridge** : pénalité α ∈ {1, 10, 100, 1 000, 10 000} ;
  - **M2 LightGBM** : régression, 4 configurations fixées à l'avance (num_leaves ∈ {7, 15} × n_estimators ∈ {200, 500}), learning_rate 0,02, min_child_samples 200, subsample 0,8, colsample_bytree 0,8, reg_lambda 1, graine 42, déterministe.
- Évaluation : formations de 2013-01 à 2025-11 (155 mois). IC de rang de la prédiction, long-short décile 10 − décile 1 en pondération égale et par capitalisation, coûts 0/10/20/30 pb, exécution décalée d'une séance, alpha FF5 + momentum, Sharpe dégonflé.
- Essais inscrits : 3 modèles × 2 pondérations = **6 essais** (22 au total au registre). La sélection d'hyperparamètres dans la fenêtre d'entraînement fait partie de la procédure d'un essai : elle ne consomme pas la période de test.
- Référence (pas un essai) : le signal rentabilité seul, sur la même fenêtre 2013-2025. Il a été repéré *après coup* en 2A ; le comparer aux modèles est informatif, mais le choisir maintenant serait du snooping.
- Toute modification du protocole après résultats = nouvel essai, nouvel identifiant, inscrit au registre.

**Attentes**
1. **Composite** : faible (IC ≈ 0,005), car la plupart de ses composantes sont nulles ou négatives sur la période.
2. **Ridge** : meilleur que le composite (IC 0,01-0,02). Il devrait apprendre à surpondérer la rentabilité, mais tardivement : sur 2010-2012, l'historique est court et 2010 est à moitié vide.
3. **Ridge contre rentabilité seule** : moins bon en Sharpe net (le modèle dilue le seul signal fort avec du bruit).
4. **LightGBM** : pas meilleur que ridge (≈ 400 actions par mois, rapport signal/bruit très faible : les interactions non linéaires ont peu de chances d'être apprises de façon fiable), avec une rotation plus élevée.
5. **Coefficient de ridge sur la rentabilité** : positif et le plus grand des 8 à partir de 2018.
6. **Aucun modèle** n'atteint un Sharpe dégonflé > 0,95.
7. **Rotation** des portefeuilles de modèles : entre 0,5 et 1,0 par mois (entre la rentabilité, lente, et le momentum, rapide).

## 2026-11-30 — Phase 2B : résultats (confrontés à la pré-inscription du commit 07ff6a9)

**Fait**
- `qcs.models.walk_forward` : découpage annuel avec embargo (entraînement jusqu'à octobre Y−1) et validation interne purgée (2 mois d'écart).
- `qcs.models.estimators` : composite, ridge, LightGBM déterministe ; grilles conformes à la pré-inscription (testé).
- `python -m qcs.models.run_models` : 6 essais inscrits avant entraînement (22 au registre). Essai à blanc sur une année, sans registre, avant le vrai lancement.
- 8 nouveaux tests (112 au total).

**Résultats** (formations 2013-01 → 2025-11, 155 mois)

| Modèle | IC (t) | Sharpe brut EW / VW | Sharpe net 20 pb EW / VW | Alpha VW (t) | Rotation | DSR max |
|---|---|---|---|---|---|---|
| Composite | +0,008 (+0,8) | +0,13 / −0,18 | −0,30 / −0,54 | +1,0 % (+0,2) | 2,2-2,4 | 0,08 |
| Ridge | −0,003 (−0,2) | −0,19 / −0,19 | −0,54 / −0,54 | −5,0 % (−1,7) | 2,0-2,2 | 0,01 |
| LightGBM | +0,008 (+1,0) | +0,13 / +0,28 | −0,44 / −0,11 | +3,5 % (+1,3) | 2,0-2,2 | 0,19 |
| *Rentabilité seule (référence non inscrite)* | *+0,021 (+3,1)* | *+0,81 / +0,76* | *+0,73 / +0,69* | *+5,9 % (+2,6)* | *0,28* | *0,84* |

**Confrontation aux attentes**
1. Composite faible (IC ≈ 0,005) : ✅ (0,008, non significatif).
2. Ridge meilleur que le composite : ❌ (IC négatif).
3. Ridge moins bon que la rentabilité seule : ✅ (très nettement).
4. LightGBM pas meilleur que ridge : ❌ (un peu meilleur, mais les deux sont proches de zéro).
5. Coefficient de ridge sur la rentabilité le plus grand à partir de 2018 : partiellement (2018, 2023, 2024 ; en 2019-2022, la pénalité maximale écrase tous les coefficients et le reversal domine).
6. Aucun Sharpe dégonflé > 0,95 : ✅ (maximum 0,19 pour les modèles).
7. Rotation entre 0,5 et 1,0 : ❌ (2,0 à 2,4).

**Lecture**
- **Aucun modèle n'apporte de valeur nette de coûts.** La combinaison de 8 signaux dont 7 sont nuls dilue le seul signal fort (la rentabilité).
- **Le choix des hyperparamètres est du bruit** : α de ridge sautant de 1 à 10 000 d'une année à l'autre, IC de validation entre −0,01 et +0,05. Avec un rapport signal/bruit aussi faible, la validation interne ne sélectionne rien de stable.
- **La rotation tue les modèles** : ils s'appuient sur le reversal et le momentum (LightGBM leur donne les plus fortes importances), dont les classements changent entièrement chaque mois. Même le composite tourne à 2,2 par mois, car une de ses 8 composantes (le reversal) se renouvelle intégralement.
- C'est la motivation directe de la sous-étape C : un portefeuille optimisé avec **pénalité de rotation** est la réponse naturelle à ce problème.

**Ce que je ne ferai pas** : retirer le reversal ou lisser les prédictions *maintenant*, au vu de ces résultats, puis présenter le nouveau chiffre comme un résultat. Ce serait du snooping. Si on teste ces variantes, ce sera comme de **nouveaux essais pré-inscrits**, comptés dans le Sharpe dégonflé.

**Prochaine étape** : sous-étape C (risque, optimisation avec pénalité de rotation, comparaison finale), avec sa propre pré-inscription commitée seule.

## 2026-11-30 — Phase 2C : PRÉ-INSCRIPTION (commitée seule, avant tout code et tout calcul)

**Question de recherche (CADRAGE §4.3)** : à signal donné, combien de performance nette gagne-t-on, ou perd-on, en passant d'un portefeuille par déciles à une construction optimisée (modèle de risque, contraintes, pénalité de rotation) ?

**Le choix du signal, sans snooping.** On n'optimise pas « le signal qui a marché » (la rentabilité, repérée après coup en 2A). On applique **la même optimisation, réglée à l'avance, à tous les signaux déjà inscrits** : les 8 signaux de 2A et les 3 modèles de 2B, soit 11 signaux. La question porte sur la *construction*, pas sur le signal. La réponse est la distribution du gain (optimisé − déciles) sur ces 11 signaux. La rentabilité y figure comme les autres, sans traitement particulier.

**Protocole figé**
- Fenêtre commune : formations de 2013-01 à 2025-11 (155 mois), celle des modèles de 2B.
- Référence : long-short décile 10 − décile 1, pondéré par la capitalisation, recalculé sur la même fenêtre.
- **Modèle de risque factoriel** (estimé à chaque date t sur les 252 séances jusqu'à t incluse, au moins 200 observations par action, sinon l'action est exclue) :
  - expositions : régression des rendements quotidiens en excès (avec `rf_precise`) sur les 6 facteurs FF quotidiens (marché, SMB, HML, RMW, CMA, momentum) ;
  - covariance des facteurs : covariance empirique sur la même fenêtre ;
  - risque propre : variance des résidus ;
  - Σ = B F Bᵀ + D.
- **Rendement attendu** (règle de Grinold) : α_i = IC × σ_i × z_i, avec z_i le score normal du rang du signal (centré, réduit), σ_i la volatilité propre mensuelle de l'action et IC = 0,02 (valeur fixée à l'avance, non estimée).
- **Optimisation** (cvxpy), à chaque date :
  - maximiser αᵀw − κ × c × Σ|w − w̃_précédent| (c = 20 pb, w̃ = poids précédents après dérive) ;
  - sous contraintes : Σw = 0 (autofinancé) ; bêta marché du portefeuille = 0 ; |w_i| ≤ 2 % ; Σ|w_i| ≤ 2 ; volatilité ex ante ≤ 10 % par an.
  - **κ = 1** (configuration principale). Sensibilité : κ ∈ {0,5 ; 2}.
- **Essais inscrits** : 11 signaux × 3 valeurs de κ = **33 essais** (55 au total au registre). Les variantes de κ sont comptées comme des essais, pas comme de simples sensibilités.
- **Mesures** : Sharpe brut et net (10/20/30 pb), rotation, bêta réalisé (régression sur le marché), alpha FF5 + momentum, Sharpe dégonflé ; **calibration du risque** : statistique de biais = écart-type des rendements mensuels divisés par la volatilité ex ante (1 = parfaitement calibré).
- **Étude de calibration annexe** (pas un essai) : la même statistique de biais pour les portefeuilles par déciles, avec deux modèles de risque : le modèle factoriel et une covariance Ledoit-Wolf complète des actions.
- **Test principal** : sur les 11 signaux appariés, différence moyenne de Sharpe net à 20 pb (optimisé κ = 1 − déciles), et nombre de signaux améliorés. Les 11 signaux étant corrélés, ce test est indicatif.

**Attentes**
1. **Rotation** : l'optimisation la réduit d'au moins 50 % pour les signaux rapides (reversal, momentum, volatilité, et les 3 modèles).
2. **Sharpe net** : amélioré pour au moins 7 signaux sur 11, surtout grâce à la baisse des coûts. Mais comme la plupart des signaux n'ont pas d'alpha, leur Sharpe net passe de négatif à environ 0, pas au-delà.
3. **Rentabilité** : Sharpe net optimisé proche de celui des déciles (à ±0,15 près). Le signal est lent, donc peu de rotation à gagner, et les contraintes peuvent coûter un peu.
4. **Bêta réalisé** : |β| < 0,1 pour les portefeuilles optimisés, nettement plus pour certains déciles (faible volatilité, taille).
5. **Calibration** : statistique de biais du modèle factoriel dans [0,8 ; 1,2] pour les portefeuilles optimisés. La covariance Ledoit-Wolf complète sous-estime davantage le risque des portefeuilles (biais > 1,2).
6. **Volatilité réalisée** des portefeuilles optimisés : 10 % ± 3 % par an.
7. **Aucun essai** n'atteint un Sharpe dégonflé > 0,95.
8. **κ** : κ = 2 réduit encore la rotation mais ne change pas le classement des signaux ; κ = 0,5 dégrade le net pour les signaux rapides.

## 2026-11-30 — Phase 2C : résultats (confrontés à la pré-inscription du commit 154aed0)

**Fait**
- `qcs.portfolio.risk` : modèle factoriel FF6 + risque propre (252 séances jusqu'à t), covariance Ledoit-Wolf.
- `qcs.portfolio.optimizer` : règle de Grinold, optimisation cvxpy (autofinancé, bêta nul, |w| ≤ 2 %, levier ≤ 2, volatilité ex ante ≤ 10 %, pénalité de rotation).
- `python -m qcs.portfolio.run_optimized` : essai à blanc sans registre, puis 33 essais inscrits (55 au registre), 5 115 optimisations (28 solutions « approchées », 0,5 %).
- 8 nouveaux tests (120 au total).

**Déciles (pondérés par la capitalisation) contre optimisé (κ = 1)**, formations 2013-01 → 2025-11

| Signal | Sharpe net 20 pb déc. → opt. | Rotation déc. → opt. | Bêta réalisé déc. → opt. | Vol. réalisée opt. | Biais du risque opt. |
|---|---|---|---|---|---|
| Taille | −0,27 → −0,35 | 0,34 → 0,13 | 0,13 → 0,10 | 10 % | 1,32 |
| Value | −0,27 → −0,41 | 0,39 → 0,13 | 0,01 → 0,02 | 11 % | 1,24 |
| Rentabilité | 0,69 → 0,61 | 0,28 → 0,13 | 0,12 → −0,02 | 8 % | 1,19 |
| Investissement | −0,26 → 0,08 | 0,47 → 0,19 | −0,26 → 0,07 | 9 % | 1,12 |
| Accruals | 0,22 → 0,17 | 0,40 → 0,17 | 0,04 → 0,11 | 8 % | 1,14 |
| Momentum | −0,07 → 0,15 | 1,46 → 0,28 | 0,03 → −0,01 | 10 % | 1,14 |
| Reversal | −0,60 → −0,46 | 3,65 → 0,95 | 0,04 → 0,12 | 11 % | 1,52 |
| Faible volatilité | −0,61 → 0,01 | 1,29 → 0,16 | −0,66 → −0,14 | 9 % | 1,11 |
| Composite | −0,53 → 0,21 | 2,38 → 0,23 | −0,28 → 0,05 | 9 % | 1,22 |
| Ridge | −0,54 → −0,23 | 2,16 → 0,20 | 0,05 → 0,07 | 7 % | 1,01 |
| LightGBM | −0,11 → 0,10 | 1,97 → 0,40 | 0,00 → −0,01 | 7 % | 0,99 |

Gain moyen de Sharpe net : **+0,20** (médiane +0,21) ; **7 signaux sur 11 améliorés**. Sharpe dégonflé maximal parmi les 33 essais : 0,59 (rentabilité). Avec 55 essais au registre, la rentabilité optimisée n'a plus qu'un DSR de 0,47.

**Calibration du risque des portefeuilles par déciles** (biais = écart-type de rendement / volatilité ex ante ; 1 = parfait) : modèle factoriel 0,98 à 1,34 ; Ledoit-Wolf 0,91 à 1,24 (plus proche de 1 pour 10 signaux sur 11).

**Confrontation aux attentes**
1. Rotation réduite d'au moins 50 % pour les signaux rapides : ✅ (−74 % à −91 %).
2. Sharpe net amélioré pour ≥ 7 signaux sur 11, de négatif à ≈ 0 : ✅ (7/11 ; le composite passe de −0,53 à +0,21, la faible volatilité de −0,61 à 0).
3. Rentabilité à ±0,15 : ✅ (0,69 → 0,61).
4. |bêta réalisé| < 0,1 : ❌ partiellement (7/11 ; reversal 0,12, accruals 0,11, faible volatilité −0,14, taille 0,10). Le bêta *ex ante* est nul par construction ; le bêta *réalisé* dérive, mais il est fortement réduit pour les signaux qui en avaient (faible volatilité : −0,66 → −0,14).
5. Calibration du modèle factoriel dans [0,8 ; 1,2] et meilleure que Ledoit-Wolf : ❌ (7/11 dans l'intervalle ; tous les biais > 1, donc risque **sous-estimé** de 0 à 50 % ; Ledoit-Wolf mieux calibré sur les déciles).
6. Volatilité réalisée 10 % ± 3 % : ✅ (7 % à 11 %).
7. Aucun DSR > 0,95 : ✅ (max 0,59).
8. κ = 2 ne change pas le classement, κ = 0,5 dégrade les signaux rapides : ✅ pour l'essentiel (corrélation de rangs κ = 1 / κ = 2 : 0,77 ; LightGBM −0,30 et composite +0,04 à κ = 0,5).

**Lecture**
- **L'optimisation ne crée pas d'alpha : elle cesse d'en détruire.** Son apport vient de la rotation (divisée par 5 à 10 pour les signaux rapides) et de la neutralisation du marché. Les signaux sans contenu passent de « perdant » à « nul », pas au-delà.
- **Pour le seul signal réel (la rentabilité), l'optimisation coûte un peu** (−0,08 de Sharpe net) : le signal est déjà lent, il y a peu de rotation à gagner, et les contraintes (poids bornés, construction progressive) diluent l'exposition.
- **Le modèle de risque sous-estime systématiquement le risque** (biais > 1), surtout pour les portefeuilles optimisés sur des signaux à forte rotation (reversal 1,52). C'est la « malédiction de l'optimiseur » : il se concentre précisément là où le modèle de risque se trompe le plus. Ledoit-Wolf, plus simple, est mieux calibré sur les déciles.
- **Le Sharpe dégonflé de la rentabilité baisse à mesure que les essais s'accumulent** (0,74 avec 16 essais, 0,84 en référence sur 2013-2025, 0,47 dans sa version optimisée avec 55 essais). C'est le prix honnête de chaque nouvelle question posée aux mêmes données.

**Conclusion de la phase 2** (critère du cadrage : « résultats reproductibles, comparaison naïf contre optimisé ») : sur le S&P 500 2013-2025 avec données gratuites, (1) seule la rentabilité a un contenu prédictif net de coûts, sans être significative après correction du multiple testing ; (2) les modèles de ML n'apportent rien ; (3) l'optimisation sous contrainte de rotation transforme des stratégies perdantes en stratégies neutres, sans créer de performance.

**Prochaine étape** : phase 3 (volatilité). C'est là que le cadrage attend de vrais résultats en deep learning, puisque la volatilité est prévisible. Elle pourra aussi améliorer le modèle de risque, dont on vient de voir qu'il sous-estime le risque.

## 2026-11-30 — Phase 3 : PLAN et PRÉ-INSCRIPTION de 3A (commitée seule, avant tout code et tout calcul sur la volatilité)

Aucune statistique de volatilité n'a encore été calculée sur nos données (hormis le contrôle qualité des prix de la phase 1 et la volatilité 3 mois utilisée comme feature).

**Découpage de la phase 3**
- **3A** : cibles, analyse préalable des séries (stationnarité, persistance, mémoire longue, effet de levier), benchmarks économétriques (HAR, GARCH, GJR-GARCH). *Pré-inscrite ci-dessous.*
- **3B** : modèles ML et DL globaux (LightGBM, LSTM, transformer temporel). Pré-inscription séparée, commitée avant son code.
- **3C** : branchement dans le portefeuille (risque propre du modèle factoriel remplacé par la prévision ; volatilité cible). Pré-inscription séparée.

**Protocole figé de 3A**
- Univers d'évaluation : couples (séance t, action) du panel quotidien (membres de l'indice avec prix valides). Les variables sont calculées sur l'historique complet de prix de l'action (séances hors indice comprises), en n'utilisant que les données ≤ t.
- **Mesure de la variance** : rendement quotidien total r (close à close). Variance réalisée sur h jours : RV_h(t) = (1/h) Σ_{i=1..h} r²_{t+i}. Proxy robustesse : estimateur de Garman-Klass (OHLC) moyenné sur h jours.
- **Horizons** : h ∈ {1, 5, 22} séances.
- **Cible** : RV_h(t), connue à la clôture de t+h. Une prévision faite à la clôture de t n'utilise que des données ≤ t.
- **Période de test** : origines de prévision de 2013-01-02 à 2025-12-31 − h séances. Ré-estimation annuelle : le modèle de l'année Y utilise les données jusqu'au 31/12 de Y−1, **moins h séances** pour que toutes les cibles d'entraînement soient connues (embargo = h).
- **Analyse préalable** (sur 2010-2025, statistiques par action, puis médianes) : tests ADF et KPSS sur log RV_1 ; autocorrélation de log RV_1 aux retards 1, 5, 22, 66 ; exposant de mémoire longue (pente log-log de l'autocorrélation) ; effet de levier = corrélation entre r_t et log RV_5(t) ; même analyse pour SPY.
- **Modèles**
  - **HAR-log par action** : log RV_h(t) = a + b_d·log RV_1(t) + b_w·log RV_w(t) + b_m·log RV_m(t), avec RV_w, RV_m les moyennes de r² sur 5 et 22 séances jusqu'à t. OLS, fenêtre croissante, au moins 500 observations. Prévision en variance : exp(prédiction + ½ × variance des résidus d'entraînement).
  - **HAR-log groupé** : même équation, estimée sur toutes les actions ensemble (panel).
  - **GARCH(1,1)** et **GJR-GARCH(1,1)** par action (package `arch`, moyenne constante, erreurs de Student, rendements en %), fenêtre glissante des 1 000 dernières séances, ré-estimés annuellement ; prévision de variance moyenne sur h jours par la récursion du modèle, mise à jour chaque jour avec les rendements observés (paramètres fixés pour l'année).
  - Référence naïve : RV_m(t) (« la variance des 22 derniers jours continue »).
- **Mesures** : QLIKE(RV, F) = RV/F − log(RV/F) − 1 (robuste au bruit de la mesure, Patton 2011) et MSE sur la variance ; moyennes sur toutes les observations de test, par horizon. **Tests de Diebold-Mariano** contre HAR-log par action (différences de pertes moyennées par jour en coupe transversale, t de Newey-West avec h + 5 retards). Ventilation par tercile de taille (capitalisation à t) et par régime (stress = volatilité réalisée de SPY sur 22 jours > 25 % annualisée, sinon calme).
- Ce sont des benchmarks, pas des stratégies : ils ne sont pas inscrits au registre des essais de rendement. Toute modification après résultats sera notée comme amendement daté.

**Attentes 3A**
1. **Stationnarité** : l'ADF rejette la racine unitaire de log RV_1 pour plus de 90 % des actions ; la KPSS rejette aussi la stationnarité pour une majorité (signature de la mémoire longue : ni stationnaire « courte », ni marche aléatoire).
2. **Persistance** : autocorrélation médiane de log RV_1 > 0,3 au retard 22 et > 0,15 au retard 66, avec une décroissance lente (hyperbolique, pas exponentielle).
3. **Effet de levier** : corrélation négative entre r_t et log RV_5(t), plus marquée pour SPY (≈ −0,3) que pour l'action médiane (≈ −0,1).
4. **HAR-log par action bat GARCH(1,1)** en QLIKE à h = 5 et h = 22 (DM significatif). À h = 1, l'écart est faible.
5. **GJR-GARCH bat GARCH(1,1)** à h = 1 (l'asymétrie compte surtout à court terme).
6. **HAR groupé ≈ HAR par action** (écart de QLIKE < 2 %).
7. **Tous les modèles battent la référence naïve** à h = 1 et h = 5 ; à h = 22, l'écart avec la naïve est faible (< 5 % de QLIKE).
8. **Régimes** : pertes 2 à 5 fois plus fortes en stress ; classement des modèles stable entre régimes.
9. **MSE** : dominée par quelques journées extrêmes (le 1 % des pires observations fait plus de 30 % de la MSE totale), d'où un classement moins stable qu'en QLIKE.

## 2026-11-30 — Phase 3A : résultats (confrontés à la pré-inscription du commit aa41a22) et AMENDEMENTS

**Fait**
- `qcs.volatility.measures` : variance réalisée future, variables HAR passées, Garman-Klass.
- `qcs.volatility.analysis` : ADF, KPSS, ACF, mémoire longue, effet de levier.
- `qcs.volatility.models` : HAR-log (par action, groupé), GARCH(1,1), GJR-GARCH(1,1) (estimation unique pour les 3 horizons, en parallèle), naïf.
- `qcs.volatility.evaluate` : QLIKE, MSE, Diebold-Mariano (Newey-West, h + 5 retards).
- Test de troncature GARCH : la prévision à t ne change pas si l'on supprime les rendements postérieurs.
- 1 372 494 couples (séance, action) évalués (2013-2025), 548 actions analysées, 11 258 estimations GARCH.
- 9 nouveaux tests (129 au total).

**Précision d'implémentation (non prévue, sans effet sur le fond)** : variances planchées à 1e-8 avant logarithme et dans la QLIKE (un rendement nul donnerait log 0).

**Analyse préalable** (médianes sur 548 actions ; SPY entre parenthèses)
- ADF : racine unitaire rejetée pour 99,8 % des actions ; KPSS : stationnarité rejetée pour 80 %.
- ACF de log RV_1 : 0,10 (lag 1), 0,077 (5), 0,054 (22), 0,029 (66) ; SPY : 0,12 / 0,14 / 0,062 / 0,054.
- Mémoire longue : d ≈ 0,33 (SPY 0,31), décroissance hyperbolique.
- Effet de levier : corr(r_t, log RV_5) = −0,058 (SPY −0,153).

**Pertes moyennes, protocole pré-inscrit** (échantillon commun, ~1,36 M observations par horizon)

| Modèle | QLIKE h=1 | h=5 | h=22 | DM contre HAR par action (t, QLIKE) h=1 / 5 / 22 |
|---|---|---|---|---|
| Naïf (RV 22 j) | 1,799 | 0,694 | 0,516 | −13,5 / +8,3 / +6,8 |
| HAR-log par action | 2,061 | 0,583 | 0,360 | — |
| HAR-log groupé | 2,079 | 0,580 | 0,352 | +8,1 / −0,2 / −0,3 |
| GARCH(1,1) | 3,570 | 2,674 | 2,494 | +3,1 / +3,4 / +2,3 |
| GJR-GARCH(1,1) | 1,781 | 0,683 | 0,572 | −11,9 / +3,6 / +3,2 |

(DM : t < 0 → le modèle bat HAR par action ; t > 0 → il fait pire.)

**AMENDEMENT n° 1 (post-hoc, 2026-11-30) : correction de Duan pour HAR-log.** La correction de Jensen pré-inscrite, exp(μ + s²/2), suppose des erreurs normales. À h = 1, log r² suit une loi log-χ² (variance ≈ 4,9) : la correction surestime la variance d'un facteur ≈ 3 (vérifié par un test). C'est une **erreur de conception de ma pré-inscription**. Variante ajoutée, étiquetée post-hoc : correction de Duan (moyenne empirique de exp(résidus)). Résultats : HAR par action Duan 1,695 / 0,578 / 0,358 ; HAR groupé Duan 1,697 / 0,579 / 0,351. À h = 1, c'est le meilleur modèle (DM contre la version pré-inscrite : t = −24). Aux horizons 5 et 22, la correction ne change presque rien (les erreurs y sont proches de la normale).

**AMENDEMENT n° 2 (post-hoc) : mesures robustes.** La QLIKE moyenne de GARCH(1,1) est dominée par 17 couples (action, année) sur 5 549, qui font 86 % de sa perte totale. Le pire est Amcor (AMCR) en 2019 : cours figés (jusqu'à 80 séances identiques, signalés dès la phase 1 et non exclus), rendements nuls, variance GARCH effondrée, prévision ≈ 0, QLIKE 19 686. Mesures ajoutées : QLIKE médiane par (action, année), nombre d'« échecs » (QLIKE moyenne > 3) et moyenne hors échecs.

| Modèle | QLIKE médiane par (action, année) h=1 / 5 / 22 | Échecs h=1 / 5 / 22 | Moyenne hors échecs h=1 / 5 / 22 |
|---|---|---|---|
| Naïf | 1,698 / 0,584 / 0,339 | 125 / 30 / 60 | 1,756 / 0,678 / 0,478 |
| HAR par action | 2,039 / 0,503 / 0,233 | 27 / 19 / 40 | 2,053 / 0,570 / 0,331 |
| HAR par action Duan | 1,628 / 0,505 / 0,239 | 45 / 16 / 37 | 1,677 / 0,568 / 0,331 |
| GARCH(1,1) | 1,619 / 0,493 / 0,227 | 50 / 16 / 50 | 1,667 / 0,561 / 0,337 |
| GJR-GARCH | **1,612 / 0,487 / 0,224** | 47 / 15 / 56 | **1,662 / 0,555 / 0,330** |

**Robustesse, cible Garman-Klass** (QLIKE ; mesure moins bruitée) : HAR par action Duan 0,430 / 0,283 / 0,253, naïf 0,444 / 0,300 / 0,283, GJR 0,531 / 0,406 / 0,492, GARCH ≈ 2,0 partout. Le classement des HAR est confirmé.

**Confrontation aux attentes**
1. Stationnarité (ADF > 90 %, KPSS majoritaire) : ✅ (99,8 % ; 80 %).
2. ACF > 0,3 au lag 22 et > 0,15 au lag 66 : ❌ (0,054 et 0,029). Décroissance hyperbolique (mémoire longue) : ✅ (d ≈ 0,33). L'ACF est écrasée par le bruit de la mesure : log r² d'un seul jour est dominé par le bruit log-χ². C'est la mesure qui est bruitée, pas la persistance qui manque.
3. Effet de levier négatif, plus fort pour SPY : ✅ pour le sens (−0,15 contre −0,06), ❌ pour l'ampleur (attendu −0,3 et −0,1).
4. HAR bat GARCH(1,1) à 5 et 22 jours (DM significatif) : ✅ (t = 3,4 et 2,3), **mais** uniquement en moyenne, à cause des échecs de GARCH ; en médiane, GARCH et GJR font mieux que HAR.
5. GJR bat GARCH à 1 jour : ✅.
6. HAR groupé ≈ HAR par action (< 2 %) : ✅ (0,9 % / 0,5 % / 2,1 %).
7. Tous les modèles battent le naïf à 1 et 5 jours, écart faible à 22 jours : ❌. À 1 jour, le naïf bat HAR (pré-inscrit) et GARCH ; à 22 jours, HAR fait 32 % mieux que le naïf.
8. Pertes 2 à 5 fois plus fortes en stress : ❌. Attente mal posée : la QLIKE est une perte *relative* (RV/F), qui ne grossit pas avec le niveau de volatilité. Classement globalement stable ; HAR par action se dégrade en stress à 5 et 22 jours (0,78 contre 0,59 pour HAR groupé).
9. MSE concentrée (le 1 % des pires > 30 %) : ✅ (71 % à 100 %).

**Lecture**
- **À 5 et 22 jours, HAR gagne en moyenne grâce à sa robustesse, pas à sa précision.** Dans le cas typique, GJR-GARCH est légèrement meilleur ; mais les modèles GARCH échouent parfois de façon catastrophique (cours figés, petites capitalisations), alors que HAR, une simple régression sur des moyennes, ne s'effondre jamais.
- **La version groupée de HAR vaut la version par action**, et résiste mieux en période de stress : estimer sur toutes les actions ensemble stabilise les coefficients.
- **Deux erreurs de ma part, documentées** : la correction de Jensen (corrigée par Duan, en amendement) et une attente mal posée sur les régimes (n° 8).
- **Leçon données** : un signal de qualité repéré en phase 1 (cours figés d'AMCR) et non exclu a fini par dominer un résultat de phase 3. Un filtre de qualité (exclure les séries avec plus de N séances figées) sera pré-inscrit en 3B.

**Prochaine étape** : 3B (LightGBM, LSTM, transformer), avec pour benchmark principal **HAR-log groupé avec correction de Duan**. Ce choix est fondé sur 3A et annoncé comme tel. PyTorch est à installer.

## 2026-11-30 — Phase 3B : PRÉ-INSCRIPTION (commitée seule, avant tout code ML/DL)

**Ce que je connais déjà** : les résultats de 3A (benchmarks). Le benchmark principal de 3B en découle et est annoncé comme tel : **HAR-log groupé avec correction de Duan**. Rien n'a encore été calculé avec LightGBM, LSTM ou transformer sur la volatilité.

**Protocole figé**
- **Filtre de qualité (nouveau, motivé par 3A)** : on exclut une origine (t, action) si plus de 20 % des rendements des 63 séances jusqu'à t sont exactement nuls (cours figés). Le filtre n'utilise que le passé. Résultats principaux sur l'échantillon filtré ; résultats non filtrés en annexe. Les benchmarks de 3A sont ré-évalués sur le même échantillon filtré.
- **Cibles et horizons** : log RV_h, h ∈ {1, 5, 22} (définitions de 3A). Retour en variance par la correction de Duan, estimée sur les résidus d'entraînement, pour tous les modèles.
- **Variables** (toutes connues à la clôture de t) :
  - HAR : log r²_t, log RV_w, log RV_m ;
  - Garman-Klass : log GK_t, log moyenne GK 5 j, log moyenne GK 22 j ;
  - rendements : r_t, rendement cumulé 5 j et 22 j, partie négative de r_t (levier) ;
  - liquidité : log du volume en dollars du jour rapporté à sa moyenne des 63 séances ;
  - marché : log r²_t, log RV_w et log RV_m de SPY, r_t de SPY ;
  - **VIX** (Yahoo, `^VIX`) : log du niveau à la clôture de t, variation sur 5 séances ;
  - taille : log de la capitalisation à la dernière fin de mois ≤ t (panel mensuel) ;
  - calendrier comptable : nombre de séances depuis le dernier dépôt 10-K / 10-Q *disponible* (date de disponibilité de la phase 1).
- **Walk-forward** : un modèle par année de test (2013 → 2025), données d'entraînement jusqu'au 31/12 de Y−1 moins h séances (embargo = h, comme en 3A). Validation interne : les 2 dernières années de la fenêtre, séparées de l'apprentissage par h séances (purge).
- **Modèles**
  - **LightGBM global** (toutes actions ensemble), un modèle par horizon : learning_rate 0,05, num_leaves 31, min_child_samples 1 000, feature_fraction 0,8, bagging 0,8, jusqu'à 2 000 arbres, **arrêt précoce** (100 itérations) sur la MSE de log RV en validation. Le modèle arrêté est utilisé tel quel (pas de ré-estimation). Graine 42, déterministe.
  - **LSTM global** : séquences des 66 dernières séances de 6 variables quotidiennes (log r², log GK, r, partie négative de r, log volume relatif, log r² de SPY), plus la taille et le VIX en variables statiques ; 1 couche, 64 unités cachées, dropout 0,1 ; **une tête de sortie à 3 horizons** (un seul modèle par année) ; perte = MSE sur log RV (moyenne des 3 horizons) ; Adam, lr 1e-3, lots de 1 024, au plus 10 époques, arrêt précoce (patience 2) sur la validation ; 200 000 séquences d'entraînement tirées au hasard (graine fixée) dans la fenêtre ; CPU, algorithmes déterministes.
  - **Transformer temporel** : mêmes entrées et même régime d'entraînement ; encodeur à 2 couches, d_model 32, 2 têtes, encodage de position appris, moyenne sur le temps, tête à 3 horizons.
  - **Règle de calendrier, fixée avant tout résultat** : si un essai à blanc (une année, sans évaluation sur le test) montre que LSTM + transformer dépasseraient 3 h de calcul au total, ils sont ré-entraînés tous les 2 ans au lieu de chaque année.
  - **Combinaison** : moyenne des prévisions en log de HAR groupé, LightGBM et LSTM, puis correction de Duan (sur les résidus de validation de la combinaison).
- **Évaluation** : QLIKE (principale) et MSE ; Diebold-Mariano contre HAR groupé Duan (Newey-West, h + 5 retards) ; QLIKE médiane par (action, année) et nombre d'échecs (QLIKE > 3) ; ventilation par tercile de taille et par régime (stress : volatilité 22 j de SPY > 25 %) ; importances de LightGBM (gain).

**Attentes 3B**
1. **LightGBM bat HAR groupé Duan** en QLIKE à tous les horizons : gain de 2 à 5 % à h = 1 et 5 (DM significatif), de 1 à 3 % à h = 22.
2. Les gains sont **plus grands pour les petites capitalisations et en période de stress**.
3. **LSTM ≈ LightGBM** (écart de QLIKE < 2 %), pas significativement meilleur ; **transformer ≤ LSTM**.
4. Variables les plus importantes pour LightGBM : log RV_m, les moyennes Garman-Klass, la volatilité du marché. Le VIX et la proximité d'un dépôt comptable comptent surtout à h = 1 et 5.
5. Le filtre de cours figés ramène les échecs de GARCH sous 5 couples (action, année) par horizon, sans changer le classement HAR / ML.
6. **La combinaison est le meilleur modèle**, d'au moins 1 % de QLIKE sur le meilleur modèle seul, à tous les horizons.
7. **Ordre de grandeur** : tous les gains sur HAR restent < 10 % de QLIKE. HAR capte l'essentiel de la prévisibilité.

## 2026-12-01 — Phase 3B : résultats (confrontés à la pré-inscription du commit ef0dea0) et AMENDEMENT

**Fait**
- `qcs.volatility.features` : 19 variables point-in-time (dont VIX et séances depuis le dernier 10-K/10-Q disponible), filtre de cours figés.
- `qcs.volatility.gbm` (LightGBM), `qcs.volatility.sequences` (séquences, numpy pur), `qcs.volatility.nets` (LSTM, transformer, PyTorch).
- `python -m qcs.volatility.run_learners` : étapes en processus séparés (features → gbm → dryrun → nets → eval).
- 2 072 784 lignes de variables, 1 697 462 origines ; ≈ 1,355 M prévisions évaluées par horizon.
- 4 nouveaux tests rapides + 2 tests lents (`pytest -m slow` : déterminisme et apprentissage des réseaux) ; 133 tests rapides au total.

**Contraintes et incidents d'implémentation**
- **LightGBM et PyTorch ne cohabitent pas dans un même processus** : leurs runtimes OpenMP se bloquent (constaté, diagnostiqué par des sondes). Le code est découpé en modules qui ne se mélangent jamais, et les étapes tournent dans des processus séparés.
- **Règle de calendrier appliquée** : une année d'entraînement des deux réseaux = 980 s ; projection annuelle 3,5 h > 3 h de budget → ré-entraînement **tous les 2 ans** (7 entraînements). Décision prise par le script avant toute évaluation sur le test.
- Le transformer de 2025 a duré 4 h au lieu d'≈ 10 min (mise en veille de la machine) ; époques et perte normales, résultat non affecté.
- Le transformer a besoin de beaucoup plus d'exemples que le LSTM pour apprendre (test synthétique : corrélation 0,25 avec 6 000 exemples, 0,999 avec 30 000).

**Résultats** (échantillon filtré, commun à tous les modèles, 2013-2025)

| Modèle | QLIKE h=1 / 5 / 22 | Gain vs HAR groupé Duan | DM t (QLIKE) | QLIKE médiane (action, année) |
|---|---|---|---|---|
| Naïf | 1,799 / 0,694 / 0,516 | −6 % / −20 % / −47 % | +13,7 / +12,0 / +5,7 | 1,698 / 0,584 / 0,339 |
| GJR-GARCH | 1,779 / 0,679 / 0,567 | −5 % / −18 % / −61 % | +4,0 / +3,7 / +3,1 | 1,612 / 0,487 / 0,224 |
| HAR groupé Duan (référence) | 1,694 / 0,577 / 0,352 | — | — | 1,623 / 0,507 / 0,246 |
| LightGBM | 1,624 / 0,505 / 0,328 | +4,2 % / +12,5 % / +6,8 % | −11,7 / −13,1 / −1,1 | 1,560 / 0,445 / 0,205 |
| **LSTM** | **1,606 / 0,501 / 0,297** | **+5,2 % / +13,2 % / +15,5 %** | **−14,0 / −10,2 / −8,7** | **1,545 / 0,439 / 0,196** |
| Transformer | 1,627 / 0,505 / 0,303 | +4,0 % / +12,5 % / +13,7 % | −9,4 / −8,9 / −4,5 | 1,563 / 0,440 / 0,196 |
| Combinaison | 1,616 / 0,507 / 0,329 | +4,6 % / +12,1 % / +6,4 % | −16,7 / −13,1 / −2,1 | 1,558 / 0,450 / 0,224 |

MSE : différences non significatives entre la plupart des modèles appris et HAR (DM entre −2,1 et +1,1).

**Importances (LightGBM, gain moyen)** : h=1 : GK 5 j 34 %, GK 22 j 25 %, RV 22 j 10 %, VIX 7 % ; h=5 : GK 22 j 50 %, GK 5 j 18 %, RV 22 j 15 % ; h=22 : GK 22 j 55 %, RV 22 j 16 %, GK 5 j 12 %, dépôt comptable 4 %, volatilité du marché 3 %.

**AMENDEMENT n° 1 (post-hoc, 2026-12-01) : HAR enrichi de Garman-Klass.** Les modèles appris utilisent l'amplitude intrajournalière (Garman-Klass) que HAR ignore, et les importances montrent qu'elle domine. Pour séparer *information* et *modèle*, on ajoute un HAR linéaire groupé avec les mêmes variables GK, sur les mêmes fenêtres, avec la correction de Duan (`qcs.volatility.har_gk_posthoc`).

| Horizon | Gain HAR → HAR+GK (information) | Gain au-delà de HAR+GK (modèle) |
|---|---|---|
| 1 jour | +3,9 % | LSTM +1,3 % (t −5,6) ; LightGBM +0,2 % (n.s.) ; transformer 0 % (n.s.) |
| 5 jours | +8,6 % | LightGBM +4,3 % (t −6,5) ; LSTM +5,0 % (−4,8) ; transformer +4,3 % (−3,7) |
| 22 jours | +7,2 % | **LSTM +8,9 % (t −3,7) ; transformer +7,1 % (−6,3)** ; LightGBM −0,4 % (n.s.) |

**Confrontation aux attentes**
1. LightGBM bat HAR : +2-5 % à h = 1 et 5 (DM significatif), +1-3 % à h = 22 : ✅ à h = 1 (4,2 %) ; ❌ en ampleur à h = 5 (12,5 %, bien plus qu'attendu) ; ❌ à h = 22 (6,8 %, mais DM non significatif).
2. Gains plus grands pour les petites capitalisations et en stress : partiellement. Stress ✅ à h = 1 et 5, ❌ à h = 22 pour LightGBM (mais ✅ pour le LSTM : +23 % en stress contre +15 % en calme). Petites capitalisations ✅ à h = 22 seulement.
3. LSTM ≈ LightGBM (< 2 %) ; transformer ≤ LSTM : ✅ à h = 1 et 5 ; ❌ à h = 22 (le LSTM fait 9 points de mieux) ; transformer ≤ LSTM ✅ partout.
4. Importances (RV_m, GK, volatilité du marché ; VIX et dépôt comptable à court terme) : GK et RV_m ✅ ; volatilité du marché faible (≤ 3 %) ❌ ; VIX ✅ à h = 1 ; dépôt comptable plutôt à h = 22 ❌.
5. Le filtre ramène les échecs de GARCH sous 5 par horizon : ❌. Le filtre n'écarte que 207 origines : les cours figés d'Amcor étaient surtout *avant* son entrée dans l'indice, donc dans la fenêtre d'**estimation** de GARCH, pas dans les jours de prévision. Un filtre utile devrait porter sur la fenêtre d'estimation.
6. La combinaison est le meilleur modèle (≥ 1 %) : ❌. Le LSTM seul fait mieux ; inclure HAR et LightGBM, plus faibles à 22 jours, dégrade la moyenne.
7. Gains sur HAR < 10 % : ❌. 12 à 15 % à 5 et 22 jours.

**Lecture**
- **Le deep learning apporte un gain réel, significatif et robuste sur la volatilité** (contrairement aux rendements en phase 2) : le LSTM bat HAR de 5 à 15 % en QLIKE, à tous les horizons, en moyenne comme en médiane.
- **Mais une grosse partie de ce gain vient de l'information, pas du modèle** : un simple HAR linéaire avec l'amplitude intrajournalière (Garman-Klass) récupère environ les trois quarts du gain à 1 jour et les deux tiers à 5 jours. Sans cette décomposition, on aurait attribué au deep learning un mérite qui revient aux données.
- **La vraie valeur ajoutée des réseaux est à 22 jours** (+7 à +9 % au-delà de HAR+GK), et elle vient des modèles **séquentiels** (LSTM, transformer), pas de LightGBM : lire l'historique comme une séquence capte une dynamique que des moyennes à fenêtres fixes ratent.
- Les gains sont surtout en QLIKE, pas en MSE : ils portent sur la précision *relative* au quotidien, pas sur les journées extrêmes.

**Prochaine étape** : 3C (branchement de la meilleure prévision dans le modèle de risque du portefeuille), avec sa pré-inscription.

## 2026-12-01 — Phase 3C : PRÉ-INSCRIPTION (commitée seule, avant tout code)

**Question (CADRAGE §4.3 et §5, phase 3 : « gain mesuré sur le portefeuille »)** : remplacer le risque propre historique du modèle de risque par une prévision de volatilité améliore-t-il la calibration du risque et la performance des portefeuilles optimisés de la phase 2C ?

**Ce que je connais déjà** : en 2C, le modèle factoriel sous-estime le risque (statistique de biais 1,0 à 1,5) ; en 3B, le LSTM prévoit la volatilité à 22 jours mieux que HAR (+15 % en QLIKE). Rien n'a été calculé en combinant les deux.

**Protocole figé**
- Même optimiseur que 2C, configuration principale κ = 1 (IC 0,02, coût 20 pb, |w| ≤ 2 %, levier ≤ 2, volatilité ex ante ≤ 10 %, bêta nul), mêmes 11 signaux, mêmes dates de formation (2013-01 → 2025-11).
- **Trois modèles de risque**, qui ne diffèrent que par la variance propre d_i :
  - **R0** (référence, identique à 2C) : variance des résidus sur 252 séances ;
  - **R1** : d_i × ratio_i, avec ratio_i = (prévision LSTM de la variance totale moyenne sur 22 séances, faite à la date de formation) / (variance totale réalisée de l'action sur les 252 séances jusqu'à la date de formation), ratio borné à [0,25 ; 4] ;
  - **R2** : idem avec la prévision HAR groupé Duan (pour séparer « meilleure prévision » et « n'importe quel ajustement par une prévision »).
  - Quand une prévision manque (origine filtrée pour cours figés, action hors échantillon), ratio = 1 (retour à R0).
  - Les expositions B et la covariance des facteurs F restent celles de R0.
- La règle de Grinold utilise, dans chaque variante, la volatilité propre de *sa* variante (cohérence entre rendement attendu et risque).
- **Contrôle** : R0 doit redonner exactement les rendements de 2C (κ = 1).
- **Essais inscrits** : R1 et R2 × 11 signaux = **22 essais** (77 au total au registre). R0 n'est pas réinscrit (c'est 2C).
- **Mesures** : statistique de biais (écart-type de r / volatilité ex ante) et |biais − 1| ; volatilité réalisée et écart à la cible de 10 % ; Sharpe net 20 pb ; rotation ; bêta réalisé ; Sharpe dégonflé (77 essais). Étude annexe, non inscrite : calibration des portefeuilles par déciles (pondérés par la capitalisation) sous R0, R1, R2.

**Attentes 3C**
1. **Calibration** : la moyenne sur les 11 signaux de |biais − 1| des portefeuilles optimisés baisse d'au moins 30 % de R0 à R1 ; R2 améliore moins que R1.
2. **Volatilité réalisée** plus proche de la cible de 10 % avec R1 qu'avec R0 (écart absolu moyen réduit).
3. **Sharpe net** : pas de changement notable (différence moyenne R1 − R0 dans ±0,05). Un meilleur modèle de risque change le risque, pas l'alpha.
4. **Rotation** : un peu plus élevée avec R1 (+10 à +30 %), car une prévision à 22 jours varie plus d'un mois à l'autre qu'une variance sur 252 séances.
5. **Déciles** : biais de R1 plus proche de 1 que celui de R0 pour au moins 8 signaux sur 11.
6. **R1 contre R2** : R1 mieux calibré que R2 pour la majorité des signaux.
7. **Aucun** essai n'atteint un Sharpe dégonflé > 0,95.

## 2026-12-01 — Correction d'un défaut de reproductibilité (phase 2C)

**Découvert par le contrôle pré-inscrit de 3C** (« R0 doit redonner exactement 2C ») : écart de 5×10⁻⁴ sur un rendement mensuel. Diagnostic par élimination :
- deux exécutions dans un même processus : identiques ;
- deux processus, un seul fil de calcul : encore différents (2,7×10⁻⁵) ;
- deux processus avec `PYTHONHASHSEED` fixé : **identiques**.

**Cause** : l'univers de chaque date était un `set` Python. L'ordre de parcours d'un `set` de chaînes change d'un processus à l'autre (hachage aléatoire), donc l'ordre des actions transmis à l'optimiseur aussi. Dans les problèmes presque dégénérés (solutions « approchées » du solveur), un ordre différent change d'infimes arrondis, et l'écart se propage via les poids précédents.

**Correction** : actions triées avant la construction du modèle de risque (`run_optimized.risk_models`). Phase 2C recalculée (`--rerun` : pas de nouvelle inscription, second résultat ajouté au registre). Effet sur 2C : Sharpe net ±0,001 au plus, rotation ±0,0001, biais ±0,003. Aucune conclusion ne change.

**Leçon** : la reproductibilité ne se résume pas à fixer des graines aléatoires ; un ordre d'itération non déterministe suffit à la casser. C'est un contrôle pré-inscrit qui l'a révélé.

## 2026-12-01 — Phase 3C : résultats (confrontés à la pré-inscription du commit 4aae0b3)

**Fait**
- `qcs.portfolio.risk.adjust_specific_risk` : variance propre × (prévision à 22 j / variance réalisée sur 252 j), ratio borné [0,25 ; 4].
- `python -m qcs.portfolio.run_vol_risk` : R0 (2C), R1 (LSTM), R2 (HAR groupé Duan) ; contrôle R0 = 2C (écart 0 après correction) ; 22 essais inscrits (77 au registre).
- Prévision disponible pour 100 % des actions aux dates de formation.
- 1 nouveau test (134 au total).

**Résultats** (portefeuilles optimisés κ = 1, 11 signaux, 2013-2025)

| Moyenne sur 11 signaux | R0 | R1 (LSTM) | R2 (HAR) |
|---|---|---|---|
| \|biais − 1\| (optimisés) | 0,184 | 0,240 | 0,214 |
| Signaux mieux calibrés que R0 | — | 1 / 11 | 4 / 11 |
| \|vol. réalisée − 10 %\| | 1,50 % | 1,49 % | 1,61 % |
| Sharpe net 20 pb | −0,011 | −0,006 | −0,007 |
| Rotation | 0,270 | 0,258 | 0,277 |
| \|biais − 1\| (déciles, annexe) | 0,135 | 0,138 | 0,108 |

Rentabilité (le seul signal à alpha) : Sharpe net 0,61 (R0), 0,67 (R1), 0,64 (R2) ; DSR 0,41 / 0,50 / 0,45 (77 essais).

**Confrontation aux attentes**
1. |biais − 1| baisse d'au moins 30 % de R0 à R1 : ❌ (+30 % : la calibration se **dégrade**).
2. Volatilité réalisée plus proche de 10 % avec R1 : ❌ (inchangée).
3. Sharpe net inchangé (±0,05) : ✅ (+0,005 en moyenne).
4. Rotation +10 à +30 % avec R1 : ❌ (−5 %).
5. Déciles : R1 mieux calibré que R0 pour ≥ 8/11 : ❌ (5/11 ; en revanche R2 : 9/11).
6. R1 mieux calibré que R2 pour la majorité : ❌ (2/11).
7. Aucun DSR > 0,95 : ✅ (max 0,50).

**Lecture**
- **Une meilleure prévision de volatilité individuelle ne corrige pas le modèle de risque du portefeuille.** Dans un portefeuille diversifié (≈ 400 positions), les risques propres se compensent largement. La sous-estimation du risque (biais > 1) vient surtout de la structure de covariance (facteurs) et de la malédiction de l'optimiseur, qui se concentre là où le modèle se trompe. Modifier le niveau du risque propre, même avec la meilleure prévision de 3B, ne touche pas cette source.
- **Le LSTM fait même pire que HAR ici** : ses prévisions varient davantage d'un mois à l'autre, et l'optimiseur exploite ces variations (il se déplace vers les actions dont le risque prévu baisse).
- **Sur les déciles, non optimisés, l'ajustement HAR aide un peu** (0,135 → 0,108) : sans optimiseur pour exploiter les erreurs, une prévision plus réactive améliore légèrement la calibration.
- **Leçon de recherche** : un modèle meilleur sur sa propre métrique (QLIKE, prévision univariée) n'améliore pas forcément le système dans lequel on l'insère. C'est le résultat qui manquait pour boucler la phase 3, et il est négatif.
- Piste pour plus tard (à pré-inscrire si on la teste) : prévoir la volatilité des **facteurs** (et du marché) plutôt que des actions, puisque c'est la partie commune qui domine le risque d'un portefeuille diversifié.

**Conclusion de la phase 3** : la volatilité est prévisible, et le deep learning séquentiel y apporte un gain réel à 22 jours (+7 à +9 % au-delà d'un HAR à information égale). Mais ce gain de prévision individuelle ne se transmet pas au risque d'un portefeuille diversifié et optimisé.

**Prochaine étape** : phase 4 (deep learning sur les rendements) selon le cadrage, ou une phase 3D pré-inscrite sur la volatilité des facteurs.

## 2026-12-01 — Phase 4 : PRÉ-INSCRIPTION (commitée seule, avant tout code)

**Question (CADRAGE §4.1 et §5)** : un réseau de neurones (MLP, puis un modèle plus ambitieux) prédit-il mieux les rendements mensuels relatifs que les baselines de la phase 2 ? Critère de fin : tableau comparatif **avec intervalles de confiance**.

**Ce que je connais déjà** : phase 2 (seule la rentabilité tient après coûts ; composite, ridge et LightGBM n'apportent rien ; l'optimiseur neutralise les pertes) et phase 3 (le deep learning marche sur la volatilité, surtout grâce à l'information). La phase 4 garde **exactement les entrées de 2B** : aucune variable n'est ajoutée ou retirée au vu des résultats.

**Protocole figé**
- Entrées : les 8 rangs transversaux signés et leurs 8 indicateurs de valeur manquante (identiques à 2B).
- Cible : `target_rank` centré ; perte d'entraînement : MSE.
- Walk-forward identique à 2B : un modèle par année de test 2013 → 2025, entraînement jusqu'à octobre Y−1, validation sur les 24 derniers mois de la fenêtre (purge de 2 mois), arrêt précoce sur la perte de validation.
- **Ensemble de 5 graines** (0 à 4) pour chaque modèle : la prédiction est la moyenne des 5 réseaux (réduction de la variance d'initialisation, pratique de Gu, Kelly et Xiu 2020).
- **M3 — MLP** : 16 → 32 → 16 → 1, ReLU, dropout 0,2, weight decay 1e-3, Adam lr 1e-3, lots de 512, au plus 50 époques, patience 5.
- **M4 — Attention transversale** : chaque date est un ensemble d'actions. Encodage de chaque action (16 → 32), puis 2 couches d'auto-attention *entre les actions d'une même date* (2 têtes, d = 32, dropout 0,2), puis une sortie linéaire par action. L'attention permet au modèle d'apprendre des effets *relatifs* (une action comparée aux autres du mois). Un lot = une date ; au plus 50 époques, patience 5, weight decay 1e-3, Adam lr 1e-3.
- PyTorch seul dans le processus (pas de LightGBM), CPU, algorithmes déterministes.
- **Évaluation** (identique à 2B) : IC de rang (t de Newey-West), long-short décile 10 − 1 en pondération égale et par capitalisation, coûts 0/10/20/30 pb, exécution décalée d'une séance, alpha FF5 + momentum ; **et** portefeuille optimisé de 2C (κ = 1, code corrigé).
- **Intervalles de confiance** : bootstrap par blocs mobiles (blocs de 12 mois, 2 000 tirages, graine 42) pour le Sharpe net 20 pb et l'IC moyen, et pour les **différences** avec : composite, ridge, LightGBM (2B) et la référence « rentabilité seule » (non inscrite).
- **Essais inscrits** : 2 modèles × 3 constructions (déciles EW, déciles VW, optimisé κ = 1) = **6 essais** (83 au total au registre).

**Attentes**
1. **MLP** : IC de rang entre 0,005 et 0,01, non significatif (|t| < 2) ; Sharpe net des déciles VW < 0.
2. **Attention transversale** : pas meilleure que le MLP (IC à ±0,005) ; plus de dispersion entre graines (surapprentissage, ~150 dates d'entraînement seulement).
3. **Aucun des deux ne bat la rentabilité seule** (2013-2025 : IC 0,021, Sharpe net 0,69 en VW) ; l'intervalle de confiance de la différence de Sharpe (modèle − rentabilité), déciles VW, exclut 0.
4. **Optimisé (κ = 1)** : Sharpe net ramené près de 0 (|SR| < 0,3), comme les signaux sans alpha de 2C.
5. **MLP contre LightGBM (2B)** : différence d'IC moyen à ±0,005, intervalle de confiance contenant 0.
6. **Rotation des déciles** : entre 1,5 et 2,5 par mois (comme les modèles de 2B).
7. **Aucun** essai n'atteint un Sharpe dégonflé > 0,95.
8. **Ensemble** : l'IC de l'ensemble est ≥ à l'IC moyen des 5 graines prises séparément.

### Précision de protocole, phase 4 (2026-12-02, commitée avant tout résultat de test)

« Walk-forward identique à 2B » est appliqué littéralement : l'arrêt précoce choisit le nombre d'époques sur la validation, puis chaque réseau est **ré-entraîné sur toute la fenêtre** (comme ridge et LightGBM en 2B). Sans cela, les réseaux de 2013 n'auraient vu que 10 mois, contre 35 pour les baselines. Erreur de la pré-inscription : elle évoquait « ~150 dates d'entraînement » ; ce n'est vrai que des dernières années (35 mois en 2013). Seules des pertes de *validation* ont été vues (essai à blanc sur 2013, sans registre) : ≈ 0,0836, à peine plus que 1/12 = 0,0833, la perte d'une prédiction constante.

## 2026-12-02 — Phase 4 : résultats (confrontés à la pré-inscription a6c20f9, précisée par d0b7f73)

**Fait**
- `qcs.models.deep` : MLP et attention transversale, déterministes. `qcs.backtest.bootstrap` : blocs mobiles de 12 mois, appariés. `python -m qcs.models.run_deep` : étapes nets et eval en processus séparés.
- 2 modèles × 13 années × 5 graines = 130 réseaux (époques choisies sur la validation, puis ré-entraînement sur toute la fenêtre). 6 essais inscrits avant entraînement (83 au registre).
- Contrôle : prédictions 2013 (graine 0) recalculées dans un autre processus, écart 0.
- 2 tests rapides (136 au total) et 2 lents : déterminisme, apprentissage, pas de mélange entre dates, indifférence à l'ordre des actions.

**Résultats** (formations 2013-01 → 2025-11, 155 mois)

| Modèle | Construction | IC (t) | Sharpe brut | Sharpe net 20 pb [IC 95 %] | Alpha (t) | Rotation | DSR |
|---|---|---|---|---|---|---|---|
| MLP | déciles EW | −0,003 (−0,3) | +0,05 | −0,28 [−0,75 ; +0,34] | −2,3 % (−0,8) | 1,92 | 0,01 |
| MLP | déciles VW | idem | 0,00 | −0,33 [−0,76 ; +0,11] | −2,2 % (−0,9) | 2,07 | 0,00 |
| MLP | optimisé κ = 1 | idem | +0,02 | −0,04 [−0,57 ; +0,69] | −0,6 % (−0,3) | 0,19 | 0,00 |
| Attention | déciles EW | −0,007 (−0,7) | −0,52 | −0,89 [−1,32 ; −0,28] | −6,8 % (−2,4) | 1,73 | 0,00 |
| Attention | déciles VW | idem | −0,64 | −0,96 [−1,36 ; −0,35] | −8,3 % (−2,6) | 1,85 | 0,00 |
| Attention | optimisé κ = 1 | idem | −0,33 | −0,41 [−0,86 ; +0,11] | −2,9 % (−1,9) | 0,22 | 0,00 |

**Différences avec les baselines** (modèle − baseline, intervalles à 95 % appariés)

| Baseline | MLP, IC | MLP, Sharpe net VW | Attention, IC | Attention, Sharpe net VW |
|---|---|---|---|---|
| Composite | −0,012 [−0,037 ; +0,016] | +0,20 [−0,70 ; +1,11] | −0,016 [−0,039 ; +0,012] | −0,43 [−0,91 ; +0,38] |
| Ridge | 0,000 [−0,006 ; +0,006] | +0,21 [−0,09 ; +0,54] | −0,005 [−0,015 ; +0,006] | −0,42 [−0,97 ; +0,19] |
| LightGBM | −0,011 [−0,023 ; +0,001] | −0,22 [−0,70 ; +0,29] | −0,016 [−0,029 ; −0,001] | −0,85 [−1,44 ; −0,03] |
| Rentabilité seule (référence non inscrite) | −0,024 [−0,043 ; −0,001] | −1,03 [−1,57 ; −0,52] | −0,028 [−0,046 ; −0,007] | −1,66 [−2,26 ; −0,86] |

**Confrontation aux attentes** : 3 confirmées (3, 6, 7), 4 partielles (1, 2, 4, 5), 1 démentie (8).
1. MLP, IC de 0,005 à 0,01, non significatif, Sharpe net VW < 0 : partiel. Non significatif ✅, net négatif ✅, mais IC *négatif* (−0,003) ❌.
2. Attention pas meilleure, plus de dispersion entre graines : partiel. Écart d'IC −0,004 ✅ ; dispersion 2,5 fois plus forte sur la perte de validation ✅, mais égale sur l'IC de test (0,0023 contre 0,0022) ❌.
3. Aucun ne bat la rentabilité seule, l'intervalle exclut 0 : ✅.
4. Optimisé, |Sharpe net| < 0,3 : MLP ✅ (−0,04), attention ❌ (−0,41).
5. MLP contre LightGBM, écart d'IC à ±0,005 et intervalle contenant 0 : intervalle ✅ (de justesse), écart ❌ (−0,011).
6. Rotation 1,5-2,5 : ✅ (1,73 à 2,07).
7. Aucun DSR > 0,95 : ✅ (max 0,01).
8. Ensemble ≥ moyenne des graines : ❌ pour les deux (−0,0031 contre −0,0007 ; −0,0073 contre −0,0050).

**Lecture**
- **Aucun réseau ne prédit les rendements.** Sur la validation, la perte dépasse celle d'une prédiction constante (1/12) dans 45 % des entraînements pour le MLP, 80 % pour l'attention : le signal est trop faible pour être appris.
- **L'attention est le pire modèle**, avec un alpha significativement négatif. C'est cohérent avec un surapprentissage (hypothèse, non testée). Inverser son signe après coup serait du snooping.
- **Moyenner des graines n'aide pas quand il n'y a pas de signal** : on réduit la variance d'une prédiction sans contenu (interprétation).

**Limites**
- La rentabilité a été repérée en 2A sur une période qui recouvre ce test : l'écart en sa faveur est probablement surestimé.
- Les intervalles ne sont pas corrigés du nombre de comparaisons (40 intervalles) ; un bootstrap de blocs de 12 mois sur 155 mois n'a qu'une dizaine de blocs indépendants. Les bornes proches de 0 ne prouvent rien.
- Une seule architecture par famille, entrées limitées aux 8 features : le résultat ne dit pas que le deep learning échouerait avec plus de variables ou un univers plus large.

**Prochaine étape** : phase 5 (extension LLM) selon le cadrage, avec sa pré-inscription.

## 2026-12-02 — Phase 5 : PRÉ-INSCRIPTION (commitée seule, avant tout code)

**Question (CADRAGE §1 et §5)** : un signal tiré du texte des 10-K apporte-t-il de l'information **au-delà** des facteurs classiques ? Critère de fin : gain marginal mesuré au-delà des facteurs.

**Ce que je connais déjà** : les résultats des phases 2 à 4, sur la même période de rendements. Aucun signal textuel n'a été calculé. Seules des mesures de faisabilité ont été faites (tailles et nombres de dépôts, aucun rendement) : 9 292 10-K pour 603 CIK, dont **7 231 utiles** (de 27 mois avant la première présence dans le panel à la dernière) ; échantillon de 36 : 59 000 mots au médian, ≈ 33 Go bruts mais ≈ 2 Go compressés ; 9,6 Go libres sur le disque ; Apple M4, 16 Go.

**Hypothèse économique** : « Lazy Prices » (Cohen, Malloy et Nguyen, 2020). Une entreprise qui modifie beaucoup son rapport d'une année sur l'autre signale souvent un problème que le marché intègre lentement. On est **long les textes stables, short les textes qui changent**. Les 8-K (131 665 dépôts) sont laissés de côté : ils ne se comparent pas d'une année sur l'autre.

**La fuite propre aux modèles de langage.** Un modèle entraîné sur des textes récents peut avoir appris ce qui est arrivé ensuite à une entreprise ; dater les dépôts ne l'empêche pas. Parades :
1. **on ne demande aucun jugement au modèle** : il sert seulement à mesurer si deux textes de la même entreprise se ressemblent ;
2. un **témoin sans aucun modèle entraîné** (T1, comptage de mots) : il ne peut rien savoir du futur ;
3. pour le signal à embeddings (T2), la **conclusion porte sur la période postérieure à la publication du modèle** : premier dépôt public d'`all-MiniLM-L6-v2` le 2021-08-30 (historique Hugging Face), donc formations de 2021-09 à 2025-11, **51 mois**. Les mois antérieurs sont publiés à part, étiquetés « contaminés ». La révision et le hash des poids seront enregistrés ; si les poids ont été modifiés après cette date, le début de la période propre est repoussé d'autant.

**Protocole figé**
- **Dépôts** : 10-K uniquement (ni 10-K/A ni 10-KT), document principal, téléchargé depuis `sec.gov/Archives` avec le client SEC (débit, retries, cache brut compressé en écriture unique). Un dépôt illisible est compté, pas remplacé.
- **Disponibilité** : séance suivant la date de dépôt (règle de la phase 1). À la date de formation t, on prend le 10-K disponible le plus récent, à condition qu'il ait été déposé depuis moins de 425 jours ; on le compare au 10-K précédent de la même entité (successions de CIK comprises, dépôts du prédécesseur antérieurs à la succession), déposé 250 à 480 jours plus tôt. Sinon : signal manquant.
- **Texte** : suppression des balises, scripts, styles et en-têtes iXBRL, minuscules, espaces normalisés ; les nombres sont retirés.
- **T1 (témoin lexical)** : similarité cosinus des fréquences de mots (tf) du document entier entre les deux rapports.
- **T2 (embeddings)** : Items 1A et 7 extraits par leurs titres (dernière occurrence suivie d'au moins 500 mots avant l'item suivant ; sinon section manquante, et signal manquant si les deux manquent dans l'un des rapports) ; morceaux de 200 mots ; embedding moyen normalisé par section ; cosinus entre les deux rapports, moyenné sur les sections présentes dans les deux. Règle de calcul, fixée avant tout résultat : si un chronométrage projette plus de 3 h, on ne garde que 60 morceaux par section, régulièrement espacés.
- **Univers et cibles** : panel mensuel, formations 2013-01 → 2025-11 (155 mois). Les signaux sont transformés en rangs, orientés positivement (similaire = long).
- **Mesure principale, le gain marginal** : régression transversale chaque mois (Fama-MacBeth) de `target_rank` sur le rang textuel, les 8 rangs classiques et leurs indicateurs de valeur manquante, sur les actions ayant un signal textuel ; moyenne du coefficient du signal textuel et t de Newey-West (6 retards). Seuil : |t| > 2.
- **Mesures secondaires** : IC de rang, déciles (EW, VW), optimisé κ = 1, coûts 0/10/20/30 pb, exécution décalée, alpha FF5 + momentum, Sharpe dégonflé, intervalles de confiance (bootstrap par blocs de la phase 4) ; corrélation avec les 8 signaux ; couverture par année.
- **Essais inscrits** : 2 signaux × 3 constructions = **6 essais** (89 au registre), avant tout calcul de performance.

**Puissance, évaluée avant résultat** : avec l'écart-type mensuel d'IC observé en 2A (0,087 pour le signal le moins dispersé, 0,145 au médian), l'erreur-type d'un IC moyen est de 0,007 à 0,012 sur 155 mois, et de **0,013 à 0,021 sur 51 mois environ**. Seul un IC supérieur à ≈ 0,025 serait détectable sur la période propre de T2 : un résultat non significatif y sera **inconclusif**, et non la preuve d'une absence d'effet.

**Attentes**
1. Couverture : signal T1 disponible pour au moins 85 % des lignes à partir de 2013, T2 pour au moins 70 % (extraction des items imparfaite).
2. T1 : IC entre 0 et 0,010, non significatif (|t| < 2) : l'anomalie est publiée depuis 2020 et plus faible sur les grandes capitalisations.
3. Gain marginal (Fama-MacBeth) de T1 et de T2 sur 155 mois : |t| < 2.
4. T2 sur la période propre (51 mois) : |t| < 2, inconclusif.
5. T1 et T2 corrélés positivement entre eux (rang, 0,3 à 0,7) et peu corrélés aux 8 signaux (|corrélation| < 0,15 chacun).
6. Rotation faible (signal annuel) : moins de 0,6 par mois pour les déciles.
7. Pas de contraste net entre période contaminée et période propre pour T2 (écart d'IC < 0,01) : la similarité ne laisse guère de prise à la connaissance du futur.
8. Aucun Sharpe dégonflé > 0,95.

### Précisions de protocole, phase 5 (2026-12-02, commitées avant tout signal et tout rendement)

- Un document de moins de **5 000 mots** est compté comme illisible (souvent un renvoi vers une annexe) : signal manquant.
- Le « 10-K précédent » est le plus récent déposé 250 à 480 jours avant. Si le rapport disponible le plus récent n'a pas de précédent, le signal est manquant (pas de repli sur un rapport plus ancien).
- Fama-MacBeth : le signal textuel est un rang centré parmi les actions qui l'ont, sans imputation ; un indicateur constant un mois donné est ignoré ce mois-là. Le coefficient est aussi publié sans les contrôles, à titre descriptif.
- Période propre de T2 : formations de 2021-09 à 2025-11 (51 mois), comme pré-inscrit.
- Modèle : poids d'origine `pytorch_model.bin` (2021-08-30, inchangés depuis d'après l'historique Hugging Face ; sha256 c3a85f23…53baf256), et non la conversion `safetensors` de 2024. Moyenne des tokens, 256 tokens au plus par morceau de 200 mots.

## 2026-12-04 — Phase 5 : résultats

**Fait** : client SEC étendu aux documents d'archive ; téléchargement des 7 231 10-K (0 échec) ; analyse hors ligne (1 document illisible ; Item 1A trouvé à 92 %, Item 7 à 77 %) ; T1 (cosinus tf, 6 667 paires) ; T2 (embeddings `all-MiniLM-L6-v2` sur MPS, chronométrage projeté à 0,78 h, donc **sans** limite de morceaux, 6 435 paires) ; régression de Fama-MacBeth ; 6 essais inscrits avant tout calcul (**89 au registre**).

**Incident de code** (corrigé, sans effet de méthode) : un indicateur de valeur manquante constant sur toute une sous-période n'était jamais estimé, et le t de Newey-West plantait sur la colonne vide. `fama_macbeth` renvoie désormais NaN dans ce cas (test ajouté). L'inscription des essais saute ceux déjà inscrits, pour qu'une relance n'inscrive rien deux fois.

**Résultats** (`results/phase5/`)

| | T1 | T2 |
|---|---|---|
| Couverture 2013-2025 | 98,6 à 99,7 % | 94,3 à 97,1 % |
| IC, 155 mois (t) | 0,0078 (1,66) | −0,0021 (−0,52) |
| IC contaminé, 104 mois / propre, 51 mois | 0,0053 / 0,0131 (t 2,34) | −0,0069 / 0,0077 |
| **Fama-MacBeth avec contrôles, 155 mois (t)** | **0,0035 (0,87)** | **−0,0020 (−0,52)** |
| Fama-MacBeth avec contrôles, période propre (t) | 0,0032 (0,59) | 0,0065 (0,92) |
| Sharpe net 20 pb EW / VW / optimisé | 0,32 / 0,07 / 0,20 | −0,05 / 0,25 / 0,32 |
| Alpha FF5+mom, meilleur (t) | 2,9 %/an (1,69), EW | 3,1 %/an (2,68), optimisé |
| Rotation EW / VW / optimisé | 0,43 / 0,44 / 0,14 | 0,41 / 0,40 / 0,14 |
| DSR, meilleur | 0,16 | 0,11 |

Corrélations de rang : T1-T2 0,22 ; avec les 8 signaux, |ρ| ≤ 0,08 (T1) et ≤ 0,05 (T2).

**Confrontation aux attentes**
1. ✔ Couverture T1 ≥ 85 % et T2 ≥ 70 %.
2. ✔ IC de T1 = 0,008, entre 0 et 0,010, |t| = 1,7 < 2.
3. ✔ Gain marginal sur 155 mois : t = 0,87 (T1) et −0,52 (T2).
4. ✔ T2 propre : t = 0,92, **inconclusif** (puissance insuffisante sous ≈ 0,025 d'IC).
5. ✘ en partie : faible corrélation aux 8 signaux tenue, mais T1-T2 = 0,22 < 0,3. Les deux mesurent des choses différentes (document entier par les mots contre deux sections par le sens), et T1 est écrasé par les mots courants (médiane 0,9987).
6. ✔ Rotation 0,40 à 0,44 par mois (< 0,6).
7. ✘ Écart d'IC propre/contaminé de T2 = 0,015 > 0,01, mais **dans le sens opposé à une fuite** (meilleur sur la période propre) ; les deux IC sont non significatifs.
8. ✔ Aucun DSR > 0,95 (max 0,16).

**Lecture.** Le texte des 10-K, mesuré par similarité d'une année sur l'autre, n'apporte pas d'information au-delà des 8 facteurs sur le S&P 500 2013-2025. Deux chiffres attirent l'œil et ne doivent **pas** être mis en avant : l'IC de T1 sur les 51 derniers mois (t = 2,3, mais t = 0,6 avec contrôles, et la période propre ne concerne que T2) et l'alpha de T2 optimisé (t = 2,7, mesure secondaire, DSR 0,11). Explications plausibles : anomalie publiée (document de travail dès 2018), grandes capitalisations très suivies, extraction de l'Item 7 imparfaite.

**Prochaine étape** : phase 6 (rapport, README, nettoyage).

## 2026-12-07 — Phase 6 : rédaction, reproductibilité, nettoyage

**Principe** : aucune nouvelle expérience. Le registre reste à 89 essais ; le rapport ne met en forme que des résultats existants.

**Fait**
- `qcs.report.build` : 5 figures et 5 tableaux, plus 60 macros LaTeX, générés depuis `results/`. Aucun nombre du rapport n'est recopié à la main.
- `report/report.tex` → `report/report.pdf` (9 pages, en anglais, compilé avec `tectonic`) : questions, données point-in-time, méthode, résultats rendements / volatilité / portefeuille, limites, conclusion, liste des 89 essais en annexe.
- **Sharpe dégonflé recalculé avec les 89 essais** (le registre garde la valeur calculée au moment de chaque phase). Rentabilité 2A : 0,74 (16 essais) → **0,43** ; meilleur essai : 0,48 (`2C-op_profitability-k0.5-v1`) ; aucun > 0,5 ; référence « rentabilité seule » (jamais inscrite) : 0,51. Calcul descriptif à partir des statistiques stockées, sans nouveau backtest.
- `qcs.reproduce` : toutes les phases en une commande, écrites dans `results_repro/` avec leur propre registre (variable `QCS_RESULTS_DIR`), puis comparées fichier par fichier à `results/`. **Phases 2A et 2B relancées : 10 fichiers sur 10 identiques au bit près**, registre officiel inchangé.
- Nettoyage : version 1.0.0, licence MIT, extras `report` et `all`, intégration continue GitHub (lint + 146 tests rapides, sans PyTorch), `docs/biais.md` mis à jour (§10 : comparaison French, mentions « prévue » périmées corrigées), README final avec figures.

**Décisions**
- Rapport en anglais (public visé : fonds et labos IA bancaires) ; guide et journal restent en français.
- Le DSR final remplace celui du registre dans le rapport et le README ; les détails par phase du README gardent les valeurs d'époque, avec une note.
- Le dossier `notebooks/` (vide) est gardé : il est prévu par les conventions du projet pour l'exploration.

**Limites restantes (écrites dans le rapport)** : biais de survie non quantifiable sans CRSP ; définition de la rentabilité différente de celle de French (corrélation 0,37) ; extraction imparfaite de l'Item 7 ; coûts sans impact de marché.

**Prochaine étape** : relecture du rapport par Valentin ; puis, avec son accord, passage du dépôt en public (critère de fin du cadrage).

## 2026-12-08 — Clôture du projet

- Relecture du rapport : trois inexactitudes corrigées (biais des portefeuilles optimisés 0,99 à 1,52 et non l'annexe sur les déciles ; attente ratée du momentum ; comparaison French en 30/30). Figures PDF générées sans date de création (génération reproductible).
- Intégration continue verte sur GitHub (≈ 50 s : lint + 146 tests rapides).
- Historique complet vérifié avant publication : aucun secret, aucun fichier `.env`, aucune donnée brute. L'adresse e-mail de l'auteur apparaît dans les commits (choix assumé).
- **Dépôt rendu public** (2026-12-08), avec description, mots-clés et badges.

**Tous les critères de fin du cadrage sont remplis** : phases 1 à 6 terminées, rapport relu, dépôt public.

**Pistes ouvertes** (hors cadrage) : approfondir « information ou modèle » en volatilité sur d'autres univers ; aligner la définition de la rentabilité sur celle de French ; relancer les phases 2C à 5 avec `qcs.reproduce` pour vérifier leur reproductibilité.
