# Inventaire des biais des données gratuites

Chaque biais est **mesuré**, pas seulement mentionné. Les chiffres sont remplis au fil de la phase 1.

| Biais | Source | Mesure | Statut |
|---|---|---|---|
| Survie (prix manquants des titres sortis de la cote) | Yahoo | Part des membres à date sans prix, par année | **Mesuré** (§3) |
| Identification des sociétés sorties de l'indice | SEC (correspondance ticker → CIK actuelle seulement) | Part des membres résolus en CIK, par année | **Mesuré** (§1) |
| Qualité de la liste historique S&P 500 | fja05680/sp500 | Tickers renommés après coup (non point-in-time) | Constaté, à quantifier (§2) |
| Révisions des fondamentaux | SEC XBRL | Part des valeurs modifiées par un dépôt ultérieur (10-K/A, retraitement) | À mesurer (étape 4) |
| Couverture XBRL | SEC XBRL | Part des entreprises sans tag clé, par année (attendue faible avant 2011) | À mesurer (étape 4) |
| Snapshot des API SEC | SEC | Date de téléchargement conservée dans le cache (`data/raw/sec/<date>/`) | En place (étape 2) |

## 1. Identification ticker → CIK (mesure du 2026-11-30)

Méthode : correspondance SEC actuelle (`company_tickers.json`), validée par la présence de rapports périodiques (10-K/10-Q) **au début ET à la fin** de l'intervalle d'appartenance (à 120 jours près). Les tickers non résolus sont **conservés** et comptés, jamais supprimés.

Sur les 877 intervalles d'appartenance qui recoupent 2009-01-01 → 2025-12-31 :

| Statut | Intervalles |
|---|---|
| Résolus (ticker actuel, validé) | 584 |
| Rejetés (ticker réutilisé, ou réorganisation en holding : voir plus bas) | 49 |
| Non résolus (ticker inconnu de la SEC aujourd'hui) | 244 |

Part des membres de l'indice résolus en CIK, au dernier snapshot de chaque année :

| Année | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Couverture | 62 % | 63 % | 65 % | 67 % | 68 % | 69 % | 72 % | 75 % | 78 % | 80 % | 83 % | 85 % | 87 % | 91 % | 92 % | 94 % | 95 % |

**Lecture.** La couverture baisse quand on remonte dans le temps : c'est la signature du biais de survie. Les sociétés qui manquent sont celles qui ont **disparu** (rachats, faillites, fusions). Si on travaillait seulement avec les sociétés résolues, l'échantillon de 2010 serait composé aux deux tiers de « survivants », et les résultats seraient trop optimistes.

**Exemples de tickers réutilisés détectés** : `S` (Sprint → SentinelOne), `APC` (Anadarko → ARKO Petroleum), `SNDK` (ancien SanDisk → nouveau Sandisk), `DOW` (Dow Chemical → Dow Inc.), `DELL` (Dell Inc. → Dell Technologies).

**Correction du 2026-11-30.** La première version ne demandait qu'un dépôt *quelque part* dans l'intervalle. Pour un intervalle encore ouvert, un seul dépôt récent suffisait : `IR` (Ingersoll-Rand plc jusqu'en 2020, puis l'ex-Gardner Denver) et `FOX`/`FOXA` (21st Century Fox, puis la nouvelle Fox Corp) étaient associés au mauvais CIK. Le problème a été découvert en croisant avec les prix Yahoo (historique « partiel »). Le contrôle exige désormais une activité aux deux bouts.

**Réorganisations en holding (faux rejets, à traiter à l'étape 4).** Une vingtaine de rejets ne sont pas des réutilisations, mais la **même entreprise** sous une nouvelle entité juridique, donc avec un nouveau CIK : `GOOGL`/`GOOG` (Google Inc. → Alphabet, 2015), `MDT` (→ Medtronic plc, 2015), `DIS` (2019), `CI` (2018), `AVGO`, `ICE` (2013), `ETN` (2012), `BLK` (2024), `XRX` (2019), `APA` (2021), `PRGO`, `FTI`, `BG`, `XOM` (2026)… L'action est continue (Yahoo a l'historique complet sous le même ticker), mais les comptes d'avant la réorganisation sont sous l'**ancien** CIK. Il faudra une table de successions (prédécesseur → successeur, sourcée) avant d'extraire les fondamentaux.

**Risque résiduel** : un ticker repris par une société déjà active aux deux bouts de l'intervalle passerait le contrôle. Ce cas est jugé rare ; on pourra le vérifier avec l'historique des noms (`formerNames`).

## 2. Qualité de la liste historique S&P 500

Source : dépôt `fja05680/sp500` (licence MIT), figé au commit `a2430f2`. Il couvre 2 720 snapshots, du 1996-01-02 au 2026-08-18, avec 496 à 507 membres par snapshot depuis 2010.

- **Tickers renommés après coup.** Exemple : `AABA` apparaît dès 2015, alors que Yahoo cotait sous `YHOO` jusqu'en 2017. Une partie de la liste n'est donc pas strictement point-in-time sur les tickers. Les **dates d'appartenance** ne sont pas affectées, mais la correspondance avec les prix doit en tenir compte.
- **Fin de la source au 2026-08-18.** Quelques membres actuels (`KVUE`, `WBD`, `PSKY`) ne sont plus reconnus par la SEC à la date de téléchargement : ce sont probablement des changements récents.

## 3. Disponibilité des prix Yahoo (mesure du 2026-11-30)

Méthode : une requête mensuelle légère par ticker (853 tickers) sur l'API chart de Yahoo, puis comparaison de l'historique disponible avec chaque intervalle d'appartenance.

| Statut identifiant \ prix | Aucun prix (404) | Prix d'une autre société | Complets | Partiels |
|---|---|---|---|---|
| Résolus (ancienne règle) | 0 | 1 | 599 | 4 |
| Rejetés (ancienne règle) | 0 | 24 | 4 | 1 |
| Non résolus | 219 | 23 | 2 | 0 |

Part des membres de l'indice ayant un prix Yahoo à la date du dernier snapshot de l'année :

| Année | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Avec prix | 65 % | 66 % | 68 % | 70 % | 71 % | 72 % | 75 % | 78 % | 81 % | 83 % | 86 % | 88 % | 90 % | 93 % | 95 % | 96 % | 98 % |

**Lecture.**
- **Yahoo ne garde aucun historique pour les sociétés disparues** : il renvoie une erreur 404 (YHOO, CELG, TWTR, XLNX…). Le trou de l'univers est donc de **35 % en 2009**.
- Les sociétés sans CIK sont presque exactement celles sans prix : résoudre leur CIK n'apporterait aucun prix.
- **Ticker réutilisé = prix d'une autre société.** `S` renvoie SentinelOne (depuis 2021) et non Sprint ; `FB` renvoie un produit coté en 2025 sans rapport avec Facebook. Tout téléchargement par ticker doit vérifier que l'historique couvre le **début** de l'intervalle d'appartenance.
- **Stooq** bloque désormais les téléchargements automatiques (vérification de navigateur en JavaScript). Il n'est plus utilisable comme source automatique, et contourner cette protection est exclu.
