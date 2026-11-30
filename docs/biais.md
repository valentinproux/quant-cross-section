# Inventaire des biais des données gratuites

Chaque biais est **mesuré**, pas seulement mentionné. Les chiffres sont remplis au fil de la phase 1.

| Biais | Source | Mesure | Statut |
|---|---|---|---|
| Survie (prix manquants des titres sortis de la cote) | Yahoo / Stooq | Part de l'univers S&P 500 à date sans prix, par année | À mesurer (étape 6) |
| Identification des sociétés sorties de l'indice | SEC (correspondance ticker → CIK actuelle seulement) | Part des membres résolus en CIK, par année | **Mesuré** (§1) |
| Qualité de la liste historique S&P 500 | fja05680/sp500 | Tickers renommés après coup (non point-in-time) | Constaté, à quantifier (§2) |
| Révisions des fondamentaux | SEC XBRL | Part des valeurs modifiées par un dépôt ultérieur (10-K/A, retraitement) | À mesurer (étape 4) |
| Couverture XBRL | SEC XBRL | Part des entreprises sans tag clé, par année (attendue faible avant 2011) | À mesurer (étape 4) |
| Snapshot des API SEC | SEC | Date de téléchargement conservée dans le cache (`data/raw/sec/<date>/`) | En place (étape 2) |

## 1. Identification ticker → CIK (mesure du 2026-11-30)

Méthode : correspondance SEC actuelle (`company_tickers.json`), validée par la présence de rapports périodiques (10-K/10-Q) pendant l'intervalle d'appartenance. Les tickers non résolus sont **conservés** et comptés, jamais supprimés.

Sur les 877 intervalles d'appartenance qui recoupent 2009-01-01 → 2025-12-31 :

| Statut | Intervalles |
|---|---|
| Résolus (ticker actuel, validé) | 604 |
| Rejetés (ticker réutilisé par une autre société) | 29 |
| Non résolus (ticker inconnu de la SEC aujourd'hui) | 244 |

Part des membres de l'indice résolus en CIK, au dernier snapshot de chaque année :

| Année | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Couverture | 64 % | 66 % | 68 % | 70 % | 71 % | 72 % | 75 % | 78 % | 81 % | 83 % | 86 % | 88 % | 90 % | 94 % | 95 % | 97 % | 98 % |

**Lecture.** La couverture baisse quand on remonte dans le temps : c'est la signature du biais de survie. Les sociétés qui manquent sont celles qui ont **disparu** (rachats, faillites, fusions). Si on travaillait seulement avec les sociétés résolues, l'échantillon de 2010 serait composé aux deux tiers de « survivants », et les résultats seraient trop optimistes.

**Exemples de tickers réutilisés détectés** : `S` (Sprint → SentinelOne), `APC` (Anadarko → ARKO Petroleum), `SNDK` (ancien SanDisk → nouveau Sandisk), `DOW` (Dow Chemical → Dow Inc.), `DELL` (Dell Inc. → Dell Technologies).

**Risque résiduel** : un ticker réutilisé par une société qui déposait *déjà* des rapports à l'époque passerait le contrôle (faux positif). Ce cas est jugé rare ; à vérifier par un contrôle des noms (historique `formerNames` de la SEC).

## 2. Qualité de la liste historique S&P 500

Source : dépôt `fja05680/sp500` (licence MIT), figé au commit `a2430f2`. Il couvre 2 720 snapshots, du 1996-01-02 au 2026-08-18, avec 496 à 507 membres par snapshot depuis 2010.

- **Tickers renommés après coup.** Exemple : `AABA` apparaît dès 2015, alors que Yahoo cotait sous `YHOO` jusqu'en 2017. Une partie de la liste n'est donc pas strictement point-in-time sur les tickers. Les **dates d'appartenance** ne sont pas affectées, mais la correspondance avec les prix doit en tenir compte.
- **Fin de la source au 2026-08-18.** Quelques membres actuels (`KVUE`, `WBD`, `PSKY`) ne sont plus reconnus par la SEC à la date de téléchargement : ce sont probablement des changements récents.
