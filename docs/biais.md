# Inventaire des biais des données gratuites — v1 (fin de la phase 1, 2026-11-30)

Chaque biais est **mesuré**, pas seulement mentionné. Ce document se lit en deux temps : la synthèse ci-dessous (2 minutes), puis le détail chiffré par section.

## Synthèse

| # | Biais | Ampleur mesurée | Effet probable sur les résultats | Traitement |
|---|---|---|---|---|
| 1 | **Survie** : pas de prix gratuits pour les sociétés radiées | 37 % des membres de l'indice sans prix utilisable fin 2009, 3 % fin 2025 (§3, §4) | **Optimiste** sur les rendements moyens (les faillites manquent) ; ambigu pour une stratégie long-short (les rachats, souvent à prime, manquent aussi) | Mesuré par année ; comparé en phase 2A aux jambes « Big » des facteurs French (univers complet) : écarts non significatifs, sauf la value, dans le sens **opposé** au biais attendu (§10) |
| 2 | **Rendements de radiation absents** | Cible présente à 100 % : aucune radiation observable dans le panel (§7) | **Optimiste** | Documenté ; même comparaison qu'en 1 |
| 3 | **Effacement par Yahoo dès la radiation** | 11 sociétés radiées en 2025-2026 déjà réduites à quelques séances (§4) | L'échantillon dépend de la date de téléchargement | Réponses brutes conservées en snapshots datés |
| 4 | **Tickers réutilisés ou repris** | 30 intervalles rejetés côté SEC ; 38 séries de prix d'une autre société, 5 reprises en cours d'intervalle, 7 séries de gré à gré (§1, §4) | Sans traitement : prix et comptes d'une autre société (erreurs graves) | Contrôles SEC (début et fin d'intervalle), dates et liquidité des séries ; correction manuelle `DD` |
| 5 | **Réorganisations en holding** (Google → Alphabet…) | 19 successions de CIK (§1) | Sans traitement : fondamentaux manquants ou dépôts de filiale | Table de successions sourcée ; dépôts du prédécesseur limités à avant la succession |
| 6 | **Liste S&P 500 non strictement point-in-time sur les tickers** | Ex. `AABA` dès 2015 au lieu de `YHOO` (§2) | Dates d'appartenance justes ; correspondance avec les prix parfois perdue | Documenté |
| 7 | **Révisions comptables** | 5 à 16 % des périodes révisées selon le concept, 2 à 9 % de plus de 1 % (§6) | Sans traitement : fuite d'information (ex. Apple 2008) | Point-in-time strict : version disponible à la date de formation |
| 8 | **Couverture XBRL avant 2011** | 5 % de lignes complètes en déc. 2009, 50 % en 2010, 70-76 % ensuite (§6, §7) | Échantillon réduit et différent en 2010 | Évaluation des modèles à partir de 2011 (`period.evaluation_start`) |
| 9 | **Nombre d'actions** : classes multiples, erreurs de saisie | ≈ 3 % de taille manquante ; 165 erreurs d'unité nettoyées (§7) | Faible : quelques grandes capitalisations sans taille (Alphabet, Berkshire) | Nettoyage point-in-time, capitalisation plausible imposée (200 M$ – 5 000 Md$) |
| 10 | **Facteurs Fama-French** : révisions, arrondi du RF | RF quotidien arrondi : jusqu'à 22 % d'erreur mensuelle (§5) | Biais sur les rendements en excès quotidiens | `rf_precise` recalculé ; version CRSP figée |
| 11 | **Exécution à la clôture du jour de formation** | — | Légèrement **optimiste** (on suppose pouvoir trader au cours qui sert à calculer la feature) | Test de robustesse prévu en phase 2 : exécution décalée d'un jour |
| 12 | **Secteur (SIC) actuel appliqué à tout l'historique** | — | Faible | Documenté |

**Garanties de non-fuite** (§8) : test de troncature (features identiques avec ou sans les données postérieures), contrôle ligne par ligne des dates de disponibilité comptables, et cohérence des rendements quotidiens et mensuels.

**Corrections manuelles** (toutes sourcées, vérifiées à la main) :
- `configs/cik_successions.csv` : 19 successions de CIK ;
- `configs/ticker_overrides.csv` : 1 correspondance ticker → CIK (`CCEP`) ;
- `configs/price_overrides.csv` : 1 série de prix d'une autre société (`DD` avant 2017 = Dow Chemical) ;
- `configs/xbrl_concepts.yaml` : étiquettes de repli, dont `SalesRevenueGoodsNet` ajoutée après mesure.

## Inventaire détaillé

| Biais | Source | Mesure | Statut |
|---|---|---|---|
| Survie (prix manquants des titres sortis de la cote) | Yahoo | Part des membres à date sans prix utilisable, par année | **Mesuré** (§3, §4) |
| Qualité des prix quotidiens | Yahoo | Jours manquants, sauts, séries d'une autre société | **Mesuré** (§4) |
| Identification des sociétés sorties de l'indice | SEC (correspondance ticker → CIK actuelle seulement) | Part des membres résolus en CIK, par année | **Mesuré** (§1) |
| Qualité de la liste historique S&P 500 | fja05680/sp500 | Tickers renommés après coup (non point-in-time) | Constaté, à quantifier (§2) |
| Révisions des fondamentaux | SEC XBRL | Part des valeurs modifiées par un dépôt ultérieur (10-K/A, retraitement) | **Mesuré** (§6) |
| Couverture XBRL | SEC XBRL | Part des entreprises sans tag clé, par année (attendue faible avant 2011) | **Mesuré** (§6) |
| Révisions et arrondis des facteurs Fama-French | Kenneth French Data Library | Version CRSP figée, arrondi du taux sans risque | **Mesuré** (§5) |
| Rendements de radiation absents | Yahoo | Cibles manquantes pour cause de radiation | **Mesuré** (§7) |
| Snapshot des API SEC | SEC | Date de téléchargement conservée dans le cache (`data/raw/sec/<date>/`) | En place (étape 2) |

## 1. Identification ticker → CIK (mesure du 2026-11-30)

Méthode : correspondance SEC actuelle (`company_tickers.json`), validée par la présence de rapports périodiques (10-K/10-Q) **au début ET à la fin** de l'intervalle d'appartenance (à 120 jours près). Les tickers non résolus sont **conservés** et comptés, jamais supprimés.

Sur les 877 intervalles d'appartenance qui recoupent 2009-01-01 → 2025-12-31 :

| Statut | Intervalles |
|---|---|
| Résolus (ticker actuel, validé) | 582 |
| Résolus par succession de CIK (morceaux d'intervalles, voir plus bas) | 36 |
| Résolus par correction manuelle | 1 |
| Rejetés (ticker réutilisé par une autre société) | 30 |
| Non résolus (ticker inconnu de la SEC aujourd'hui) | 244 |

Part des membres de l'indice résolus en CIK, au dernier snapshot de chaque année :

| Année | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Couverture | 62 % | 63 % | 65 % | 67 % | 68 % | 69 % | 72 % | 75 % | 78 % | 80 % | 83 % | 85 % | 87 % | 91 % | 92 % | 94 % | 95 % |

**Lecture.** La couverture baisse quand on remonte dans le temps : c'est la signature du biais de survie. Les sociétés qui manquent sont celles qui ont **disparu** (rachats, faillites, fusions). Si on travaillait seulement avec les sociétés résolues, l'échantillon de 2010 serait composé aux deux tiers de « survivants », et les résultats seraient trop optimistes.

**Exemples de tickers réutilisés détectés** : `S` (Sprint → SentinelOne), `APC` (Anadarko → ARKO Petroleum), `SNDK` (ancien SanDisk → nouveau Sandisk), `DOW` (Dow Chemical → Dow Inc.), `DELL` (Dell Inc. → Dell Technologies).

**Correction du 2026-11-30.** La première version ne demandait qu'un dépôt *quelque part* dans l'intervalle. Pour un intervalle encore ouvert, un seul dépôt récent suffisait : `IR` (Ingersoll-Rand plc jusqu'en 2020, puis l'ex-Gardner Denver) et `FOX`/`FOXA` (21st Century Fox, puis la nouvelle Fox Corp) étaient associés au mauvais CIK. Le problème a été découvert en croisant avec les prix Yahoo (historique « partiel »). Le contrôle exige désormais une activité aux deux bouts.

**Réorganisations en holding (traitées le 2026-11-30 par `configs/cik_successions.csv`).** Une vingtaine de rejets ne sont pas des réutilisations, mais la **même entreprise** sous une nouvelle entité juridique, donc avec un nouveau CIK : `GOOGL`/`GOOG` (Google Inc. → Alphabet, 2015), `MDT` (→ Medtronic plc, 2015), `DIS` (2019), `CI` (2018), `AVGO`, `ICE` (2013), `ETN` (2012), `BLK` (2024), `XRX` (2019), `APA` (2021), `PRGO`, `FTI`, `BG`, `XOM` (2026)… L'action est continue (Yahoo a l'historique complet sous le même ticker), mais les comptes d'avant la réorganisation sont sous l'**ancien** CIK. Une table de 19 successions sourcées (prédécesseur → successeur, date du formulaire 8-K12B) découpe désormais chaque intervalle concerné, et chaque CIK est validé par ses dépôts sur son propre morceau. `CCEP` est traité par une correction manuelle : son intervalle appartient entièrement à Coca-Cola Enterprises.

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

## 4. Prix quotidiens Yahoo (téléchargement complet du 2026-11-30)

854 tickers demandés (univers 2009-2025 + SPY), 639 avec des données, 2 681 948 lignes quotidiennes (2008-01-02 → 2026-11-27).

**Statut de la série de prix pour chacun des 877 intervalles d'appartenance :**

| Statut | Intervalles | Signification |
|---|---|---|
| `ok` | 597 | La série couvre l'intervalle et passe le contrôle de liquidité |
| `no_data` | 219 | Yahoo n'a rien (erreur 404 : titre radié) |
| `other_company` | 38 | La série commence après la fin de l'intervalle : ticker réutilisé |
| `purged` | 11 | Yahoo ne garde que les dernières séances (historique effacé à la radiation) |
| `suspect_illiquid` | 7 | Volume médian < 5 M$/jour : invraisemblable pour un membre du S&P 500 |
| `late_start` | 5 | La série commence pendant l'intervalle : ticker repris par une autre société |

**Couverture finale** (membres avec un prix utilisable, au dernier snapshot de l'année) :

| Année | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Couverture | 63 % | 65 % | 67 % | 70 % | 71 % | 72 % | 75 % | 78 % | 80 % | 82 % | 85 % | 88 % | 89 % | 93 % | 94 % | 96 % | 97 % |

**Constats.**
- **L'effacement est immédiat.** `AVB`, `EA`, `EQR`, `KVUE`, `PSKY`, `WBD`, `ANSS`, `CMA`, `LEG`, `QRVO` et `TGNA`, radiées en 2025-2026, n'ont déjà plus qu'une ou quelques séances sur Yahoo. Un téléchargement fait un an plus tôt les aurait eues. Le biais de survie d'une source gratuite **dépend de la date de téléchargement** : c'est pourquoi les réponses brutes sont conservées en snapshots datés.
- **Tickers repris par des titres de gré à gré.** `CPWR` (Compuware), `EP` (El Paso), `GR` (Goodrich), `GENZ` (Genzyme), `KG` (King Pharmaceuticals) et `BBT` (BB&T) désignent aujourd'hui des titres quasi illiquides dont l'historique couvre toute la période. Ils passaient le contrôle par les dates (et pour `CPWR` et `EP`, aussi le contrôle SEC). Ils sont détectés par le volume en dollars. `PARA` est une série corrompue (dividendes de 10 000 $, cours à 25 700 $).
- **Qualité des séries retenues.** Jours manquants par rapport au calendrier de SPY : 117 au total, sur 2 tickers (`GR`, `PARA`, tous deux écartés). Aucun cours nul ou négatif. Aucun saut > 50 % un jour de split. - **Correction manuelle `DD`.** Avant 2017-09, l'historique Yahoo de `DD` est celui de **Dow Chemical** (clôture du 30/12/2016 : 57,22 $, le cours de Dow ; DuPont cotait ≈ 73 $). Aucun contrôle automatique ne pouvait le voir. L'intervalle DuPont 1996-2017 est donc forcé en `other_company` (`configs/price_overrides.csv`).
- Les rendements > 50 % qui restent dans les intervalles retenus sont réels (AIG et banques en 2008-2009, Moderna, OXY en mars 2020).
- **Rendement total vs `adjclose` de Yahoo.** 226 écarts > 0,1 point, dont 225 des jours de détachement de dividende important (REIT, dividendes exceptionnels). Ils viennent de la formule, pas d'une erreur de données (voir `docs/guide.md`, §8).

## 5. Facteurs Fama-French (téléchargement du 2026-11-30)

Fichiers : 5 facteurs (2x3) et momentum, quotidiens et mensuels, **version CRSP 202609**, du 1963-07-01 au 2026-09-30. Aucune valeur manquante sur 2009-2025.

- **Révisions.** French recalcule tout l'historique à chaque mise à jour de CRSP : les valeurs passées changent légèrement d'une version à l'autre. La version est enregistrée dans les métadonnées du cache et dans `data/interim/factors/checks.json`. L'ampleur des révisions sera mesurée en comparant deux versions.
- **Arrondi du taux sans risque quotidien.** Le RF quotidien publié est arrondi à 0,01 % : sur 2009-2025, il ne prend que trois valeurs (0,00 %, 0,01 %, 0,02 %). Composé sur un mois, il s'écarte du RF mensuel publié jusqu'à 0,10 point, soit +22 % d'erreur relative en 2019 et −100 % en 2010-2015 (taux presque nul arrondi à zéro). **Correction** : `rf_precise` = RF mensuel réparti uniformément sur les séances du mois. Il compose exactement vers le chiffre mensuel (écart < 1e-14).
- **Cohérence quotidien → mensuel** (rendement total du marché) : écart moyen de 0,03 point par mois, maximum 0,13 point. C'est l'effet des arrondis des valeurs quotidiennes, pas une incohérence.
- **Recoupement indépendant avec SPY** (Yahoo) sur 4 276 séances communes : corrélation **0,995**, écart moyen −0,29 % par an, tracking error 1,9 % par an. L'écart s'explique par les frais de l'ETF (≈ 0,09 %/an) et par la différence d'univers (S&P 500 contre toutes les actions américaines). Aucune séance des facteurs ne manque dans SPY.

## 6. Fondamentaux SEC XBRL (téléchargement du 2026-11-30)

604 CIK (membres résolus et prédécesseurs des successions), tous avec des données XBRL. 1 200 020 lignes après filtrage sur les rapports périodiques (10-K, 10-Q et amendements). Toutes les versions de chaque chiffre sont conservées.

**Date de disponibilité** = séance suivant le dépôt : 1 jour dans 75 % des cas, 3 jours pour un dépôt du vendredi, jusqu'à 5 jours autour des jours fériés.

**Couverture** : part des membres résolus en CIK ayant une valeur de moins de 18 mois, connue au dernier snapshot de l'année.

| Année | Capitaux propres | Actif | Nb d'actions | Chiffre d'affaires | Coût des ventes | SG&A | Intérêts | Résultat opérationnel | Bénéfice net | Flux opérationnel |
|---|---|---|---|---|---|---|---|---|---|---|
| 2009 | 79 % | 79 % | 81 % | 5 % | 4 % | 3 % | 3 % | 4 % | 8 % | 5 % |
| 2010 | 97 % | 98 % | 96 % | 72 % | 45 % | 42 % | 53 % | 53 % | 79 % | 80 % |
| 2011 | 100 % | 100 % | 94 % | 88 % | 56 % | 54 % | 78 % | 65 % | 97 % | 97 % |
| 2015 | 100 % | 100 % | 94 % | 92 % | 57 % | 56 % | 82 % | 74 % | 97 % | 99 % |
| 2020 | 100 % | 100 % | 94 % | 97 % | 63 % | 57 % | 79 % | 77 % | 98 % | 99 % |
| 2025 | 100 % | 100 % | 93 % | 97 % | 59 % | 55 % | 72 % | 77 % | 99 % | 99 % |

**Lecture.**
- **2009 est inutilisable pour les flux annuels.** Le XBRL est obligatoire pour les grandes entreprises depuis les périodes closes après le 15 juin 2009 : les premiers 10-K en XBRL datent de début 2010. Les bilans (10-Q fin 2009) sont déjà là. Conséquence : les features qui demandent un exercice complet (rentabilité, accruals, investissement) ne sont fiables qu'**à partir de 2011**. Il faudra soit démarrer l'étude en 2011, soit accepter ces features manquantes en 2010.
- **Coût des ventes et SG&A (≈ 55-60 %)** : structurel. Les banques, assurances, REIT et services publics n'ont pas ces postes. La rentabilité opérationnelle de Fama-French n'exige que le chiffre d'affaires et au moins un poste de coûts.
- **Chiffre d'affaires avant 2019** : 50 entreprises n'utilisaient que `SalesRevenueGoodsNet` avant la norme ASC 606 (2018). L'étiquette a été ajoutée en repli (couverture 2015 : 83 % → 92 %). Vérification : aucune ne déclarait la même année des ventes de services séparées, donc pas de total partiel.
- **Nombre d'actions (≈ 94 %)** : il manque surtout pour des sociétés à plusieurs classes d'actions (le nombre `dei` est alors ventilé par classe, une dimension que companyfacts ne fournit pas). À traiter au calcul de la taille.

**Retraitements** : parmi les périodes déclarées dans plusieurs dépôts, part dont la valeur a changé (même étiquette).

| Concept | Périodes | Valeur modifiée | Modifiée de > 1 % | Changement médian si modifiée |
|---|---|---|---|---|
| Capitaux propres | 60 508 | 5,3 % | 2,0 % | 0,4 % |
| Actif total | 37 929 | 5,7 % | 1,1 % | 0,2 % |
| Nombre d'actions | 56 403 | 1,5 % | 0,7 % | 0,3 % |
| Chiffre d'affaires | 84 757 | 10,3 % | 6,0 % | 2,0 % |
| Coût des ventes | 41 096 | 11,5 % | 5,9 % | 1,1 % |
| SG&A | 33 862 | 15,6 % | 9,5 % | 1,8 % |
| Charges d'intérêts | 49 138 | 6,5 % | 3,9 % | 1,9 % |
| Résultat opérationnel | 49 361 | 13,7 % | 9,0 % | 2,5 % |
| Bénéfice net | 98 145 | 6,9 % | 3,6 % | 1,1 % |
| Flux opérationnel | 45 891 | 10,3 % | 6,1 % | 1,8 % |

**Lecture.** Les postes du compte de résultat sont les plus révisés : 9 % des résultats opérationnels changent de plus de 1 %. Il s'agit surtout de **reclassements** (activités abandonnées, changements de présentation) repris dans les comparatifs des années suivantes, plus rarement de corrections d'erreurs. Une base « dernière valeur » remplacerait silencieusement les chiffres d'époque par ces versions ultérieures : c'est la fuite que la construction point-in-time évite.

## 7. Panels (construction du 2026-11-30)

**Panel mensuel** : 77 175 lignes, 576 tickers, 192 dates de formation (2009-12-31 → 2025-11-28). **Panel quotidien** : 1 697 669 lignes (2009-2025).

**Couverture des features** (part des lignes renseignées) :

| Année | Lignes/mois | Taille | B/M | Rentabilité | Investissement | Accruals | Momentum | Volatilité | **Toutes** |
|---|---|---|---|---|---|---|---|---|---|
| 2009 (déc.) | 315 | 80 % | 78 % | 5 % | 5 % | 5 % | 100 % | 100 % | **5 %** |
| 2010 | 320 | 87 % | 85 % | 51 % | 67 % | 66 % | 100 % | 100 % | **50 %** |
| 2011 | 326 | 96 % | 94 % | 74 % | 95 % | 94 % | 100 % | 100 % | **70 %** |
| 2015 | 366 | 97 % | 94 % | 81 % | 100 % | 97 % | 100 % | 100 % | **75 %** |
| 2020 | 438 | 97 % | 92 % | 81 % | 100 % | 98 % | 100 % | 100 % | **75 %** |
| 2025 | 484 | 97 % | 90 % | 80 % | 100 % | 100 % | 100 % | 100 % | **77 %** |

- **2010 est à moitié vide** côté comptable (XBRL obligatoire seulement depuis mi-2009). Recommandation : garder 2010 dans le panel (le momentum et la volatilité y sont complets), mais commencer l'**évaluation** des modèles qui utilisent des features comptables en **2011**.
- **Rentabilité ≈ 80 %** : il faut le coût des ventes ou le résultat opérationnel. Les banques et assurances n'en ont pas.
- **Taille et B/M ≈ 90-97 %** : le nombre d'actions manque surtout pour les sociétés à plusieurs classes d'actions, car companyfacts exclut les données par classe. Une capitalisation < 200 M$ est rejetée comme invraisemblable (cas Berkshire : actions A × cours B).

**La cible n'est jamais manquante (100 %), et c'est un symptôme du biais de survie.** Les sociétés radiées n'ont aucun prix sur Yahoo : elles ne sont jamais dans le panel, donc on n'observe jamais une radiation en cours de mois. Dans une base complète (CRSP), une partie des titres a un **rendement de radiation**, souvent très négatif pour une faillite et positif pour un rachat. Nos portefeuilles ne le subissent jamais. L'effet a été comparé en phase 2A aux portefeuilles académiques construits sur l'univers complet (§10).

**Test de non-fuite par troncature** : voir §8.

**Nettoyages appliqués dans les features comptables** (mesurés sur les données) :
- nombre d'actions : rejet des valeurs < 100 000 (filiales à 100 ou 1 000 actions, zéros) et des valeurs à plus d'un facteur 10 de la médiane des 4 dernières déclarations, valeur testée comprise (erreurs d'unité ×1 000 ou ×1 000 000, 165 cas). La référence inclut les valeurs rejetées : sinon, une entreprise dont la *première* déclaration est fausse (Sempra, 2,46×10¹⁴ actions en 2009) resterait bloquée sur l'erreur. Ce défaut a été découvert par le recoupement avec le marché (§8) ;
- capitalisation plausible imposée : entre 200 M$ et 5 000 Md$ ;
- successions : les dépôts d'un prédécesseur postérieurs à la date de succession sont exclus (il dépose alors comme filiale : Medtronic Inc à 100 actions en 2015) ;
- rentabilité : le coût des ventes est exigé, sinon on prend le résultat opérationnel (Exxon : CA − SG&A − intérêts ≈ CA donnait 2,19).

## 8. Contrôles de cohérence des panels (étape 9, 2026-11-30)

Script : `python -m qcs.data.check_panels` → `data/processed/panel_checks.json`. Tests : `pytest -m data`. Les contrôles portent sur la période d'évaluation (depuis 2011-01-01).

| Contrôle | Résultat |
|---|---|
| **Troncature** : features recalculées après suppression des données postérieures à t, sur 24 dates tirées au hasard (graine 42) | **0 différence** sur 10 444 lignes |
| **Disponibilité comptable** : date de disponibilité la plus tardive des chiffres comptables ≤ date de formation | **0 violation** sur 77 175 lignes |
| **Quotidien vs mensuel** : rendement du mois = produit des rendements quotidiens du panel | 76 936 lignes, écart max 2×10⁻¹⁶ |
| **Recoupement avec le marché** : rendement pondéré par la capitalisation de nos actions vs marché French (CRSP) | Corrélation **0,991**, écart +0,63 %/an, tracking error 2,0 %/an (179 mois) |
| Idem, en pondération égale | Corrélation 0,960, écart −0,83 %/an, tracking error 4,4 %/an |
| **Couverture minimale** (≥ 300 lignes/mois ; taille ≥ 85 % ; momentum et volatilité ≥ 95 % ; lignes complètes ≥ 60 %) | Respectée chaque mois ; minimum : 322 lignes, taille 95,7 %, lignes complètes **60,2 %** (début 2011, de justesse) |
| **Sauts de prix > 40 %** | 29 sauts, **tous** accompagnés d'un volume anormal (≥ 1,25 × la normale) ; aucun aller-retour, aucun split oublié |

**Lecture.**
- Le recoupement avec le marché est le contrôle le plus global : il teste ensemble l'univers, les prix et la taille. C'est lui qui a révélé l'erreur Sempra (corrélation 0,945 avant correction, 0,991 après).
- L'écart de +0,63 %/an en faveur de nos actions est cohérent avec le biais de survie (§1, §3) et avec la différence d'univers (S&P 500 contre toutes les actions américaines). On ne peut pas séparer ces deux effets avec ce seul chiffre.
- Le seuil de 60 % de lignes complètes a été fixé **avant** la mesure et passe de justesse. Il sert de garde-fou contre une régression (une étiquette XBRL perdue, par exemple) et n'a pas été ajusté après coup.
- Le seuil de volume (1,25 × la normale) est une heuristique. Les 29 sauts ont des volumes entre 1,3 et 60 fois la normale.

## 9. Texte des 10-K (phase 5, téléchargement du 2026-12-02)

| Mesure | Valeur |
|---|---|
| 10-K utiles téléchargés | 7 231 (584 entités), 0 échec |
| Documents illisibles (< 5 000 mots) | 1 |
| Item 1A trouvé | 92 % des rapports |
| Item 7 trouvé | 77 % (65 à 75 % avant 2020, 82 à 85 % après) |
| Paires de rapports successifs | T1 : 6 667 ; T2 : 6 435 |
| Couverture du panel 2013-2025 | T1 : 99 % ; T2 : 95 % |

**Biais et limites.**
- **Survie** : seules les entreprises présentes dans le panel ont des rapports ; une entreprise qui disparaît avant son rapport suivant n'a pas de signal sur ses derniers mois.
- **Extraction des sections** : l'Item 7 fait 1 543 mots au médian. Un renvoi interne (« voir Item 8 ») coupe souvent la section trop tôt. La règle pré-inscrite n'a pas été modifiée après coup ; la meilleure détection de l'Item 7 depuis 2020 rend T2 un peu moins comparable dans le temps.
- **Documents incorporés par renvoi** : certaines entreprises placent leur MD&A dans une annexe (exhibit 13) ; seul le document principal est analysé.
- **Connaissance du futur par le modèle** (`all-MiniLM-L6-v2`, publié le 2021-08-30) : les mois antérieurs à 2021-09 sont étiquetés « contaminés ». T2 n'y fait pas mieux que sur la période propre (IC −0,007 contre 0,008), ce qui n'indique pas de fuite.

## 10. Biais de survie face aux facteurs French (phase 2A, bilan de la phase 6)

Comparaison de nos long-short 30/30 pondérés par la capitalisation avec les jambes « Big » des facteurs French correspondants (univers CRSP complet, rendements de radiation compris), 179 mois (`results/phase2a/french_comparison.csv`).

| Facteur | Nous (/an) | French Big (/an) | Écart (t) | Corrélation |
|---|---|---|---|---|
| Value (B/M) | −4,9 % | −1,6 % | −3,3 % (−2,2) | 0,93 |
| Rentabilité | +6,2 % | +4,0 % | +2,2 % (+0,9) | 0,37 |
| Investissement | −0,7 % | −1,5 % | +0,8 % (+0,4) | 0,71 |
| Momentum | +0,3 % | −0,4 % | +0,7 % (+0,4) | 0,92 |

**Lecture.**
- Le biais de survie devrait rendre nos facteurs **meilleurs** que ceux de French. Ce n'est pas détectable : les écarts sont petits et non significatifs, sauf pour la value, où nous faisons *moins bien*.
- Les différences de construction (rééquilibrage mensuel contre annuel, dernière information comptable contre comptes de l'année précédente, univers S&P 500 contre toutes les grandes capitalisations) sont plus grandes que l'effet cherché : cette comparaison ne peut pas l'isoler.
- La faible corrélation de la rentabilité (0,37) signale une **différence de définition** avec French, non résolue. C'est une limite écrite dans le rapport (§7) : le seul signal qui survit aux coûts est aussi celui dont la construction diffère le plus de la référence académique.
- Conclusion : le biais de survie est **mesuré** (couverture par année, §3-4) mais son effet sur les rendements des stratégies n'est **pas quantifiable** avec les seules sources gratuites. Il faudrait CRSP (payant) pour le mesurer directement.
