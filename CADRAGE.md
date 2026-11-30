# Cadrage — Prédiction cross-sectionnelle de rendements, volatilité et construction de portefeuille avec données gratuites

## 1. Questions de recherche
**Question principale.** Avec uniquement des données gratuites et une construction point-in-time rigoureuse, quelle part de la performance des modèles de machine learning (linéaires, arbres, réseaux) pour prédire les rendements mensuels relatifs des actions US survit :
1. aux coûts de transaction ;
2. à la correction du multiple testing ;
3. au biais de survie résiduel des sources gratuites ?

**Questions secondaires.**
- **Volatilité (séries temporelles).** Les modèles de ML et de deep learning améliorent-ils la prévision de la volatilité réalisée par rapport aux benchmarks économétriques (HAR, GARCH) ? Pour quels horizons et quels types de titres ?
- **Portefeuille.** Combien de performance gagne-t-on, ou perd-on, en passant de portefeuilles par déciles à une construction optimisée : covariance avec shrinkage, contraintes, pénalité de turnover, dimensionnement par la volatilité prévue ?
- **Extension LLM.** Un signal extrait par LLM des dépôts SEC apporte-t-il de l'information **au-delà** des facteurs classiques ?

## 2. Livrables
- Un dépôt GitHub propre : pipeline de bout en bout reproductible avec une commande.
- `docs/biais.md` : inventaire et mesure des biais des données gratuites.
- Un rapport de 8 à 12 pages au format papier (questions, données, méthode, résultats, limites).
- Un README avec les graphiques clés et les résultats principaux.

## 3. Données
| Besoin | Source | Remarque |
|---|---|---|
| Univers | Composition historique du S&P 500 (liste open source sur GitHub, à vérifier) | Univers à date, pas l'univers actuel |
| Identifiants | SEC `company_tickers.json` + API submissions | Correspondance ticker ↔ CIK, changements de ticker |
| Fondamentaux | SEC XBRL `companyfacts` | Utiliser la date de dépôt (`filed`), couverture ≈ 2009 → aujourd'hui |
| Prix **quotidiens** (OHLC, volume) et dividendes | Yahoo Finance / Stooq | Base commune de tout le projet : rendements mensuels, volatilité réalisée, covariances. Trous sur les titres sortis de la cote → à mesurer |
| Facteurs de référence | Kenneth French Data Library (quotidiens et mensuels) | Alpha vs Fama-French, modèle de risque factoriel |
| Benchmarks d'anomalies | Open Source Asset Pricing (portefeuilles) | Pour comparer ses signaux aux versions académiques |
| Dépôts textuels (phase 5) | SEC EDGAR (10-K, 10-Q, 8-K) | Datés par leur date de dépôt |

Période cible : 2010 → dernière année complète.

## 4. Méthodologie

### 4.1 Rendements (panel mensuel)
- **Cible** : rendement du mois t+1, en excès du marché ou en rang cross-sectionnel.
- **Features** (première version) : momentum 12-1, reversal 1 mois, volatilité, taille, book-to-market, profitabilité, investissement, accruals.
  Tous les fondamentaux sont décalés selon leur date de dépôt.
- **Validation** : walk-forward à fenêtre croissante, avec un embargo d'un mois entre l'entraînement et le test.
- **Modèles** : ridge → LightGBM → MLP (PyTorch) → modèle plus ambitieux (séquentiel sur l'historique de chaque titre, ou attention cross-sectionnelle).

### 4.2 Volatilité (séries temporelles quotidiennes)
- **Cible** : volatilité réalisée future à 1 jour, 5 jours et 22 jours, par titre. Estimateurs : écart-type des rendements quotidiens, puis estimateurs range-based (Parkinson, Garman-Klass) à partir de l'OHLC.
- **Analyse préalable** : stationnarité, autocorrélation, persistance (mémoire longue) de la volatilité, effet de levier.
- **Modèles** :
  - **Benchmarks économétriques** : HAR-RV (le standard) et GARCH(1,1) / GJR-GARCH (package `arch`).
  - **ML** : LightGBM sur les features HAR, enrichies (volume, rendements passés, volatilité du marché, VIX si disponible gratuitement).
  - **Deep learning** : LSTM, puis un transformer temporel, sur les séquences de rendements et volatilités. Deux variantes : un modèle par titre, ou un modèle global partagé entre titres.
- **Évaluation** : QLIKE et MSE (QLIKE est robuste au bruit de la proxy), test de Diebold-Mariano, résultats par horizon, par taille de capitalisation et par régime (calme ou stress, par exemple 2020).

### 4.3 Construction de portefeuille et risque
- **Version naïve** : long-short par déciles, en pondération égale et pondérée par la capitalisation.
- **Version optimisée** :
  - covariance avec shrinkage Ledoit-Wolf, puis un modèle factoriel (Fama-French + résidus) ;
  - optimisation moyenne-variance sous contraintes : neutralité au marché (bêta ≈ 0), limites de poids par titre, pénalité de turnover dans la fonction objectif ;
  - dimensionnement des positions par la volatilité prévue du module 4.2 (lien direct entre les deux modules).
- **Évaluation commune** :
  - IC de rang mensuel ;
  - turnover et coûts (10 à 30 pb) ;
  - Sharpe, alpha Fama-French, deflated Sharpe ratio, drawdown maximal ;
  - volatilité ex-ante vs ex-post, pour vérifier que le modèle de risque est calibré.

## 5. Phases
| Phase | Contenu | Critère de fin |
|---|---|---|
| 1. Données | Pipeline EDGAR, prix quotidiens et univers, en point-in-time, avec tests | Panel quotidien et panel mensuel validés par des tests de non-fuite |
| 2. Baselines rendements + backtest | Features, ridge, LightGBM, moteur de backtest avec coûts, construction de portefeuille (déciles puis optimisée) | Résultats reproductibles, comparaison naïf vs optimisé |
| 3. Volatilité | Analyse temporelle, HAR / GARCH, LightGBM, LSTM / transformer ; branchement dans le dimensionnement des positions | Tableau QLIKE avec tests de Diebold-Mariano + gain mesuré sur le portefeuille |
| 4. Deep learning rendements | MLP puis modèle avancé, comparaison honnête aux baselines | Tableau comparatif avec intervalles de confiance |
| 5. Extension LLM | Signal tiré des 10-K / 8-K (petit LLM ou embeddings) | Gain marginal mesuré au-delà des facteurs |
| 6. Rédaction | Rapport, README, nettoyage | Rapport relu, dépôt public |

La phase 3 passe avant le deep learning sur les rendements : la volatilité est prévisible, donc on obtient de vrais résultats en deep learning plus vite. Elle sert aussi directement le portefeuille.

## 6. Phase 1 en détail
1. Structure du dépôt : `src/data`, `src/features`, `src/models`, `src/volatility`, `src/portfolio`, `src/backtest`, `configs/`, `tests/`, `data/{raw,interim,processed}` (ce dernier dans le `.gitignore`).
2. Client SEC : rate limit, cache disque, User-Agent lu depuis l'environnement.
3. Table d'identifiants : CIK ↔ tickers dans le temps.
4. Extraction des fondamentaux XBRL : tags us-gaap clés, gestion des amendements, date `filed`.
5. Univers historique du S&P 500 à chaque date.
6. Prix **quotidiens** ajustés (OHLC, volume) + dividendes, avec un rapport de couverture (titres manquants par mois).
7. Facteurs Fama-French quotidiens et mensuels.
8. Assemblage des panels :
   - un panel quotidien (rendements, volatilité réalisée) ;
   - un panel mensuel (rendements, features, fondamentaux décalés en point-in-time).
9. Tests :
   - aucune feature postérieure à sa date d'usage ;
   - cohérence des rendements quotidiens et mensuels ;
   - couverture minimale par période ;
   - pas de saut de prix aberrant non expliqué (splits).
10. `docs/biais.md` v1 : part de l'univers sans prix, par année.

## 7. Risques identifiés
- Biais de survie : prix manquants pour les titres retirés de la cote. Il faut le mesurer, et tester la sensibilité des résultats.
- Qualité XBRL hétérogène avant 2011, et tags différents selon les entreprises.
- Qualité des prix gratuits : splits mal ajustés, jours manquants. Ils pèsent surtout sur la volatilité, donc il faut des contrôles automatiques.
- Univers restreint (S&P 500) : les anomalies y sont plus faibles que sur l'ensemble du marché. C'est un résultat à discuter, pas un échec.
- Optimisation de portefeuille instable si la covariance est mal estimée : toujours comparer à la version naïve.
- Surapprentissage par itérations successives : tenir un registre des essais dans `docs/journal.md`.
