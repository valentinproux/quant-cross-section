# Guide du projet — tout comprendre de A à Z

Ce document explique **simplement** le sujet, la démarche et chaque morceau de code.
Il grandit à chaque étape. Les mots en **gras** sont définis dans le [glossaire](#glossaire) à la fin.

Sommaire
1. [Le sujet en une page](#1-le-sujet-en-une-page)
2. [Les pièges qui rendent la plupart des backtests faux](#2-les-pièges-qui-rendent-la-plupart-des-backtests-faux)
3. [Les données et d'où elles viennent](#3-les-données-et-doù-elles-viennent)
4. [Le plan du projet (les 6 phases)](#4-le-plan-du-projet-les-6-phases)
5. [Étape 1 — la structure du dépôt, expliquée](#5-étape-1--la-structure-du-dépôt-expliquée)
6. [Étape 2 — le client SEC, expliqué](#6-étape-2--le-client-sec-expliqué)
7. [Étapes 3 et 5 — l'univers et les identifiants, expliqués](#7-étapes-3-et-5--lunivers-et-les-identifiants-expliqués)
8. [Étape 6 — les prix quotidiens, expliqués](#8-étape-6--les-prix-quotidiens-expliqués)
9. [Étape 7 — les facteurs Fama-French, expliqués](#9-étape-7--les-facteurs-fama-french-expliqués)
10. [Étape 4 — les fondamentaux comptables, expliqués](#10-étape-4--les-fondamentaux-comptables-expliqués)
11. [Étape 8 — les panels et les features, expliqués](#11-étape-8--les-panels-et-les-features-expliqués)
12. [Étapes 9 et 10 — valider les panels et clore la phase 1](#12-étapes-9-et-10--valider-les-panels-et-clore-la-phase-1)
13. [Phase 2A — mesurer une stratégie, expliqué](#13-phase-2a--mesurer-une-stratégie-expliqué)
14. [Phase 2B — les modèles en walk-forward, expliqué](#14-phase-2b--les-modèles-en-walk-forward-expliqué)
15. [Phase 2C — le portefeuille optimisé, expliqué](#15-phase-2c--le-portefeuille-optimisé-expliqué)
16. [Phase 3A — prévoir la volatilité : mesures et modèles de référence](#16-phase-3a--prévoir-la-volatilité--mesures-et-modèles-de-référence)
17. [Phase 3B — le machine learning et le deep learning sur la volatilité](#17-phase-3b--le-machine-learning-et-le-deep-learning-sur-la-volatilité)
18. [Phase 3C — la prévision de volatilité dans le portefeuille](#18-phase-3c--la-prévision-de-volatilité-dans-le-portefeuille)
19. [Phase 4 — le deep learning sur les rendements](#19-phase-4--le-deep-learning-sur-les-rendements)
20. [Phase 5 — le texte des rapports annuels (« Lazy Prices »)](#20-phase-5--le-texte-des-rapports-annuels--lazy-prices-)
21. [Phase 6 — la rédaction : rapport, reproductibilité, dépôt public](#21-phase-6--la-rédaction--rapport-reproductibilité-dépôt-public)
22. [Les commandes à connaître](#22-les-commandes-à-connaître)
23. [Questions d'entretien que tu dois savoir traiter](#23-questions-dentretien-que-tu-dois-savoir-traiter)
9. [Glossaire](#glossaire)

---

## 1. Le sujet en une page

### La question
Peut-on prédire **quelles actions** vont faire mieux que les autres le mois prochain, et gagner de l'argent avec, **une fois tous les coûts et tous les biais pris en compte** ?

### « Cross-sectionnel », c'est quoi ?
Il y a deux façons de regarder des rendements :
- **Série temporelle** (*time series*) : une seule action au fil du temps. « Apple va-t-elle monter le mois prochain ? »
- **Coupe transversale** (*cross-section*) : toutes les actions **à une même date**. « Ce mois-ci, parmi les 500 actions, lesquelles feront mieux que la moyenne ? »

On travaille surtout en cross-section. On ne cherche pas à prédire si le marché monte (très difficile). On cherche à **classer** les actions entre elles. Ensuite, on achète les meilleures et on vend à découvert les pires : c'est un portefeuille **long-short**. Si le marché entier baisse de 10 %, les deux jambes baissent ensemble et ce qui reste, c'est l'écart entre les deux. C'est ce qu'on appelle être **neutre au marché**.

### Avec quoi prédit-on ?
Avec des **features** (variables explicatives) connues de la recherche académique sous le nom de **facteurs** ou **anomalies** :

| Feature | Idée en une phrase |
|---|---|
| **Momentum 12-1** | Les actions qui ont monté sur les 12 derniers mois (en sautant le dernier) continuent souvent de monter. |
| **Reversal 1 mois** | À très court terme, c'est l'inverse : la gagnante du mois dernier a tendance à rechuter un peu. |
| **Taille** | Capitalisation boursière (prix × nombre d'actions). Les petites ont historiquement rapporté un peu plus. |
| **Book-to-market** | Valeur comptable / valeur de marché. Élevé = action « bon marché » (*value*). |
| **Profitabilité** | Les entreprises rentables rapportent plus que ce que leur prix laisse penser. |
| **Investissement** | Les entreprises qui grossissent vite leurs actifs rapportent ensuite moins. |
| **Accruals** | Bénéfices « comptables » non encore encaissés. Beaucoup d'accruals = bénéfices de moindre qualité. |
| **Volatilité** | Les actions très volatiles rapportent, paradoxalement, plutôt moins (*low-vol anomaly*). |

Les modèles (ridge, LightGBM, réseaux de neurones) combinent ces features pour produire un score par action et par mois.

### Les trois volets du projet
1. **Rendements** : prédire le classement des actions le mois suivant.
2. **Volatilité** : prédire l'ampleur des mouvements futurs (et non leur sens). C'est **beaucoup plus prévisible** que les rendements, car la volatilité est **persistante** : une période agitée est souvent suivie d'une période agitée.
3. **Portefeuille** : transformer les prédictions en positions, en contrôlant le risque et les coûts. La volatilité prévue sert à dimensionner les positions.

### Pourquoi c'est un bon projet de CV
L'intérêt n'est pas de « trouver un alpha » : avec des données gratuites sur le S&P 500, il sera faible. L'intérêt est de **montrer de la rigueur**. Les recruteurs quant voient passer des centaines de backtests à Sharpe 3 qui sont faux. Un projet qui mesure honnêtement ce qui survit aux coûts, au **multiple testing** et aux biais de données se démarque.

---

## 2. Les pièges qui rendent la plupart des backtests faux

Un **backtest** est une simulation : « si j'avais appliqué ma stratégie dans le passé, combien aurais-je gagné ? ». Il est très facile de tricher sans le vouloir.

### 2.1 La fuite d'information future (*look-ahead bias*)
**Définition** : utiliser dans la simulation une information qu'on n'aurait pas eue à la date simulée.

**Exemple concret.** L'exercice comptable d'Apple se termine le 30 septembre 2023. Mais le rapport annuel (**10-K**) n'est déposé à la SEC que le **3 novembre 2023**. Si, pour décider fin octobre 2023, tu utilises le bénéfice de l'exercice clos le 30 septembre, tu triches : ce chiffre n'était pas public.

**La règle du projet** : chaque donnée est datée par sa **date de disponibilité** (la date de dépôt, champ `filed` chez la SEC), jamais par la date de fin de période. C'est ce qu'on appelle une construction **point-in-time** : on reconstitue ce qu'on savait à chaque date.

**Piège plus subtil, les révisions.** Une entreprise peut corriger ses comptes plus tard (dépôt **10-K/A**, ou retraitement dans le rapport de l'année suivante). Les bases « propres » montrent souvent le chiffre corrigé. Mais en 2015, tu ne connaissais que le chiffre d'origine. Utiliser le chiffre corrigé, c'est aussi une fuite. D'où l'avertissement du journal : ne pas utiliser l'API `frames` de la SEC, qui renvoie la dernière version.

### 2.2 Le biais de survie (*survivorship bias*)
**Définition** : n'étudier que les entreprises qui existent encore aujourd'hui.

**Exemple.** Si tu prends la liste actuelle du S&P 500 et que tu remontes en 2010, tu étudies uniquement des entreprises qui ont *réussi* (puisqu'elles sont encore dans l'indice). Les faillites (Lehman, Sears…) ont disparu. Tes résultats sont donc trop optimistes.

**Remède** : utiliser la **composition historique** de l'indice (qui était dedans à chaque date). Problème : les sources gratuites (Yahoo) n'ont souvent plus les prix des sociétés retirées de la cote. On ne peut pas l'éliminer complètement, donc on le **mesure** (part de l'univers sans prix, par année) et on l'écrit dans `docs/biais.md`.

### 2.3 Le surapprentissage et le multiple testing
**Surapprentissage** (*overfitting*) : le modèle apprend le bruit du passé, pas une vraie régularité.

**Multiple testing** : si tu testes 100 stratégies au hasard, environ 5 auront l'air « significatives » à 5 % par pur hasard. Plus tu essaies de variantes, plus le meilleur résultat est gonflé.

Remèdes dans le projet :
- **Walk-forward** : on entraîne sur le passé, on teste sur la période suivante, on avance, on recommence. On ne regarde jamais le futur pendant l'entraînement.
- **Embargo** d'un mois entre entraînement et test, pour éviter que des données qui se chevauchent fassent fuir de l'information.
- **Deflated Sharpe ratio** : un Sharpe corrigé du nombre d'essais effectués.
- Le **journal** (`docs/journal.md`) sert de registre des essais : on note tout, y compris ce qui n'a pas marché.

### 2.4 Les coûts de transaction
Chaque achat ou vente coûte (écart achat-vente, commissions, impact sur le prix). Une stratégie qui change tout son portefeuille chaque mois (**turnover** élevé) peut perdre tout son gain en coûts. On testera 10 à 30 **points de base** (0,10 % à 0,30 %) par transaction.

---

## 3. Les données et d'où elles viennent

Contrainte du projet : **zéro donnée payante**. Les pros utilisent CRSP et Compustat (payants, propres, sans biais de survie). Nous, on reconstruit l'équivalent avec des sources gratuites, et on documente ce qu'on perd.

| Donnée | Source | Ce que c'est |
|---|---|---|
| Fondamentaux (chiffre d'affaires, bénéfice, actifs…) | **SEC EDGAR**, API **XBRL** | Les chiffres des rapports officiels, en format machine |
| Identifiants | SEC `company_tickers.json` + API submissions | Lien entre le **ticker** (AAPL) et le **CIK** (0000320193) |
| Prix quotidiens, dividendes | Yahoo Finance / Stooq | OHLC + volume |
| Composition du S&P 500 | Listes open source sur GitHub | Qui était dans l'indice à chaque date |
| Facteurs de référence | Kenneth French Data Library | Rendements des facteurs Fama-French |
| Anomalies académiques | Open Source Asset Pricing (Chen-Zimmermann) | Pour comparer nos signaux aux versions publiées |

### La SEC et EDGAR en bref
- La **SEC** (*Securities and Exchange Commission*) est le régulateur boursier américain. Toute société cotée lui dépose ses rapports.
- **EDGAR** est sa base publique de dépôts.
- Les rapports principaux : **10-K** (annuel, audité), **10-Q** (trimestriel), **8-K** (événement important : rachat, départ du PDG…).
- Depuis 2009-2011, les chiffres sont aussi déposés en **XBRL** : un format où chaque nombre est étiqueté (`us-gaap:Revenues`, `us-gaap:NetIncomeLoss`…). L'API `companyfacts` renvoie, pour une entreprise, tous ses chiffres XBRL. Chaque valeur porte sa date de fin de période (`end`), sa date de dépôt (`filed`) et le numéro du dépôt (`accn`).
- Chaque entreprise a un **CIK** (*Central Index Key*), un identifiant fixe. Le ticker, lui, peut changer (Facebook : FB → META) ou être réutilisé par une autre société. C'est pour ça qu'on raisonne en CIK.

### Est-ce légal d'utiliser ces données ?
*(Résumé pratique, pas un avis juridique.)*

| Source | Statut | Ce qu'on a le droit de faire |
|---|---|---|
| **SEC EDGAR** | Données publiques du gouvernement américain. Les œuvres du gouvernement fédéral ne sont pas protégées par le droit d'auteur aux États-Unis, et les dépôts sont des documents publics. | Télécharger, analyser, publier des résultats, y compris en usage commercial. **Condition** : respecter la *fair access policy* de la SEC (User-Agent déclaré, ≤ 10 requêtes/s). Le non-respect n'est pas illégal, mais il fait bloquer ton IP. |
| **Kenneth French Data Library** | Mise à disposition gratuite par un chercheur. | Usage libre en recherche ; citer la source. |
| **Open Source Asset Pricing** | Données et code open source. | Usage libre ; citer Chen & Zimmermann. |
| **Listes S&P 500 sur GitHub** | Dépend de la licence de chaque dépôt. | Vérifier la licence avant usage ; la marque « S&P 500 » appartient à S&P Dow Jones Indices, mais citer la composition de l'indice dans une étude ne pose pas de problème. |
| **Yahoo Finance** | **Zone grise.** Il n'y a pas d'API officielle, et les conditions d'utilisation interdisent la redistribution et l'usage commercial. `yfinance` est une bibliothèque non officielle. | Usage personnel de recherche toléré en pratique. **Ne jamais republier les prix** (c'est pour ça que `data/` est hors de git). On publie seulement des résultats agrégés (Sharpe, graphiques). |
| **Stooq** | Téléchargement gratuit, usage personnel. | Même prudence que Yahoo : pas de redistribution. |

En résumé : la SEC est la source la plus sûre juridiquement. Pour les prix, on garde les données pour soi et on ne publie que des résultats.

---

## 4. Le plan du projet (les 6 phases)

| Phase | Contenu | Pourquoi dans cet ordre |
|---|---|---|
| 1. Données | Télécharger et assembler tout en point-in-time, avec tests | Sans données propres, tout le reste est faux |
| 2. Baselines + backtest | Features, ridge, LightGBM, moteur de backtest, portefeuilles | Avoir une référence simple avant d'aller plus loin |
| 3. Volatilité | HAR, GARCH, LightGBM, LSTM, transformer | Prévisible, donc résultats DL rapides ; sert au portefeuille |
| 4. Deep learning rendements | MLP, puis modèle avancé | Comparé honnêtement aux baselines |
| 5. Extension LLM | Signal tiré des 10-K / 8-K | Mesurer le gain *au-delà* des facteurs connus |
| 6. Rédaction | Rapport, README | Le livrable final |

La **phase 1 est terminée** (les 10 étapes) (les étapes 3 et 5 ont été fusionnées).

---

## 5. Étape 1 — la structure du dépôt, expliquée

### 5.1 L'arborescence et pourquoi
```
configs/base.yaml      ← les réglages (période, seed, chemins, limites SEC)
src/qcs/               ← tout le code « officiel »
  config.py            ← lit le YAML
  io.py                ← écriture protégée des données brutes
  reproducibility.py   ← fixe le hasard
  data/ features/ models/ volatility/ portfolio/ backtest/
tests/                 ← les tests automatiques
data/raw/              ← données téléchargées, jamais modifiées
data/interim/          ← étapes intermédiaires de nettoyage
data/processed/        ← panels finaux prêts pour les modèles
docs/                  ← journal, biais, ce guide
notebooks/             ← exploration uniquement
```

**Pourquoi séparer raw / interim / processed ?** C'est comme en cuisine : les ingrédients achetés (raw), la préparation (interim), le plat (processed). Si le plat est raté, on refait à partir des ingrédients, qui n'ont pas été abîmés. Si on modifiait les données brutes, une erreur serait irréversible et le résultat impossible à reproduire.

**Pourquoi `src/qcs/` et pas `src/data/` directement ?** En Python, un dossier avec `__init__.py` est un **paquet** qu'on importe. Si le paquet s'appelait `data`, on écrirait `import data`, nom si courant qu'il entrerait en conflit avec d'autres bibliothèques. `qcs` (*quant cross-section*) est un nom unique : `from qcs.data import sec_client`.

**Pourquoi la logique dans `src/` et pas dans des notebooks ?** Un notebook s'exécute dans n'importe quel ordre, se teste mal et se versionne mal. Le code de `src/` est testé et réutilisable.

**Pourquoi `data/` est-il hors de git ?** Trop volumineux (plusieurs Go), et les conditions de Yahoo interdisent de redistribuer ses données. La reproductibilité vient du code : n'importe qui peut relancer le téléchargement.

### 5.2 `pyproject.toml` : la carte d'identité du projet
C'est le fichier standard qui dit à Python : le nom du paquet (`qcs`), la version de Python requise, les **dépendances** (bibliothèques nécessaires) et les réglages des outils (pytest, ruff).
- Dépendances de base : `pandas` (tableaux de données), `pyarrow` (format **Parquet**), `duckdb` (requêtes SQL sur fichiers), `requests` (HTTP), `pyyaml` (lire le YAML), `python-dotenv` (lire `.env`).
- Les **extras** `ml`, `econ`, `portfolio` (torch, lightgbm, arch, cvxpy…) ne sont installés qu'à la phase où on en a besoin.
- Dev : `pytest` (tests), `responses` (simuler des réponses HTTP), `ruff` (lint).

### 5.3 L'environnement virtuel (`.venv`)
Un **environnement virtuel** est une installation Python isolée, propre au projet. Les versions de bibliothèques du projet ne se mélangent pas avec celles des autres projets.

On utilise **Python 3.12** et non 3.15 (installé aussi sur ta machine), car les grosses bibliothèques (PyTorch, LightGBM, cvxpy) mettent des mois à supporter une nouvelle version de Python.

### 5.4 `config.py` : la configuration
Les réglages vivent dans `configs/base.yaml`. **YAML** est un format texte lisible (`seed: 42`). On ne met pas ces valeurs en dur dans le code, pour pouvoir lancer une autre expérience en changeant juste un fichier, et pour savoir exactement avec quels réglages un résultat a été obtenu.

`load_config()` lit le YAML et le range dans des **dataclasses** figées (`frozen=True`) :
- *dataclass* = une petite classe qui sert juste à ranger des champs nommés ;
- *figée* = impossible à modifier après création. Si un module modifiait la config en cours de route, deux parties du code verraient des réglages différents.

Elle **valide** aussi les valeurs : période inversée → erreur ; plus de 10 requêtes par seconde vers la SEC → erreur. Mieux vaut planter tout de suite qu'après 2 heures de calcul.

### 5.5 `io.py` : `write_once`, l'écriture protégée
La règle « on ne modifie jamais `data/raw` » est imposée par le code, pas seulement par la discipline. `write_once(path, data)` :
1. **refuse d'écraser** un fichier qui existe déjà (`FileExistsError`) ;
2. écrit de façon **atomique** : on écrit d'abord dans un fichier temporaire, puis on le « publie » d'un seul coup. Si le programme plante au milieu, on n'a jamais un fichier à moitié écrit qui ressemblerait à une donnée valide ;
3. met le fichier en **lecture seule** (`chmod 444`).

Détail technique : la publication utilise `os.link`, qui échoue si la destination existe. C'est ce qui garantit l'absence d'écrasement, même si deux programmes écrivent en même temps.

### 5.6 `reproducibility.py` : fixer le hasard
Beaucoup d'algorithmes utilisent de l'aléatoire (initialisation d'un réseau, sous-échantillonnage…). Une **seed** (graine) fixe le point de départ du générateur aléatoire : avec la même seed, on obtient exactement les mêmes « tirages », donc les mêmes résultats.

### 5.7 Les tests et le lint
- Un **test** est une petite fonction qui vérifie automatiquement qu'un morceau de code fait ce qu'on attend. `pytest` les trouve et les lance. Si tu modifies le code plus tard et casses quelque chose, un test le signale immédiatement.
- **ruff** est un **linter** : il relit le code et signale erreurs probables et problèmes de style. Il formate aussi le code de façon uniforme.

### 5.8 Git et GitHub
- **git** garde l'historique de toutes les versions du code. Un **commit** est une photo enregistrée du code, avec un message qui explique le changement.
- Une **branche** est une ligne de travail parallèle : on développe le client SEC sur `phase1/sec-client` sans toucher `main`, puis on l'intègre (**merge**).
- **GitHub** héberge le dépôt en ligne. **Pousser** (`git push`) = envoyer ses commits vers GitHub.
- `.gitignore` liste les fichiers que git doit ignorer (données, `.env`, caches).

---

## 6. Étape 2 — le client SEC, expliqué

Fichier : `src/qcs/data/sec_client.py`. Rôle : **télécharger** des fichiers JSON depuis la SEC, poliment et une seule fois. Il ne les interprète pas : il les range tels quels.

### 6.1 Quelques notions web
- **API** : une adresse web qui renvoie des données pour des programmes (et non une page pour des humains).
- **HTTP** : le protocole du web. On envoie une **requête** (`GET` une URL), on reçoit une **réponse** avec un **code de statut** :
  - `200` = OK ;
  - `404` = n'existe pas ;
  - `403` = refusé ;
  - `429` = trop de requêtes, ralentis ;
  - `5xx` = erreur côté serveur.
- **JSON** : format texte de données structurées (`{"cik": 320193, "name": "Apple"}`).
- **Header** : information jointe à la requête. Le header **Univers** — Ensemble des titres éligibles à une date donnée.
**User-Agent** dit qui fait la requête.

### 6.2 Les règles de la SEC et comment on les respecte
| Règle SEC | Ce que fait le client |
|---|---|
| User-Agent avec nom et email obligatoire | Lu dans la variable `SEC_USER_AGENT` (fichier `.env`, jamais commité). S'il manque ou n'a pas de `@`, erreur immédiate. |
| Max 10 requêtes par seconde | **Limiteur de débit** réglé à 8 par seconde (marge de sécurité). Au-delà, la SEC bloque ton IP environ 10 minutes. |

### 6.3 Le limiteur de débit (*rate limiter*), fenêtre glissante
Il retient l'heure des 8 dernières requêtes. Avant chaque nouvelle requête :
- si moins de 8 requêtes ont eu lieu dans la dernière seconde → on y va ;
- sinon → on attend que la plus ancienne sorte de la fenêtre d'une seconde.

**Pourquoi « glissante » ?** Une fenêtre fixe (de 0 à 1 s, de 1 à 2 s…) laisserait passer 8 requêtes à 0,99 s et 8 autres à 1,01 s, soit 16 en 20 millisecondes. La fenêtre glissante garantit ≤ 8 sur **n'importe quel** intervalle d'une seconde, ce qui correspond exactement à la règle SEC.

Il est **thread-safe** (protégé par un verrou) : si plus tard on télécharge en parallèle, la limite reste respectée globalement.

### 6.4 Les retries (nouvelles tentatives) avec backoff exponentiel
Le réseau n'est pas fiable. Si la SEC répond 429, 403, 5xx, ou si la connexion échoue, on **réessaie** jusqu'à 5 fois, en attendant de plus en plus : 1 s, 2 s, 4 s, 8 s… C'est le **backoff exponentiel** : on laisse au serveur le temps de récupérer au lieu de le harceler. Si la SEC envoie un header `Retry-After: 2` (« réessaie dans 2 s »), on le respecte.

**Pas de retry sur 404** : une entreprise sans données XBRL, ce n'est pas une panne, c'est une information. Réessayer ne changerait rien.

### 6.5 Le cache par snapshot
Chaque réponse est enregistrée sur disque :
```
data/raw/sec/2026-11-30/companyfacts/CIK0000320193.json.gz
data/raw/sec/2026-11-30/companyfacts/CIK0000320193.json.gz.meta.json
```
- **Cache** : copie locale. Au deuxième appel, on lit le disque au lieu de retélécharger. Plus rapide et plus poli envers la SEC.
- **`.gz`** : compressé avec gzip (les fichiers companyfacts font plusieurs Mo, compressés 5 à 10 fois).
- **`.meta.json`** : l'URL, la date et l'heure du téléchargement, la taille et le **hash sha256** du contenu. Le hash est une empreinte unique du fichier : s'il change d'un seul octet, l'empreinte change. On peut ainsi prouver qu'une donnée n'a pas été altérée.
- **Le dossier daté (`2026-11-30`) est un *snapshot*** (une photo). Les API SEC renvoient l'état *actuel* de leur base, qui évolue (nouveaux dépôts, corrections). En datant chaque photo :
  - par défaut, on lit le snapshot le plus récent qui contient la ressource ;
  - `refresh=True` crée une **nouvelle** photo datée d'aujourd'hui, sans effacer l'ancienne ;
  - `pinned_snapshot="2026-11-30"` force la lecture de cette photo précise, **sans aucun appel réseau** : on peut rejouer un ancien run à l'identique, même dans un an.

Deux protections supplémentaires :
- une réponse qui n'est pas du JSON valide (par exemple une page HTML « maintenance » renvoyée avec un statut 200) **n'entre pas** dans le cache ;
- la compression est faite avec `mtime=0` : le même contenu donne toujours exactement le même fichier, octet pour octet.

### 6.6 Les trois sources de données exposées
| Méthode | URL | Contenu |
|---|---|---|
| `company_tickers()` | `www.sec.gov/files/company_tickers.json` | Correspondance ticker ↔ CIK **aujourd'hui** (pas l'historique : ce sera l'étape 3) |
| `submissions(cik)` | `data.sec.gov/submissions/CIK##########.json` | Liste des dépôts de l'entreprise, avec leurs dates. Les plus anciens sont dans des pages en plus (`submissions_page`) |
| `companyfacts(cik)` | `data.sec.gov/api/xbrl/companyfacts/CIK##########.json` | Tous les chiffres XBRL, chacun avec `end`, `filed`, `accn`, `form` |

`normalize_cik` met le CIK au format exigé par les URL : 10 chiffres complétés par des zéros (`320193` → `0000320193`).

### 6.7 Comment on teste sans Internet
Les tests ne touchent jamais la vraie SEC : ce serait lent, fragile et impoli. La bibliothèque `responses` **simule** (*mock*) les réponses HTTP : « si on demande cette URL, réponds 429, puis 503, puis 200 ». On vérifie ainsi les cas difficiles à provoquer en vrai.

Pour le limiteur, on utilise une **horloge factice** : au lieu d'attendre vraiment, la fonction `sleep` avance une horloge fictive. Le test vérifie en quelques millisecondes qu'on ne dépasse jamais 8 requêtes par seconde sur 50 requêtes.

Ce qui est testé : format du CIK, User-Agent invalide refusé, header bien envoyé, cache utilisé au 2ᵉ appel, nouveau snapshot sans perte de l'ancien, snapshot figé, retry puis succès, abandon après 4 tentatives, 404 sans retry, réponse non-JSON rejetée.

Un test réel existe (`@pytest.mark.network`). Il est désactivé par défaut et se lance avec `pytest -m network`.

---

## 7. Étapes 3 et 5 — l'univers et les identifiants, expliqués

Fichiers : `src/qcs/data/universe.py`, `src/qcs/data/identifiers.py`, `src/qcs/data/build_identifiers.py`, `configs/ticker_overrides.csv`.

### 7.1 Pourquoi ces deux étapes ensemble
- L'**univers** = la liste des actions qu'on a le droit de traiter à chaque date. Ici : les membres du S&P 500 **à cette date-là**, pas ceux d'aujourd'hui (sinon, biais de survie).
- Les **identifiants** = la traduction ticker → CIK, nécessaire pour relier l'univers et les prix (indexés par ticker) aux fondamentaux SEC (indexés par CIK).

On ne peut pas savoir quels tickers traduire tant qu'on n'a pas la liste historique : d'où la fusion.

### 7.2 La source de l'univers
Dépôt GitHub `fja05680/sp500` (licence MIT). Le fichier contient une ligne par **date de changement** de composition, avec la liste des tickers en vigueur :
```
2010-01-04,"A,AA,AAPL,ABC,..."
```
**Figer le commit.** Un dépôt GitHub évolue : l'auteur corrige et ajoute des lignes. On télécharge le fichier à une version précise (le *commit* `a2430f2…`, identifiant unique d'une version). Résultat : dans un an, le pipeline produira exactement le même univers. Pour mettre à jour, on change volontairement le commit dans `configs/base.yaml`, et c'est tracé dans git.

### 7.3 Du format « large » au format « long », puis aux intervalles
- **Format large** : une ligne par date, tous les tickers dans une cellule. Pratique à stocker, pénible à analyser.
- **Format long** : une ligne par couple (date, ticker). C'est le format « tidy » : chaque ligne est une observation. Filtrer, compter et joindre devient simple.
- **Intervalles d'appartenance** : pour chaque ticker, « membre du … au … ». On les note **[start, end)**, un intervalle *semi-ouvert* : `start` inclus, `end` exclu. `end` est la première date où le ticker n'est plus dans la liste.

**Pourquoi semi-ouvert ?** Deux intervalles consécutifs `[a, b)` et `[b, c)` se touchent sans se chevaucher : le jour `b` appartient à un seul des deux. C'est la convention standard pour éviter les erreurs « off-by-one » (décalage d'un jour).

Un ticker peut avoir plusieurs intervalles s'il sort puis revient dans l'indice (AMD, par exemple).

### 7.4 `members_on(date)` : l'univers sans fuite
Elle renvoie la composition du **dernier snapshot daté au plus tard ce jour-là**. Elle ne regarde jamais un snapshot postérieur. Le test `test_members_on_uses_only_past_snapshots` le vérifie : la veille d'un changement, l'ancienne composition s'applique.

### 7.5 La traduction ticker → CIK, en trois niveaux
Pour chaque intervalle (ticker, start, end) :
1. **Correction manuelle** (`configs/ticker_overrides.csv`) si elle existe. Chaque ligne **doit citer sa source**, sinon le chargement échoue.
2. Sinon, **le CIK qui porte ce ticker aujourd'hui** (fichier SEC `company_tickers.json`)… **à condition** que cette entreprise ait déposé un 10-K ou un 10-Q pendant l'intervalle (à 120 jours près).
3. Sinon, statut **unresolved** : l'intervalle est gardé et compté, jamais supprimé.

**Pourquoi la condition du point 2 ? Les tickers réutilisés.** Quand une société disparaît, son ticker est libéré et peut être repris. Exemple réel trouvé par le pipeline : `S` était Sprint jusqu'en 2013 ; aujourd'hui `S` est SentinelOne. Sans contrôle, on aurait associé les comptes de SentinelOne à Sprint. Le contrôle est simple : SentinelOne n'a déposé aucun rapport avant 2021, donc il ne peut pas être le `S` de 2005-2013. Les 29 rejets du pipeline sont tous de ce type (Anadarko/ARKO, ancien et nouveau SanDisk, Dow Chemical/Dow Inc…).

**Pourquoi 120 jours de marge ?** Un 10-Q est déposé jusqu'à environ 45 jours après la fin du trimestre (90 jours pour un 10-K). Une société restée deux mois dans l'indice peut n'avoir rien déposé *pendant* ces deux mois.

**Pourquoi les pages supplémentaires de `submissions` ?** Le fichier principal ne contient que les ~1 000 dépôts les plus récents. Pour une grande société qui dépose beaucoup de formulaires 4 (transactions des dirigeants), cela ne couvre parfois que 2 ou 3 ans. Le reste est dans des pages annexes, qu'on ne télécharge que si elles couvrent notre fenêtre.

### 7.6 Le résultat : une mesure du biais de survie
Part des membres de l'indice dont on connaît le CIK : **64 % en 2009 → 98 % en 2025**. Plus on remonte, plus il manque de sociétés, parce que les manquantes sont celles qui ont disparu. C'est exactement le biais de survie, mesuré ici pour la première fois (détails dans `docs/biais.md`).

**Le piège à éviter** : utiliser la liste SEC actuelle pour *choisir* l'univers. On ne garderait alors que les survivants, en silence. Ici, elle sert seulement à *identifier* ; les non-résolus restent dans l'univers avec un CIK vide.

### 7.7 Un défaut de la source découvert en route
La liste contient `AABA` dès 2015, alors que Yahoo cotait encore sous `YHOO` (le ticker `AABA` date de 2017). Une partie des tickers a donc été renommée après coup. Les dates d'appartenance restent justes, mais il faudra en tenir compte pour aller chercher les prix. C'est noté dans `docs/biais.md` : on documente les défauts au lieu de les cacher.

### 7.8 Les tests ajoutés
Normalisation des tickers, format long, refus des dates en double, intervalles semi-ouverts avec sortie et retour, `members_on` sans fuite, rejet d'un ticker réutilisé, acceptation d'un ticker valide, conservation des non-résolus, priorité et source obligatoire des corrections manuelles, `ticker_to_cik` à deux époques pour un même ticker (`AAL`), refus des chevauchements, calcul de couverture.

### 7.9 Ce que les prix ont révélé (mise à jour)
En vérifiant quelles actions ont des prix sur Yahoo, on a appris trois choses.

1. **Yahoo efface les sociétés disparues.** Pour Yahoo, Twitter, Celgene ou Xilinx, il renvoie une erreur 404. Il manque donc les prix de 35 % de l'univers de 2009. C'est le biais de survie, en grand.
2. **Un bug dans notre contrôle d'identité.** La première version acceptait le CIK actuel dès qu'il y avait *un* dépôt dans la période. Pour `IR`, membre depuis 2010 et encore aujourd'hui, un dépôt de 2024 suffisait… alors que l'`IR` de 2010 (Ingersoll-Rand plc) n'est pas l'`IR` d'aujourd'hui (l'ex-Gardner Denver). Correction : l'entreprise doit avoir déposé des rapports **au début ET à la fin** de la période.
3. **Les réorganisations en holding.** Google est devenue Alphabet en 2015 : une nouvelle société juridique (nouveau CIK) a pris la tête de l'ancienne. L'action, elle, est continue. Pour les prix, rien ne change. Pour les fondamentaux, les comptes d'avant 2015 sont sous l'ancien CIK. Il faudra une table « prédécesseur → successeur ».

**La leçon méthodologique** : croiser deux sources indépendantes (SEC et Yahoo) fait apparaître des erreurs qu'aucune ne montre seule. C'est une habitude à garder pour tout le projet.

---

## 8. Étape 6 — les prix quotidiens, expliqués

Fichiers : `src/qcs/data/http.py`, `yahoo_client.py`, `prices.py`, `price_quality.py`, `build_prices.py`.

### 8.1 Factoriser avant de dupliquer
Le client Yahoo a besoin des mêmes briques que le client SEC : limiteur de débit, retries, cache par snapshot. Plutôt que de copier ce code, on l'a déplacé dans `qcs/data/http.py`, que les deux clients utilisent. C'est un **refactoring** : changer la structure du code sans changer son comportement. Les 11 tests existants du client SEC ont servi de filet de sécurité : ils passaient avant et après, donc le comportement n'a pas changé.

### 8.2 OHLC, volume, dividendes, splits : les définitions
- **OHLC** : cours d'ouverture (*Open*), plus haut (*High*), plus bas (*Low*) et clôture (*Close*) de la séance.
- **Volume** : nombre d'actions échangées dans la journée.
- **Dividende** : somme versée par action aux actionnaires. Le jour de **détachement** (*ex-date*), le cours baisse mécaniquement d'environ le montant du dividende : l'argent sort de l'entreprise pour aller dans ta poche.
- **Split** (division d'action) : une action devient plusieurs. Exemple : Apple, split 4:1 le 31/08/2020 : 1 action à 500 $ devient 4 actions à 125 $. Ta richesse ne change pas, seul le prix unitaire change.

### 8.3 Les pièges de l'ajustement
Yahoo **ajuste rétroactivement** ses prix. On l'a vérifié sur Apple : la veille du split, Yahoo affiche 124,81 $ alors que le vrai cours était 499,23 $. Il a divisé tout l'historique par 4. Les dividendes et les volumes sont ajustés de la même façon.

**Conséquence 1 : le rendement.** Le rendement total d'un jour, c'est ce que tu gagnes en tenant l'action : variation de cours + dividende reçu.
```
r_t = (close_t + dividende_t) / close_(t-1) − 1
```
Comme Yahoo ajuste close et dividendes de la même façon, un split n'apparaît pas comme une chute de −75 % : il est neutre. C'est la définition utilisée par CRSP, la base de référence des chercheurs.

**Conséquence 2 : le niveau de prix.** Pour calculer la **taille** d'une entreprise (cours × nombre d'actions), il faut le vrai cours de l'époque. Avec le cours ajusté, la capitalisation d'Apple en 2019 serait divisée par 4. Ce serait même une **fuite d'information** : l'ajustement utilise un split de 2020 qu'on ne pouvait pas connaître en 2019. On reconstruit donc `close_raw` en multipliant le cours ajusté par tous les splits *postérieurs* à la date.

**Pourquoi notre rendement diffère parfois de celui d'`adjclose` ?** Yahoo calcule `adjclose` avec un facteur multiplicatif (1 − dividende / cours de la veille). Notre formule ajoute le dividende. Les deux coïncident pour un petit dividende et divergent légèrement pour un gros (dividende exceptionnel, REIT). On a mesuré 225 écarts de plus de 0,1 point, tous des jours de gros dividende. C'est une différence de convention, pas une erreur.

### 8.4 Le contrôle d'identité, en deux étages
Télécharger « le ticker S » ne garantit pas d'avoir Sprint : Yahoo renvoie la société qui porte ce ticker *aujourd'hui*.

**Étage 1, les dates** (`price_validity`). On compare le début et la fin de la série avec l'intervalle d'appartenance :
- série qui commence après la fin de l'intervalle → `other_company` (cas S : SentinelOne depuis 2021) ;
- série qui commence pendant l'intervalle → `late_start` (cas FOX : la nouvelle Fox Corp de 2019) ;
- série de quelques jours seulement → `purged` (voir 8.5) ;
- pas de série → `no_data`.

**Étage 2, la liquidité** (`flag_illiquid`). Le **volume en dollars**, c'est cours × volume : combien d'argent s'échange chaque jour. Un membre du S&P 500 en échange des dizaines ou centaines de millions. On a trouvé des séries qui passaient l'étage 1 mais échangeaient quelques milliers de dollars par jour : `GENZ`, qui affiche 13 à 33 $ en 2009-2010 alors que Genzyme cotait 50 à 70 $, `CPWR`, `EP`… Ce sont des titres de **gré à gré** (OTC, hors des grandes bourses) qui ont repris le ticker libéré. Seuil retenu : 5 M$ par jour en médiane. C'est une **heuristique** : une règle pratique choisie en regardant la distribution des vrais membres, dont 99 % sont au-dessus. Elle est documentée comme telle.

**Pourquoi la médiane et pas la moyenne ?** La moyenne est tirée vers le haut par quelques journées exceptionnelles. La médiane (la valeur du milieu) représente une journée « normale ».

### 8.5 Le biais de survie en direct
Six sociétés rachetées ou radiées en 2026 (AvalonBay, Electronic Arts, Warner Bros. Discovery…) n'ont **déjà plus qu'une seule séance** sur Yahoo. Leur historique a été effacé dans les semaines qui ont suivi leur radiation. Si on avait téléchargé en 2025, on les aurait eues.

Deux leçons :
1. le biais de survie d'une source gratuite dépend du **jour où l'on télécharge** ;
2. garder les réponses brutes datées (nos snapshots) n'est pas un luxe : c'est la seule façon de ne pas perdre ce qu'on a eu.

### 8.6 Les contrôles de qualité
Pour chaque série (`price_quality.py`) :
- **jours manquants** par rapport au calendrier des séances, déduit de SPY (l'ETF qui réplique le S&P 500, coté tous les jours de bourse) ;
- **rendements extrêmes** (> 50 % en un jour) : vrais krachs ou erreurs de données ? On les signale à part s'ils tombent un jour de split ;
- **cours nuls ou négatifs**, **OHLC incohérents** (un plus bas au-dessus de la clôture…) ;
- **cours figés** : le même prix plusieurs jours d'affilée, signe d'une cotation arrêtée.

On signale, on ne corrige pas en silence. Résultat : sur les séries retenues, presque rien à signaler. Les rendements extrêmes qui restent sont réels (AIG en septembre 2008, les banques en 2009, le krach pétrolier de mars 2020).

### 8.7 Le résultat
Membres de l'indice avec un prix utilisable : **63 % en 2009 → 97 % en 2025**. Le tiers manquant en 2009, ce sont les sociétés disparues depuis. On ne peut pas le combler avec des sources gratuites automatiques. On le mesurera plus tard en comparant nos portefeuilles aux portefeuilles académiques complets.

---

## 9. Étape 7 — les facteurs Fama-French, expliqués

Fichiers : `src/qcs/data/french.py`, `src/qcs/data/build_factors.py`.

### 9.1 À quoi servent les facteurs
Un **facteur** est le rendement d'un portefeuille long-short qui capture un effet connu. Fama et French les publient gratuitement, calculés sur toutes les actions américaines (base CRSP) :

| Facteur | Nom | Portefeuille |
|---|---|---|
| `mkt_rf` | Marché | Toutes les actions (pondérées par la capitalisation) moins le taux sans risque |
| `smb` | *Small Minus Big* | Petites capitalisations − grandes |
| `hml` | *High Minus Low* | Book-to-market élevé (*value*) − faible (*growth*) |
| `rmw` | *Robust Minus Weak* | Entreprises très rentables − peu rentables |
| `cma` | *Conservative Minus Aggressive* | Entreprises qui investissent peu − beaucoup |
| `mom` | Momentum | Gagnantes des 12 derniers mois (hors dernier) − perdantes |
| `rf` | Taux sans risque | Rendement d'un bon du Trésor américain à 1 mois |

On s'en servira pour deux choses :
1. **L'alpha.** On régresse les rendements de notre stratégie sur ces facteurs :
   `r_strat − rf = α + β₁·mkt_rf + β₂·smb + … + bruit`.
   Les β disent à quels facteurs connus la stratégie est exposée ; α est ce qui reste : la vraie valeur ajoutée. Une stratégie qui « marche » mais dont l'α est nul ne fait que reproduire des facteurs connus, qu'on peut avoir pour presque rien.
2. **Le modèle de risque.** Pour l'optimisation de portefeuille (phase 2), la covariance entre 500 actions est trop bruitée pour être estimée directement. On l'explique par l'exposition de chaque action à quelques facteurs, plus un risque propre.

**Rendement en excès** = rendement − taux sans risque. C'est ce qu'un investissement rapporte *en plus* d'un placement sans risque : la vraie rémunération du risque pris.

### 9.2 Lire les fichiers sans se tromper
Les fichiers de French sont faits pour des humains : du texte libre en tête, des valeurs en pourcentage, et pour les fichiers mensuels une deuxième section de chiffres **annuels** à la suite. Le code :
- repère la ligne d'en-tête (celle qui commence par une virgule) ;
- lit les lignes de données jusqu'à la première ligne vide, ce qui ignore la section annuelle ;
- divise par 100 (−0,67 → −0,0067) ;
- remplace les codes « valeur manquante » (−99,99) par NaN ;
- date les mois à leur **dernier jour** (janvier 2010 → 31/01/2010).

Un test vérifie chacun de ces points sur un faux fichier au même format.

### 9.3 La version (« vintage ») des données
Chaque fichier indique « created using the 202609 CRSP database ». À chaque mise à jour, French **recalcule tout l'historique** : les valeurs de 2010 peuvent changer légèrement entre deux versions (corrections de CRSP, changements de méthode). Comme pour la SEC, on fige ce qu'on a téléchargé (snapshot daté) et on note la version. Un résultat publié doit pouvoir dire « avec les facteurs version 202609 ».

### 9.4 Le piège de l'arrondi du taux sans risque
Le taux sans risque quotidien de French est arrondi à 0,01 %. En 2009-2025, il ne prend que **trois valeurs** : 0,00 %, 0,01 % ou 0,02 % par jour. Or le vrai taux quotidien était par exemple de 0,0084 % en 2019. Composé sur un mois, l'erreur atteint 20 %. Et en 2010-2015, le taux (petit mais pas nul) est arrondi à zéro.

On a donc recalculé un taux quotidien précis, `rf_precise`, en répartissant le taux **mensuel** sur les séances du mois :
```
rf_jour = (1 + rf_mois)^(1 / nombre de séances du mois) − 1
```
**Est-ce une fuite ?** Non. Le rendement d'un bon du Trésor à 1 mois est fixé au moment de l'achat, en début de mois : on le connaît dès le premier jour.

**La leçon** : une donnée « officielle » peut avoir une précision insuffisante pour l'usage qu'on en fait. On ne le voit qu'en la confrontant à une autre (ici, le chiffre mensuel).

### 9.5 Les contrôles de cohérence
- **Quotidien → mensuel.** En composant les rendements quotidiens du marché sur un mois, on retrouve le chiffre mensuel publié à 0,03 point près. **Composer** : (1 + r₁) × (1 + r₂) × … − 1, et non la somme, car les gains se réinvestissent.
- **Recoupement avec SPY.** SPY est un **ETF** (fonds coté en bourse) qui réplique le S&P 500. Son rendement (téléchargé sur Yahoo à l'étape 6) a une **corrélation** de 0,995 avec le marché de French (calculé par CRSP). La corrélation mesure à quel point deux séries bougent ensemble : 1 = parfaitement, 0 = aucun lien. La **tracking error** (écart-type de la différence, annualisé) est de 1,9 % par an. L'écart moyen de −0,29 % par an s'explique : SPY prélève des frais (≈ 0,09 %), et le S&P 500 ne contient pas les petites capitalisations, qui font partie du marché de French.

Deux sources indépendantes qui racontent la même histoire : c'est la meilleure preuve que nos données de prix sont saines.

---

## 10. Étape 4 — les fondamentaux comptables, expliqués

Fichiers : `configs/cik_successions.csv`, `configs/price_overrides.csv`, `configs/xbrl_concepts.yaml`, `src/qcs/data/fundamentals.py`, `src/qcs/data/build_fundamentals.py`.

### 10.1 Stocks et flux
Les comptes d'une entreprise contiennent deux sortes de chiffres :
- **les stocks** (bilan) : une photo à une date. Capitaux propres, actif total, nombre d'actions… « Au 28/09/2019, Apple avait 90,5 Md$ de capitaux propres. »
- **les flux** (compte de résultat, flux de trésorerie) : un film sur une période. Chiffre d'affaires, bénéfice… « Du 30/09/2018 au 28/09/2019, Apple a gagné 55,3 Md$. »

Les **capitaux propres** (*book equity*), c'est ce qui appartient aux actionnaires une fois les dettes déduites : actif − passif. C'est le « book » de *book-to-market*.

### 10.2 D'abord, les successions de CIK
Google est devenue Alphabet en 2015 : nouvelle société mère, nouveau CIK, mais même action. Les comptes de 2014 sont sous le CIK de Google Inc, ceux de 2016 sous celui d'Alphabet. Sans traitement, on aurait perdu soit les uns, soit les autres.

`configs/cik_successions.csv` liste 19 cas, chacun **vérifié sur EDGAR**. Le CIK prédécesseur doit porter le bon nom et avoir déposé ses rapports jusqu'à la date de succession. Cette date est celle du formulaire **8-K12B**, que dépose une société « successeur » quand elle reprend l'enregistrement de la précédente. La table ticker → CIK découpe chaque intervalle à cette date. Pour une requête « que savait-on en novembre 2015 », on cherche dans **l'union** des dépôts de Google Inc et d'Alphabet : le 10-K 2014 de Google Inc était public, on a le droit de l'utiliser.

**Une vérification à la main a révélé une erreur invisible pour les contrôles automatiques.** Le `DD` de Yahoo avant 2017 affiche 57,22 $ au 30/12/2016. C'est le cours de **Dow Chemical** : DuPont cotait environ 73 $. Lors de la fusion DowDuPont, Yahoo a gardé l'historique de Dow sous le ticker de DuPont. Correction manuelle sourcée dans `configs/price_overrides.csv`.

### 10.3 Ce que contient un fichier XBRL `companyfacts`
Chaque chiffre est une ligne : `start`, `end` (la période), `val`, `form` (10-K, 10-Q, 10-K/A), `filed` (date de dépôt), `accn` (numéro du dépôt). Trois surprises :
1. **Le même chiffre apparaît dans plusieurs dépôts.** Chaque rapport reprend les chiffres des années précédentes pour comparaison (les **comparatifs**). Les capitaux propres d'Apple au 28/09/2019 figurent dans 10 dépôts, de 2019 à 2022.
2. **Les chiffres changent.** Une entreprise peut corriger ses comptes par un **amendement** (10-K/A) ou les **retraiter** dans les comparatifs suivants (correction d'erreur, changement de méthode, **reclassement** d'une activité abandonnée). Bénéfice 2008 d'Apple : 4,83 Md$ dans le 10-K d'octobre 2009, puis 6,12 Md$ dans le 10-K/A de janvier 2010.
3. **Le champ `fy` est trompeur.** Il donne l'exercice du *dépôt*, pas celui du *chiffre* : la même valeur 2019 apparaît avec fy = 2019, 2020 et 2021. On ne s'en sert jamais. Seuls `start` et `end` disent de quelle période on parle.

### 10.4 La construction point-in-time
**Règle 1 : tout garder.** Une ligne par (entreprise, concept, période, dépôt). On ne choisit jamais une version à l'avance.

**Règle 2 : la date de disponibilité.** Un chiffre est utilisable à la **séance de bourse suivant** son dépôt. Un dépôt du vendredi soir est donc utilisable le lundi. Pourquoi pas le jour même ? Beaucoup de rapports sont déposés après la clôture (17h30). Prendre toujours le lendemain est simple et **prudent** : on ne risque jamais d'utiliser un chiffre quelques heures trop tôt.

**Règle 3 : la question « que savait-on le jour t ? »** (`as_of`). Pour chaque entreprise et chaque concept :
- on ne garde que les versions disponibles au plus tard à t ;
- on prend la **période la plus récente** (dernier bilan ; dernier exercice complet pour les flux) ;
- dans cette période : l'étiquette la plus prioritaire, puis le **dépôt le plus récent**.

Avec Apple : le 15/11/2009, le bénéfice 2009 connu est de 5,70 Md$ ; le 15/02/2010, il est de 8,24 Md$ (10-K/A du 25/01/2010). **Les deux réponses sont justes à leur date.** Utiliser 8,24 Md$ en novembre 2009 serait une fuite.

**Pourquoi seulement les exercices complets pour les flux ?** Un 10-Q donne à la fois le trimestre et le cumul depuis le début de l'exercice, et le 4ᵉ trimestre n'est jamais publié seul. Mélanger ces durées est une source d'erreurs classique. On commence simple, comme Fama-French, avec l'exercice complet (350 à 380 jours, pour couvrir les exercices de 52 ou 53 semaines).

### 10.5 Les étiquettes de repli
Les entreprises n'utilisent pas toutes la même étiquette pour le même concept. Le chiffre d'affaires peut être `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax` (la norme **ASC 606**, en vigueur depuis 2018), `SalesRevenueNet`, `SalesRevenueGoodsNet`… `configs/xbrl_concepts.yaml` donne, pour chaque concept, une liste ordonnée : on prend la première disponible.

On a ajouté `SalesRevenueGoodsNet` **après mesure** : 50 entreprises n'utilisaient qu'elle avant 2018, et la couverture du chiffre d'affaires en 2015 est passée de 83 % à 92 %. Avant de l'ajouter, on a vérifié qu'aucune de ces entreprises ne déclarait *aussi* des ventes de services séparées la même année. Sinon, on aurait pris un total partiel.

### 10.6 Ce que montrent les mesures
- **2009 est vide pour les flux annuels** (5 % de couverture). Le XBRL n'est obligatoire pour les grandes entreprises que depuis mi-2009. Les features comptables ne seront donc fiables qu'à partir de 2011. Question ouverte : démarrer l'étude en 2011 ?
- **Coût des ventes, frais généraux (SG&A) : environ 55-60 %.** C'est structurel : une banque n'a pas de « coût des marchandises vendues ».
- **Retraitements** : 5 à 16 % des périodes ont plusieurs valeurs selon le concept, et 2 à 9 % changent de plus de 1 %. Le résultat opérationnel et les frais généraux sont les plus touchés (reclassements). C'est exactement ce que le point-in-time protège.

---

## 11. Étape 8 — les panels et les features, expliqués

Fichiers : `src/qcs/features/market.py`, `accounting.py`, `panel.py`, `src/qcs/data/build_panels.py`.

### 11.1 Qu'est-ce qu'un panel ?
Un **panel** est un tableau à deux dimensions : des dates × des actions. Chaque ligne = (date, action), avec ses colonnes (prix, features, cible). C'est le format d'entrée des modèles.
- **Panel quotidien** (1,7 M lignes) : une ligne par séance et par membre de l'indice. Rendements, OHLC, volume. Base de la phase 3 (volatilité).
- **Panel mensuel** (77 175 lignes) : une ligne par fin de mois et par membre. Les 8 features à la date t et les **cibles** du mois t+1. Base des phases 2 et 4 (rendements).

### 11.2 La date de formation
C'est le moment où l'on « décide » du portefeuille : la **dernière séance du mois t**. Toutes les features doivent être calculables avec ce qu'on savait à la clôture de ce jour-là. La **cible** est ce qu'on cherche à prédire : le rendement du mois t+1. Elle est rangée dans des colonnes `target_*`, pour qu'aucun modèle ne la prenne par erreur pour une feature.

Quatre versions de la cible :
- `target_ret` : rendement total du mois suivant ;
- `target_ret_excess` : moins le taux sans risque ;
- `target_ret_mkt` : moins le marché (ce qui reste après le mouvement général) ;
- `target_rank` : rang du rendement parmi toutes les actions du mois, entre 0 et 1. En cross-section, c'est souvent la meilleure cible, car on cherche à **classer**, pas à prédire le niveau du marché.

### 11.3 Les features, une par une
| Feature | Calcul | L'idée économique |
|---|---|---|
| `size` | log(cours réel × nombre d'actions) | Les petites capitalisations ont historiquement rapporté plus |
| `book_to_market` | capitaux propres / capitalisation | Les actions « bon marché » (value) ont historiquement rapporté plus |
| `op_profitability` | (CA − coût des ventes − SG&A − intérêts) / capitaux propres | Les entreprises rentables sont sous-évaluées |
| `asset_growth` | actif / actif de l'exercice précédent − 1 | Les entreprises qui grossissent vite déçoivent ensuite |
| `accruals` | (bénéfice − flux de trésorerie) / actif moyen | Un bénéfice non encaissé est de moindre qualité |
| `momentum_12_1` | rendement des mois t−11 à t−1 | Les gagnantes continuent de gagner |
| `reversal_1m` | rendement du mois t | À court terme, l'inverse : rechute |
| `volatility_3m` | écart-type des rendements quotidiens sur 63 séances | Les actions calmes rapportent étonnamment plus (*low-vol*) |

**Pourquoi le log de la taille ?** Les capitalisations vont de 1 à 3 000 Md$. Le logarithme ramène cette échelle énorme à quelque chose de régulier (22 à 27), plus facile à utiliser pour un modèle.

**Pourquoi un mois incomplet donne une valeur manquante ?** Si une action entre en bourse le 15 du mois, son « rendement du mois » ne couvrirait que 2 semaines. Le comparer aux autres serait trompeur. Mieux vaut une valeur manquante qu'un chiffre faux.

### 11.4 Les corrections trouvées en construisant
En calculant les features sur les vraies données, quatre problèmes sont apparus :
1. **Des nombres d'actions absurdes** (moyenne de 900 milliards). Ce sont des erreurs de saisie XBRL : 165 valeurs multipliées par 1 000 ou 1 000 000, puis corrigées au dépôt suivant, et des valeurs fictives (0, 100, 1 000). Correction : on rejette ce qui s'écarte d'un facteur 10 de la médiane des 4 valeurs **précédentes**. Seulement le passé, donc pas de fuite.
2. **Des dépôts de filiale.** Après une succession, l'ancienne société continue parfois de déposer comme filiale à 100 % (Medtronic Inc : 100 actions en 2015). On ne garde un prédécesseur que pour ses dépôts **antérieurs** à la succession.
3. **La rentabilité d'Exxon à 2,19.** Son vrai coût (les achats de pétrole) porte une étiquette sectorielle. Le calcul ne retirait que les frais généraux et les intérêts. On exige désormais le coût des ventes ; à défaut, on prend le résultat opérationnel.
4. **Berkshire Hathaway** : le nombre d'actions de classe A multiplié par le cours de l'action B donnait 122 M$ de capitalisation. Une capitalisation inférieure à 200 M$ est invraisemblable pour un membre du S&P 500 : elle est rejetée.

**La leçon** : regarder les distributions (minimum, médiane, maximum, percentiles) de chaque feature est le contrôle le plus rentable qui soit. Les erreurs sautent aux yeux.

### 11.5 Le test de troncature : la preuve qu'il n'y a pas de fuite
L'idée est simple et très puissante :
1. on calcule les features à la date t avec **toutes** les données ;
2. on supprime **tout ce qui est postérieur à t** (prix, dépôts, compositions de l'indice) et on recalcule ;
3. les deux résultats doivent être **strictement identiques**.

Si une feature regardait le futur, même d'un jour, elle changerait à l'étape 2. Résultat sur 8 dates tirées au hasard : **0 différence** sur 3 390 lignes × 11 valeurs. C'est la meilleure réponse à la question « comment savez-vous qu'il n'y a pas de fuite ? ».

**Ce que ce test ne couvre pas, et pourquoi c'est assumé.** La table ticker → CIK et le statut des séries de prix utilisent de l'information postérieure (la liste SEC actuelle, l'historique effacé par Yahoo). Ils servent à *identifier* les sociétés, pas à prédire. Ce n'est donc pas une fuite dans les features, mais une **sélection de l'échantillon** : le biais de survie.

### 11.6 Le biais de survie, vu depuis la cible
La cible est présente **dans 100 % des cas**. On pourrait s'en réjouir, à tort. Dans une base complète, certaines actions sont radiées en cours de mois (faillite, rachat), avec un **rendement de radiation** (souvent −30 % à −100 % pour une faillite). Chez nous, ces sociétés n'ont aucun prix sur Yahoo : elles ne sont jamais dans le panel. Nos portefeuilles n'encaissent donc jamais ces pertes. C'est le biais de survie, vu sous un autre angle.

### 11.7 Démarrer en 2010 ou en 2011 ?
En 2010, seule la moitié des lignes a toutes les features (les comptes annuels XBRL commencent à peine). À partir de 2011 : 70 à 76 %. Recommandation : garder 2010 dans le panel, puisque momentum et volatilité y sont complets, mais **évaluer** les modèles qui utilisent des features comptables à partir de 2011.

---

## 12. Étapes 9 et 10 — valider les panels et clore la phase 1

Fichiers : `src/qcs/data/check_panels.py`, `src/qcs/pipeline.py`, `tests/test_checks.py`, `tests/test_panel_data.py`, `docs/biais.md`.

### 12.1 Deux sortes de tests
- **Tests unitaires** (`pytest`) : sur de petites données construites à la main, où l'on connaît la bonne réponse. Ils vérifient que le **code** fait ce qu'on veut. Rapides, ils tournent à chaque modification.
- **Tests sur données** (`pytest -m data`) : sur les vrais panels. Ils vérifient que les **données** produites sont saines. Un code juste peut produire des données fausses si la source est fausse (Sempra, voir 12.3).

### 12.2 Les quatre familles de contrôles
1. **Pas de futur dans les features.** Le test de troncature, étendu à **24 dates** : 0 différence. Plus un contrôle sur **chaque ligne** du panel : la date de disponibilité du chiffre comptable le plus récent utilisé doit précéder la date de formation. C'est un **garde-fou** : il vérifie une propriété garantie par construction, et il cassera si quelqu'un modifie le code par erreur un jour.
2. **Cohérence des rendements.** Le rendement mensuel doit égaler le produit des rendements quotidiens (écart 2×10⁻¹⁶, la précision de la machine). Et, plus fort, la moyenne de nos actions pondérée par la capitalisation doit **suivre le marché** de French, calculé indépendamment par CRSP : corrélation 0,991.
3. **Couverture minimale.** Des seuils fixés **à l'avance** (au moins 300 lignes par mois, taille ≥ 85 %…). Si une modification future fait perdre une étiquette XBRL, le test échoue au lieu de laisser passer en silence un panel appauvri.
4. **Sauts de prix.** Un saut de plus de 40 % en un jour est soit un vrai événement, soit une erreur. Trois signatures d'erreur : un **aller-retour** (+100 % puis −50 % le lendemain), un **split oublié** (exactement −50 % ou −75 %), ou un saut **sans volume** (personne n'a échangé, donc le prix n'a probablement pas vraiment bougé). Les 29 sauts du panel ont tous un volume anormal (de 1,3 à 60 fois la normale) : ce sont de vrais événements (AIG en 2009, krach pétrolier de mars 2020…).

### 12.3 Le contrôle qui a trouvé une erreur
La première version du recoupement avec le marché donnait une corrélation de 0,945 seulement. En cherchant le mois le plus éloigné, on a trouvé **Sempra avec 246 000 milliards d'actions** : la première déclaration XBRL de l'entreprise était fausse d'un facteur un million. Notre nettoyage comparait chaque valeur aux valeurs *acceptées* précédentes. La première valeur, fausse, est donc devenue la référence, et toutes les bonnes valeurs suivantes ont été rejetées. Sempra pesait alors 99,8 % de notre « marché ».

Correction : la référence est la médiane des 4 dernières déclarations, *acceptées ou non*. Une erreur isolée est rejetée, et une erreur initiale est oubliée dès que les bonnes valeurs sont majoritaires. Après correction : corrélation 0,991.

**La leçon** : un contrôle global (« est-ce que mon panel ressemble au marché ? ») attrape des erreurs que des dizaines de contrôles locaux ratent.

### 12.4 Pourquoi garder un seuil qui passe de justesse
Le seuil « au moins 60 % de lignes complètes » passe avec 60,2 % début 2011. On pourrait le baisser à 55 % pour être tranquille. Ce serait une mauvaise habitude : un seuil ajusté *après* avoir vu le résultat ne protège plus rien. On le garde, et on le documente.

### 12.5 La date de début des évaluations
Décision : `period.evaluation_start = 2011-01-01` dans `configs/base.yaml`. Le panel garde 2010, où le momentum et la volatilité sont complets. Mais les modèles qui utilisent des features comptables ne seront évalués qu'à partir de 2011, quand les comptes annuels XBRL sont disponibles.

### 12.6 Le pipeline en une commande
`python -m qcs.pipeline` enchaîne les 6 étapes dans l'ordre de leurs dépendances, puis les contrôles. Le cadrage l'exige : n'importe qui doit pouvoir reconstruire tout le projet avec une commande. Grâce au cache, un second lancement ne retélécharge rien.

### 12.7 `biais.md` v1
Le document commence maintenant par une **synthèse en un tableau** : 12 biais, chacun avec sa mesure, le **sens probable de son effet** sur les résultats (optimiste, pessimiste, neutre) et son traitement. Suit l'inventaire des corrections manuelles. C'est la page qu'un recruteur ou un relecteur lira en premier : elle montre qu'on sait exactement ce que valent nos données.

---

## 13. Phase 2A — mesurer une stratégie, expliqué

Fichiers : `src/qcs/features/preprocess.py`, `src/qcs/backtest/engine.py`, `metrics.py`, `registry.py`, `run_single_factors.py`, `compare_french.py`. Résultats : `results/phase2a/`, `results/registry.jsonl`.

### 13.1 La pré-inscription : écrire ses attentes avant de regarder
Avant de calculer le moindre rendement, on a écrit dans le journal ce qu'on attendait de chaque signal, avec le protocole exact (période, portefeuilles, coûts). Pourquoi ? Une fois les résultats vus, il est très tentant de les « expliquer » après coup, ou de changer discrètement le protocole jusqu'à ce que ça marche. Écrire avant rend cette dérive visible. C'est la pratique des essais cliniques, appliquée à la finance. Bilan : 7 attentes sur 9 confirmées, 2 démenties (le momentum est nul, et le biais de survie ne se voit pas dans les long-short).

### 13.2 Le registre des essais
Chaque essai (un signal, une pondération) est **inscrit avant d'être calculé** dans `results/registry.jsonl`, un fichier où l'on ne fait qu'**ajouter** : on n'efface jamais un essai décevant. Le nombre total d'essais sert à calculer le Sharpe dégonflé (13.6). Les variantes de coûts ou d'exécution d'un même essai sont des analyses de sensibilité, pas de nouveaux essais.

### 13.3 Des features aux portefeuilles
- **Rang transversal** : chaque mois, chaque feature devient un rang entre −0,5 et +0,5 parmi les actions du mois. Les valeurs extrêmes sont neutralisées, et chaque mois ne voit que lui-même (pas de fuite).
- **Signe** : on oriente chaque signal comme la littérature (par exemple, long les *faibles* volatilités).
- **Portefeuille par déciles** : on trie les actions en 10 groupes ; on achète le groupe du haut (+1) et on vend à découvert celui du bas (−1). Le portefeuille est **autofinancé** : la vente finance l'achat. Le **levier brut** (somme des positions en valeur absolue) vaut 2.
- **Pondération égale** (chaque action pèse pareil) ou **par capitalisation** (les grosses pèsent plus, comme un indice). La seconde est plus réaliste et moins coûteuse à mettre en œuvre.

### 13.4 Le moteur de backtest
- **Rendement de détention** : le produit des rendements quotidiens entre deux dates d'exécution. Le même code sert à l'exécution standard (à la clôture de fin de mois) et décalée (le lendemain). Un contrôle vérifie que la version standard redonne exactement la cible du panel (73 018 lignes, écart 0).
- **Rotation** (*turnover*) : le montant échangé à chaque rééquilibrage, Σ|nouveau poids − ancien poids après dérive|. « Après dérive » signifie que les poids ont bougé avec les prix pendant le mois : une action qui a monté pèse plus qu'au départ. Remplacer entièrement un long-short à levier 2 donne une rotation de 4.
- **Coûts** = rotation × coût par dollar échangé (10, 20 ou 30 points de base). Le reversal en est l'illustration : son rendement brut est nul, mais avec une rotation de 3,6 par mois, 20 pb de coûts lui retirent environ 9 % par an.

### 13.5 L'IC et le t de Newey-West
- **IC de rang** (*Information Coefficient*) : chaque mois, la corrélation de Spearman entre le signal et le rendement du mois suivant. Il mesure la capacité à **classer**, indépendamment de la construction du portefeuille. Un IC de 0,02 paraît minuscule, mais appliqué à 400 actions chaque mois pendant 15 ans, c'est un vrai avantage.
- **t de Newey-West** : le t de Student classique suppose des observations indépendantes. Or les IC d'un mois à l'autre sont liés (les signaux évoluent lentement). Newey-West corrige l'écart-type de la moyenne pour tenir compte de cette **autocorrélation**. Repère : |t| > 2 ≈ significatif à 5 %.

### 13.6 Sharpe, alpha, Sharpe dégonflé
- **Sharpe** (annualisé) : rendement moyen / volatilité × √12. Un Sharpe de 0,7 sur 15 ans est respectable pour un seul facteur.
- **Alpha Fama-French** : on régresse les rendements de la stratégie sur les 6 facteurs. L'alpha (la constante) est ce que les facteurs connus n'expliquent pas. La rentabilité garde 5,2 %/an d'alpha *même après* contrôle par le facteur de rentabilité de Fama-French (RMW) : notre version capte autre chose, ou le capte mieux dans le S&P 500.
- **Sharpe dégonflé** (*deflated Sharpe ratio*, Bailey et López de Prado) : la probabilité que le vrai Sharpe soit positif, en tenant compte de **combien d'essais on a faits**, de la durée de l'échantillon, et de la forme de la distribution (asymétrie, queues épaisses). Avec 16 essais, le meilleur Sharpe attendu *par pur hasard* n'est pas nul. La rentabilité obtient 0,74 : prometteur, mais pas significatif à 95 %. **C'est la réponse rigoureuse au *multiple testing*.**

### 13.7 Ce qu'on a appris
- **Seule la rentabilité fonctionne** dans le S&P 500 sur 2011-2025. Value, momentum, taille et faible volatilité sont nuls ou négatifs, ce qui est cohérent avec la littérature récente sur les grandes capitalisations (les anomalies sont plus faibles là où les investisseurs sont nombreux et informés).
- **Les coûts tuent les signaux rapides** : le reversal et, dans une moindre mesure, le momentum et la volatilité, dont les portefeuilles changent beaucoup chaque mois.
- **Le biais de survie ne se voit pas dans les long-short** : comparés aux jambes « grandes capitalisations » des portefeuilles de French (univers complet, faillites comprises), nos facteurs ne font pas systématiquement mieux. Les différences de construction (rééquilibrage mensuel contre annuel) pèsent plus. Un biais réel peut être petit *pour une question donnée* : il faut le mesurer pour chaque usage.
- **Un signal à creuser** : notre rentabilité n'est corrélée qu'à 0,37 avec celle de French. Avant de lui faire confiance, il faudra comprendre pourquoi.

---

## 14. Phase 2B — les modèles en walk-forward, expliqué

Fichiers : `src/qcs/models/walk_forward.py`, `estimators.py`, `run_models.py`. Résultats : `results/phase2b/`.

### 14.1 Le walk-forward, concrètement
Pour tester l'année 2017, on entraîne le modèle sur toutes les dates **de décembre 2009 à octobre 2016**, puis on prédit chaque mois de 2017. Pour 2018, on ré-entraîne jusqu'à octobre 2017, et ainsi de suite jusqu'en 2025. La fenêtre **croît** : chaque modèle voit tout le passé disponible.

Pourquoi s'arrêter à octobre et pas à décembre ? Le modèle est entraîné fin décembre 2016. La cible de la date de novembre (le rendement de décembre) n'est connue que ce jour-là, donc on s'arrête à novembre. On retire encore un mois de marge, l'**embargo**, pour ne prendre aucun risque de chevauchement. Résultat : octobre.

### 14.2 La validation interne, et la purge
Pour choisir les hyperparamètres (la pénalité de ridge, la taille des arbres de LightGBM), on ne regarde **jamais** l'année de test. On découpe la fenêtre d'entraînement : les 24 derniers mois servent de **validation**, et on apprend sur ce qui précède. La configuration au meilleur IC de validation est retenue, puis le modèle est ré-entraîné sur toute la fenêtre.

La **purge** : entre la fin de la sous-fenêtre d'apprentissage et le début de la validation, on laisse 2 mois. Sinon, la cible d'une date d'apprentissage (le rendement du mois suivant) serait exactement le *reversal* de la première date de validation, une fuite subtile.

### 14.3 Les trois modèles
- **Composite** : la moyenne des 8 rangs. Pas d'apprentissage, donc pas de surapprentissage possible. C'est la référence que tout modèle doit battre.
- **Ridge** : une régression linéaire où l'on pénalise la taille des coefficients (L2). Plus la pénalité α est forte, plus les coefficients sont tirés vers 0. C'est utile quand le signal est faible, car on évite de surréagir au bruit.
- **LightGBM** : des centaines de petits arbres de décision, chacun corrigeant les erreurs des précédents (*boosting*). Il peut capter des effets **non linéaires** et des **interactions** (« la value marche seulement chez les entreprises rentables »). Le prix à payer : il surapprend facilement quand les données sont bruitées.

### 14.4 Ce qui s'est passé, et pourquoi
**Aucun modèle n'est rentable après coûts**, alors que la rentabilité seule l'est (Sharpe net 0,7). Trois raisons :
1. **La dilution.** Sept signaux sur huit sont nuls sur la période. Les combiner ajoute surtout du bruit au seul signal utile.
2. **Le bruit de la sélection.** La pénalité de ridge retenue saute de 1 à 10 000 d'une année à l'autre. Quand l'IC de validation vaut 0,01 ± 0,03, « choisir la meilleure configuration » revient à tirer au sort. Leçon : la validation croisée ne fonctionne que si le signal dépasse le bruit d'estimation.
3. **La rotation.** Les modèles s'appuient sur le reversal et le momentum, dont les classements changent entièrement chaque mois. Les portefeuilles tournent à environ 2 par mois, et les coûts effacent tout.

### 14.5 Pourquoi on ne « corrige » pas tout de suite
On pourrait retirer le reversal, lisser les prédictions, essayer d'autres grilles… et finir par trouver une variante qui marche. Mais chaque tentative *après avoir vu les résultats* est un essai de plus. Les présenter comme un résultat propre serait du **snooping**. Si on teste ces idées, ce sera comme de **nouveaux essais pré-inscrits**, comptés dans le Sharpe dégonflé.

C'est aussi un résultat en soi, intéressant pour un recruteur : sur des grandes capitalisations, avec des données gratuites et des coûts réalistes, **le machine learning n'apporte rien par rapport à un bon signal économique**. Le dire honnêtement vaut plus qu'un backtest à Sharpe 3.

---

## 15. Phase 2C — le portefeuille optimisé, expliqué

Fichiers : `src/qcs/portfolio/risk.py`, `optimizer.py`, `run_optimized.py`. Résultats : `results/phase2c/`.

### 15.1 Pourquoi optimiser
Un portefeuille par déciles est simple, mais il ignore trois choses : le **risque** (deux actions très corrélées comptent comme deux paris indépendants), l'**exposition au marché** (un long-short « faible volatilité » est structurellement short le marché), et les **coûts** (on rachète tout le décile chaque mois, même si le signal a à peine bougé). L'optimisation traite les trois d'un coup.

### 15.2 Le modèle de risque
Il faut estimer comment les ~450 actions bougent ensemble : une matrice de covariance 450 × 450. Avec un an de données quotidiennes, l'estimation directe est très bruitée, et un optimiseur exploite ce bruit (il « trouve » des combinaisons sans risque qui n'existent pas).

- **Modèle factoriel** : on suppose que chaque action bouge à cause de 6 facteurs communs (les facteurs Fama-French) plus un risque qui lui est propre. On n'estime plus que les expositions (6 par action), la covariance des 6 facteurs et un risque propre par action. Formule : Σ = B F Bᵀ + D.
- **Ledoit-Wolf** : on garde la covariance complète, mais on la « rétrécit » (*shrinkage*) vers une cible simple. La force du rétrécissement est calculée mathématiquement pour minimiser l'erreur.

### 15.3 Le rendement attendu : la règle de Grinold
On transforme un signal (un rang) en rendement attendu : α = IC × volatilité propre × score. L'**IC** (fixé à 0,02 à l'avance) dit à quel point on croit au signal. La **volatilité propre** dit qu'un même signal « vaut » plus sur une action qui bouge beaucoup. Le **score** est le rang transformé en loi normale.

### 15.4 L'optimisation
On cherche les poids qui **maximisent le rendement attendu moins les coûts de transaction**, sous contraintes :
- autofinancé (les achats = les ventes) ;
- bêta marché nul (le portefeuille ne dépend pas de la direction du marché) ;
- 2 % maximum par action, levier brut ≤ 2 ;
- volatilité prévue ≤ 10 % par an.

La **pénalité de rotation** (κ × 20 pb × montant échangé) fait que l'optimiseur ne trade que si le gain attendu dépasse le coût. C'est un problème d'**optimisation convexe**, résolu exactement par `cvxpy` en 0,05 s.

### 15.5 La question du signal, sans snooping
On n'a pas optimisé « le signal qui a marché ». On a appliqué la même optimisation, réglée à l'avance, aux **11 signaux déjà inscrits**, et regardé le gain moyen. La question porte sur la *construction*, pas sur le choix du signal.

### 15.6 Ce qu'on a appris
- **L'optimisation ne crée pas d'alpha : elle arrête d'en détruire.** Gain moyen de +0,20 de Sharpe net, 7 signaux sur 11 améliorés, mais surtout en passant de « perdant » à « nul ». La rotation est divisée par 5 à 10 pour les signaux rapides.
- **Pour le seul bon signal (la rentabilité), elle coûte un peu** (Sharpe net 0,69 → 0,61) : peu de rotation à gagner, et les contraintes diluent l'exposition.
- **La neutralité au marché fonctionne, imparfaitement** : le bêta prévu est nul, mais le bêta réalisé dérive (−0,14 pour la faible volatilité, contre −0,66 avec les déciles).
- **Le modèle de risque sous-estime le risque** (biais de 1 à 1,5) : c'est la **malédiction de l'optimiseur**. Il se concentre là où le modèle de risque se trompe le plus. Fait instructif : le simple Ledoit-Wolf est mieux calibré que le modèle factoriel.
- **Le Sharpe dégonflé baisse à chaque nouvelle question** : la rentabilité optimisée n'a plus qu'un DSR de 0,47 avec 55 essais au registre. Chaque question posée aux mêmes données a un prix statistique.

### 15.7 La conclusion de la phase 2, en trois phrases
Sur le S&P 500 2013-2025 avec des données gratuites : (1) seule la rentabilité prédit les rendements après coûts, sans être significative une fois corrigée du multiple testing ; (2) le machine learning n'apporte rien ; (3) l'optimisation sous contrainte de rotation rend neutres des stratégies perdantes, sans créer de performance. C'est un résultat honnête, et c'est précisément ce qu'on attend d'un chercheur quantitatif.

---

## 16. Phase 3A — prévoir la volatilité : mesures et modèles de référence

Fichiers : `src/qcs/volatility/measures.py`, `analysis.py`, `models.py`, `evaluate.py`, `run_benchmarks.py`. Résultats : `results/phase3a/`.

### 16.1 Pourquoi la volatilité est prévisible (et les rendements non)
Si tout le monde savait qu'une action va monter demain, elle aurait déjà monté aujourd'hui : les rendements sont presque imprévisibles. La **volatilité**, elle, n'offre pas ce genre de gain immédiat, et elle a une propriété très forte : la **persistance**. Une période agitée est suivie d'une période agitée (*volatility clustering*). C'est pourquoi on peut la prévoir.

### 16.2 Mesurer la volatilité avec des données quotidiennes
On ne voit jamais la « vraie » variance : on la mesure. Avec des données quotidiennes, la mesure de base est le **rendement au carré** (r²). Sur un jour, elle est extrêmement **bruitée** : un jour calme dans une période agitée donne un r² minuscule. En moyennant sur 5 ou 22 jours, le bruit diminue.

- **Variance réalisée sur h jours** : RV_h = moyenne des r² des h prochaines séances. C'est la **cible**.
- **Garman-Klass** : une estimation de la variance du jour à partir de l'ouverture, du plus haut, du plus bas et de la clôture. Elle est moins bruitée que r², car elle utilise toute l'amplitude de la journée. On s'en sert pour vérifier la robustesse.

### 16.3 La perte QLIKE
Pour comparer des prévisions de variance, on ne peut pas utiliser n'importe quelle erreur : la cible est elle-même bruitée. Patton (2011) a montré que deux pertes classent correctement les modèles malgré ce bruit : la **MSE** et la **QLIKE** = RV/F − log(RV/F) − 1.
- La QLIKE est **relative** : se tromper de 10 % coûte pareil en période calme ou agitée.
- Elle est **asymétrique** : sous-estimer le risque coûte plus cher que le surestimer, ce qui est raisonnable pour un gérant.
- Elle est peu sensible aux valeurs extrêmes. La MSE, elle, est dominée par quelques journées : chez nous, le 1 % des pires observations fait 71 à 100 % de la MSE totale.

### 16.4 L'analyse des séries
- **ADF** (« la série dérive-t-elle comme une marche aléatoire ? ») est rejeté pour 99,8 % des actions : la volatilité revient vers une moyenne.
- **KPSS** (« la série est-elle stationnaire à mémoire courte ? ») est rejeté pour 80 %. Rejeter les deux, c'est la signature de la **mémoire longue** : la volatilité revient vers sa moyenne, mais très lentement.
- **L'autocorrélation décroît lentement**, en loi de puissance (exposant de mémoire longue d ≈ 0,33). Son niveau est faible (0,05 à 22 jours), mais c'est un effet du bruit de la mesure (le log d'un r² quotidien), pas une absence de persistance.
- **L'effet de levier** : une baisse fait monter la volatilité future plus qu'une hausse. Il est plus fort pour l'indice (−0,15) que pour une action seule (−0,06).

### 16.5 Les modèles de référence
- **Naïf** : « la variance des 22 derniers jours continue ».
- **HAR** (Corsi, 2009) : une régression de la variance future sur la variance du jour, de la semaine et du mois passés. Trois horizons de mémoire suffisent à imiter la mémoire longue. C'est le standard du domaine, car il est simple et robuste.
- **GARCH(1,1)** : la variance de demain = une constante + une réaction au choc d'aujourd'hui + la persistance de la variance d'aujourd'hui. Il est estimé par maximum de vraisemblance.
- **GJR-GARCH** : GARCH, plus un terme qui ne s'active qu'après une baisse (effet de levier).

### 16.6 Ce qu'on a trouvé
- **À 5 et 22 jours, HAR gagne en moyenne** (Diebold-Mariano significatif). Mais en regardant la **médiane** par action et par année, GARCH et GJR sont légèrement meilleurs. La différence vient de quelques **échecs catastrophiques** de GARCH, sur des actions aux cours figés (Amcor en 2019 : prévision quasi nulle, QLIKE de 19 686). **Le vrai atout de HAR, c'est sa robustesse.**
- **HAR estimé sur toutes les actions ensemble vaut HAR action par action**, et tient mieux en période de stress.
- **À 1 jour, la référence naïve est difficile à battre** : la cible est trop bruitée.

### 16.7 Deux erreurs de ma part, et comment on les traite
1. **La correction de Jensen.** Un modèle en logarithmes prédit log RV. Pour revenir à RV, on ne peut pas juste prendre l'exponentielle : en moyenne, exp(log X) sous-estime X. La correction pré-inscrite, exp(μ + s²/2), suppose des erreurs normales. Or à 1 jour, le log d'un r² suit une loi très asymétrique (log-χ²), et cette correction surestime la variance d'un facteur 3. La correction de **Duan** (« smearing ») utilise la moyenne empirique de exp(résidus) : elle est juste quelle que soit la loi. Elle a été ajoutée **en amendement post-hoc**, daté et étiqueté, *à côté* du résultat pré-inscrit, qu'on ne supprime pas.
2. **Une attente mal posée** : j'attendais des pertes 2 à 5 fois plus fortes en période de stress. C'est vrai pour la MSE, pas pour la QLIKE, qui est relative.

**La leçon** : la pré-inscription ne garantit pas qu'on ne se trompe pas. Elle garantit qu'on **voit** ses erreurs et qu'on ne peut pas les effacer discrètement.

### 16.8 Le test de Diebold-Mariano
Il répond à la question : « le modèle A est-il *significativement* meilleur que B, ou est-ce la chance ? ». Chaque jour, on calcule la différence de perte entre A et B, moyennée sur toutes les actions. On teste ensuite si la moyenne de cette série est nulle, avec un t de Newey-West. La correction est indispensable ici : des prévisions à 22 jours faites deux jours de suite se chevauchent presque entièrement, donc leurs erreurs sont fortement liées.

---

## 17. Phase 3B — le machine learning et le deep learning sur la volatilité

Fichiers : `src/qcs/volatility/features.py`, `gbm.py`, `sequences.py`, `nets.py`, `run_learners.py`, `eval_learners.py`, `har_gk_posthoc.py`. Résultats : `results/phase3b/`.

### 17.1 Les variables
En plus des moyennes de HAR, les modèles appris reçoivent : l'amplitude de la journée (Garman-Klass) et ses moyennes, les rendements passés et leur partie négative (effet de levier), le volume relatif, la volatilité du marché (SPY), le **VIX**, la taille, et le nombre de jours depuis le dernier rapport trimestriel (la volatilité monte autour des publications de résultats). Toutes sont connues à la clôture du jour de la prévision.

Le **VIX**, c'est « l'indice de la peur » : la volatilité que les options sur le S&P 500 anticipent pour les 30 prochains jours. Il est calculé par le marché, donc il contient des anticipations, pas seulement le passé.

### 17.2 Les trois modèles appris
- **LightGBM global** : des arbres boostés, entraînés sur toutes les actions ensemble (un modèle « global » plutôt qu'un modèle par action). L'**arrêt précoce** stoppe l'ajout d'arbres dès que l'erreur de validation cesse de baisser : ici après 60 à 240 arbres, signe que le signal à apprendre est mince.
- **LSTM** (*Long Short-Term Memory*) : un réseau **récurrent**. Il lit les 66 dernières séances une par une, comme les mots d'une phrase, et garde une « mémoire » qu'il met à jour à chaque pas. Il peut apprendre *quelles* séances passées comptent, au lieu d'utiliser des moyennes fixes.
- **Transformer temporel** : la même idée que dans les modèles de langage. Un mécanisme d'**attention** permet à chaque séance de « regarder » toutes les autres et de pondérer leur importance. Il est plus puissant en théorie, mais plus gourmand en données (test : il apprend mal avec 6 000 exemples et parfaitement avec 30 000).
- Les réseaux ont **une tête à 3 sorties** : un seul modèle prédit les trois horizons à la fois.

### 17.3 Les contraintes réelles
- **Conflit de bibliothèques** : LightGBM et PyTorch embarquent chacun leur propre moteur de calcul parallèle (OpenMP). Dans un même programme, PyTorch se bloquait. Après diagnostic par de petits scripts de test, on a découpé le code en modules qui ne se mélangent jamais, et on lance chaque étape dans un processus séparé. C'est typique d'un vrai projet : une bonne partie du travail consiste à faire *tourner* les choses.
- **Le budget de calcul** : entraîner les deux réseaux prend 16 minutes par année sur CPU. Pour 13 années, cela dépassait le budget de 3 heures fixé à l'avance. La règle pré-inscrite a donc imposé un ré-entraînement **tous les 2 ans**. Fixer cette règle *avant* de voir les résultats évite la tentation de choisir le calendrier qui donne les meilleurs chiffres.

### 17.4 Les résultats
Contrairement aux rendements (phase 2), **le deep learning marche sur la volatilité** : le LSTM bat HAR de 5 % (1 jour), 13 % (5 jours) et 15 % (22 jours) en QLIKE, de façon très significative, en moyenne comme en médiane.

### 17.5 La décomposition : information ou modèle ?
Les modèles appris voient l'amplitude intrajournalière (Garman-Klass), pas HAR. Les importances de LightGBM montrent qu'elle domine. **Le gain vient-il du modèle, ou simplement d'une meilleure information ?** Pour répondre, on a ajouté (en post-hoc, étiqueté) un HAR linéaire qui reçoit les mêmes variables Garman-Klass :
- **à 1 jour**, ce HAR enrichi récupère presque tout le gain (+3,9 % sur les +4 à 5 %) : c'est l'information qui compte ;
- **à 5 jours**, il récupère les deux tiers (+8,6 % sur +12 à 13 %) ;
- **à 22 jours**, les réseaux séquentiels gardent **+7 à +9 %** au-delà de HAR enrichi, et LightGBM rien. Lire l'historique comme une séquence capte une dynamique que des moyennes fixes ratent.

**La leçon, très utile en entretien** : quand un modèle complexe bat un modèle simple, il faut toujours vérifier s'il a accès à plus d'information. Sinon, on attribue au modèle un mérite qui revient aux données.

### 17.6 Ce qui n'a pas marché comme prévu
- **La combinaison** (moyenne de HAR, LightGBM et LSTM) n'est pas la meilleure : à 22 jours, HAR et LightGBM, plus faibles, tirent la moyenne vers le bas. Combiner n'aide que si les modèles sont de qualité comparable.
- **Le filtre de cours figés** n'a presque rien filtré (207 origines). Les cours figés d'Amcor étaient *avant* son entrée dans l'indice, dans les données qui servent à *estimer* GARCH, pas dans les jours de prévision. Bien viser un filtre demande de comprendre *où* le problème agit.
- **Les gains dépassent 10 %**, au-delà de ma prudence pré-inscrite : sur la volatilité, il restait plus à gagner que je ne le pensais.

---

## 18. Phase 3C — la prévision de volatilité dans le portefeuille

Fichiers : `src/qcs/portfolio/risk.py` (`adjust_specific_risk`), `src/qcs/portfolio/run_vol_risk.py`. Résultats : `results/phase3c/`.

### 18.1 L'idée
En phase 2C, le modèle de risque **sous-estimait** le risque des portefeuilles (biais de 1 à 1,5). Ce modèle estime le risque propre de chaque action par sa moyenne des 12 derniers mois. En 3B, on a appris à prévoir la volatilité bien mieux que par une moyenne passée. Question naturelle : en injectant ces prévisions dans le modèle de risque, corrige-t-on la sous-estimation ?

Concrètement, on multiplie le risque propre de chaque action par le rapport « volatilité prévue à 22 jours / volatilité de l'année passée », borné entre ×0,25 et ×4. Trois versions : R0 (sans ajustement, comme en 2C), R1 (prévision du LSTM), R2 (prévision de HAR, en témoin).

### 18.2 Un bug de reproductibilité, trouvé par un contrôle
Le protocole exigeait que R0 redonne *exactement* les résultats de 2C. Ce n'était pas le cas (écart de 0,05 % sur un mois). L'enquête :
- même programme, deux fois : identique ;
- deux programmes distincts : différent, même en limitant le calcul à un seul fil ;
- deux programmes avec l'aléa de hachage de Python fixé : **identique**.

La cause : la liste des actions de chaque date était un **`set`** Python. Par sécurité, Python mélange l'ordre de parcours des `set` de chaînes de caractères différemment à chaque lancement. L'optimiseur recevait donc les actions dans un ordre différent, ce qui changeait d'infimes arrondis dans les cas où le solveur trouvait une solution « approchée ». Comme chaque portefeuille dépend du précédent, l'écart se propageait.

Correction : **trier** les actions. Effet sur les résultats de 2C : au millième près. Mais la leçon est importante : **la reproductibilité ne se résume pas à fixer les graines aléatoires.** Un ordre d'itération non déterministe suffit à la casser, et seul un contrôle d'égalité exacte l'a révélé.

### 18.3 Le résultat : négatif
- **La calibration ne s'améliore pas, elle se dégrade** avec le LSTM (erreur moyenne de 0,18 à 0,24 ; 1 signal amélioré sur 11).
- La volatilité réalisée et le Sharpe ne changent pas.
- Sur les portefeuilles par déciles (non optimisés), l'ajustement HAR aide un peu.

### 18.4 Pourquoi
Un portefeuille de 400 positions est **diversifié** : les risques propres des actions se compensent largement. Le risque qui reste, c'est le risque **commun**, porté par les facteurs et leurs corrélations. Améliorer la prévision du risque propre, même parfaitement, ne touche presque pas le risque du portefeuille. Et un optimiseur exploite les fluctuations des prévisions : quand une action « paraît » moins risquée, il l'achète, précisément là où la prévision peut se tromper.

**La leçon générale** : un modèle meilleur sur sa propre métrique (la QLIKE d'une prévision par action) n'améliore pas forcément le système dans lequel on l'insère (le risque d'un portefeuille optimisé). Il faut toujours mesurer le gain *dans l'usage final*, ce que demandait justement le cadrage.

---

## 19. Phase 4 — le deep learning sur les rendements

Fichiers : `src/qcs/models/deep.py`, `run_deep.py`, `src/qcs/backtest/bootstrap.py`. Résultats : `results/phase4/`.

### 19.1 Les deux réseaux
- **MLP** (*perceptron multicouche*) : les 16 entrées passent dans deux couches de neurones (32 puis 16). Chaque neurone fait une somme pondérée, puis une fonction simple (**ReLU** : on garde les valeurs positives, on met les autres à zéro). Empiler des couches permet d'apprendre des effets non linéaires. Chaque action est traitée seule.
- **Attention transversale** : chaque mois, le réseau reçoit **toutes les actions ensemble**, et l'**attention** lui permet de comparer chacune aux autres. Un test vérifie que l'ordre des actions n'a aucune influence et qu'un mois ne peut pas influencer un autre mois.

Deux protections contre le surapprentissage : le **dropout** (éteindre au hasard 20 % des neurones pendant l'apprentissage) et le **weight decay** (pénaliser les gros poids, comme ridge).

### 19.2 Une ambiguïté corrigée avant les résultats
Une **époque** est un passage complet sur les données d'entraînement. L'arrêt précoce choisit leur nombre. Fallait-il ensuite ré-entraîner sur toute la fenêtre ? La pré-inscription disait « identique à 2B », où c'était le cas. Sans cela, les réseaux de 2013 n'auraient vu que 10 mois contre 35 pour ridge : comparaison injuste. La précision a été commitée avant tout résultat.

### 19.3 L'ensemble de graines
Un réseau dépend de son initialisation aléatoire. On en entraîne 5 et on moyenne leurs prédictions pour réduire ce bruit.

### 19.4 Le bootstrap par blocs
Un Sharpe mesuré sur 155 mois est incertain. Le **bootstrap** fabrique 2 000 historiques alternatifs en retirant au hasard des morceaux du vrai, et regarde comment le Sharpe varie. L'**intervalle de confiance à 95 %** garde les 95 % centraux. On tire des **blocs de 12 mois**, car des mois voisins sont liés. Pour comparer deux modèles, on tire les **mêmes mois** pour les deux (bootstrap **apparié**) : leurs mouvements communs s'annulent, et l'écart est mesuré bien plus précisément.

### 19.5 Résultat : négatif
| | IC (t) | Sharpe net VW [95 %] |
|---|---|---|
| MLP | −0,003 (−0,3) | −0,33 [−0,76 ; +0,11] |
| Attention | −0,007 (−0,7) | −0,96 [−1,36 ; −0,35] |
| *Rentabilité seule* | *0,021 (3,1)* | *0,69* |

- Sur la validation, l'attention fait pire qu'une **prédiction constante** dans 80 % des entraînements : il n'y a presque rien à apprendre dans ces 8 signaux.
- L'attention perd significativement. Inverser son signe après coup serait du **snooping**.
- La moyenne des 5 graines ne fait pas mieux que les graines seules : moyenner réduit le bruit, mais ne crée pas de signal.

### 19.6 Pourquoi ça marche sur la volatilité et pas ici
La volatilité est persistante, donc il y a un signal fort à apprendre. Un rendement prévisible serait exploité, et donc effacé, par les investisseurs. Plus un modèle est souple, plus il apprend le bruit quand le signal est faible.

### 19.7 Ce qu'on n'a pas le droit de conclure
- Que le deep learning ne marche jamais sur les rendements : ici, 8 variables, ~400 grandes actions, une architecture par famille.
- Que l'écart avec la rentabilité est exact : elle a été repérée en 2A sur une période qui recouvre le test, donc son avance est probablement surestimée.

---

## 20. Phase 5 — le texte des rapports annuels (« Lazy Prices »)

Fichiers : `src/qcs/text/` (`filings.py`, `parse.py`, `embed.py`, `signals.py`, `run_text.py`), `src/qcs/backtest/fama_macbeth.py`. Résultats : `results/phase5/`.

### 20.1 L'idée
Chaque année, une entreprise cotée dépose un **10-K** à la SEC : son rapport annuel, environ 60 000 mots. D'une année à l'autre, la plupart des entreprises le recopient presque à l'identique. L'article « Lazy Prices » (Cohen, Malloy et Nguyen, 2020) montre que celles qui le **modifient beaucoup** ont ensuite de moins bons rendements. Le changement trahit souvent un problème (nouveau risque, litige, changement de direction), et les investisseurs, qui ne relisent pas 60 000 mots, le remarquent tard. Stratégie : **long les textes stables, short les textes qui changent**.

Deux sections comptent particulièrement :
- l'**Item 1A** (*Risk Factors*) : la liste des risques que l'entreprise reconnaît ;
- l'**Item 7** (*MD&A*, analyse de la direction) : le commentaire des résultats par la direction.

### 20.2 Les deux signaux
- **T1, le témoin lexical.** On compte les mots de chaque rapport (fréquences, ou **tf** pour *term frequency*), puis on mesure la **similarité cosinus** entre les deux comptages. Imagine chaque rapport comme une flèche dans un espace à une dimension par mot du dictionnaire : le cosinus vaut 1 si les flèches pointent dans la même direction (mêmes proportions de mots), moins sinon. Aucun modèle entraîné : T1 ne peut rien savoir du futur.
- **T2, les embeddings.** Un **embedding** est une liste de nombres (ici 384) qui résume le **sens** d'un texte : deux phrases qui disent la même chose avec des mots différents ont des embeddings proches. On découpe les Items 1A et 7 en morceaux de 200 mots, un petit **transformer** pré-entraîné (`all-MiniLM-L6-v2`, 22 millions de paramètres) les transforme en embeddings, on en fait la moyenne par section, puis on compare les deux années par cosinus. Le modèle découpe le texte en **tokens** (morceaux de mots) et en lit au plus 256 par morceau.

### 20.3 La fuite propre aux modèles de langage
Dater correctement les dépôts ne suffit plus. Un modèle entraîné en 2021 sur des textes du web a pu « lire » ce qui est arrivé ensuite aux entreprises de 2015. Trois parades, toutes pré-inscrites :
1. on ne demande **aucun jugement** au modèle (pas de « cette entreprise va-t-elle bien ? ») : il mesure seulement si deux textes se ressemblent ;
2. un **témoin sans modèle** (T1) ;
3. une **période propre** : le modèle a été publié le 30 août 2021, donc seuls les mois de 2021-09 à 2025-11 (51 mois) sont à l'abri. Les mois antérieurs sont publiés à part, étiquetés « contaminés ». On a vérifié le **hash** (empreinte numérique) des poids : ce sont bien ceux de 2021.

### 20.4 La mesure principale : la régression de Fama-MacBeth
Un signal textuel pourrait « marcher » seulement parce qu'il ressemble à un facteur déjà connu (par exemple, les entreprises en croissance changent plus leur rapport). On veut son **gain marginal**, c'est-à-dire ce qu'il apporte **en plus** des 8 signaux classiques.

**Fama-MacBeth** : chaque mois, on fait une régression du classement des rendements du mois suivant sur le signal textuel **et** les 8 signaux (plus leurs indicateurs de valeur manquante). Le coefficient du signal textuel mesure son effet « toutes choses égales par ailleurs ». On obtient 155 coefficients, un par mois ; on en prend la moyenne et un t de Newey-West. Seuil pré-inscrit : |t| > 2.

### 20.5 Ce qu'on a mesuré
Données : 7 231 10-K téléchargés, 0 échec, 1 seul illisible. Item 1A trouvé dans 92 % des rapports, Item 7 dans 77 %.

| | T1 (mots) | T2 (embeddings) |
|---|---|---|
| Couverture du panel | 99 % | 95 % |
| IC, 155 mois (t) | 0,008 (1,7) | −0,002 (−0,5) |
| **Gain marginal Fama-MacBeth, 155 mois (t)** | **0,0035 (0,9)** | **−0,0020 (−0,5)** |
| Gain marginal, période propre, 51 mois (t) | 0,0032 (0,6) | 0,0065 (0,9) |
| Sharpe net 20 pb, déciles EW / VW / optimisé | 0,32 / 0,07 / 0,20 | −0,05 / 0,25 / 0,32 |
| Sharpe dégonflé, le meilleur | 0,16 | 0,11 |

**Conclusion : aucun des deux signaux n'apporte d'information significative au-delà des 8 facteurs.** Sur la période propre de T2, le résultat est **inconclusif** : avec 51 mois, seul un IC supérieur à ≈ 0,025 aurait été détectable (calcul de puissance fait avant les résultats).

### 20.6 Les attentes pré-inscrites
6 attentes sur 8 tenues.
- ✔ Couverture (T1 ≥ 85 %, T2 ≥ 70 %), IC de T1 entre 0 et 0,010 non significatif, gain marginal non significatif, T2 propre inconclusif, rotation < 0,6 par mois (0,40 à 0,44), aucun Sharpe dégonflé > 0,95.
- ✘ **T1 et T2 moins corrélés que prévu** (0,22, contre 0,3 à 0,7 attendus). Les deux mesurent des choses différentes : T1 compare tout le document par ses mots, T2 seulement deux sections par leur sens. Et T1 est très « tassé » (médiane 0,9987) car les mots courants dominent le comptage.
- ✘ **Écart d'IC propre/contaminé de T2 : 0,015**, au-delà du seuil de 0,01. Mais **dans le sens inverse d'une fuite** : T2 fait *mieux* sur la période propre (0,008) que sur la période contaminée (−0,007). Un modèle qui « connaîtrait le futur » ferait l'inverse. Les deux IC sont non significatifs : c'est du bruit.

### 20.7 Les pièges à éviter en lisant ces chiffres
- **T1 seul sur la période propre** a un t de 2,3. Ce n'est pas la mesure principale (la période propre ne concerne que T2, T1 n'a pas de modèle), et le t tombe à 0,6 avec les contrôles : l'effet vient de facteurs connus. Le mettre en avant serait du **snooping**.
- **T2 optimisé** a un alpha de t = 2,7 : c'est une mesure secondaire parmi des dizaines, et son Sharpe dégonflé vaut 0,11.
- Pourquoi l'anomalie disparaît ici : elle est publiée depuis 2020 (et connue depuis 2018 en document de travail), elle est plus faible sur les grandes capitalisations, et notre extraction des sections est imparfaite (l'Item 7 fait 1 543 mots au médian : un renvoi du type « voir Item 8 » coupe souvent la section trop tôt).

### 20.8 Deux incidents pratiques
- **Le disque.** 7 231 rapports font ≈ 2 Go compressés. Le téléchargement s'arrête de lui-même sous 1,5 Go libres, et reprend grâce au cache.
- **La mise en veille.** `caffeinate` empêche la veille automatique, pas celle due au capot fermé : le calcul des embeddings, prévu pour 45 minutes, a duré un jour et demi.

---

## 21. Phase 6 — la rédaction : rapport, reproductibilité, dépôt public

Fichiers : `report/report.tex` (le rapport), `src/qcs/report/build.py` (figures et tableaux), `src/qcs/reproduce.py`, `.github/workflows/tests.yml`, `LICENSE`.

### 21.1 Aucune nouvelle expérience
La phase 6 ne lance aucun nouvel essai : le registre reste à 89. Si on testait de nouvelles variantes maintenant, en connaissant tous les résultats, ce serait du **snooping**. Le rapport ne fait que mettre en forme des résultats existants.

### 21.2 Des chiffres jamais recopiés à la main
Chaque nombre du rapport est une **macro LaTeX** (par exemple `\ProfSRnet`), écrite par `python -m qcs.report.build` à partir des fichiers de `results/`. Les tableaux et les figures sont générés de la même façon. Pourquoi ? Recopier 150 nombres à la main, c'est presque sûrement laisser une faute de frappe, et si un résultat change, tout le rapport se met à jour d'une commande. **LaTeX** est le langage de mise en page des articles scientifiques ; `tectonic` le compile en PDF.

### 21.3 Une correction importante : le Sharpe dégonflé final
Le Sharpe dégonflé (DSR) du registre a été calculé **au moment de chaque phase**, avec le nombre d'essais de l'époque : 16 pour la phase 2A. Mais un chercheur honnête doit compter **tous** les essais faits sur les mêmes données. Recalculé avec les 89 essais, le DSR de la rentabilité passe de **0,74 à 0,43** ; le meilleur de tous les essais vaut 0,48. C'est un recalcul à partir de statistiques déjà stockées (Sharpe, asymétrie, kurtosis), pas un nouveau backtest.

**Analogie** : un élève qui a raté 88 lancers et réussi un seul panier n'est pas un bon tireur. Plus on tente de stratégies, plus le meilleur Sharpe doit être haut pour impressionner.

### 21.4 Reproduire sans tricher sur le registre
Relancer une phase réinscrirait ses essais au registre, et gonflerait artificiellement le nombre d'essais. `python -m qcs.reproduce` écrit donc dans un dossier à part (`results_repro/`), avec son propre registre (choisi par la variable d'environnement `QCS_RESULTS_DIR`), puis compare chaque fichier avec `results/`. Vérifié sur les phases 2A et 2B : les 10 fichiers sont **identiques au bit près**, ce qui veut dire qu'aucun aléa non contrôlé ne subsiste.

### 21.5 L'intégration continue
L'**intégration continue** (CI) est un robot de GitHub qui, à chaque `push`, installe le projet sur une machine neuve et lance le lint et les 146 tests rapides. Un badge vert montre à un recruteur que le code s'installe et passe ses tests ailleurs que sur ta machine. Les tests de réseaux (PyTorch) et ceux qui demandent les données restent en local.

### 21.6 La licence
Sans licence, un code publié sur GitHub n'est légalement réutilisable par personne. La **licence MIT** autorise tout usage à condition de garder la mention de l'auteur. Elle couvre le **code**, pas les données : chaque source garde ses conditions, et les données ne sont pas publiées.

### 21.7 Ce que dit le rapport, en trois phrases
1. Sur les rendements mensuels du S&P 500, les coûts effacent ce que les modèles ajoutent, et le nombre d'essais efface ce que les coûts laissent.
2. Sur la volatilité, le machine learning marche, mais une bonne partie du gain vient de meilleures données (l'amplitude intrajournalière), et une meilleure prévision ne fait pas un meilleur modèle de risque.
3. Un modèle de langage peut servir sans fuite s'il mesure une ressemblance plutôt que de juger, et si la conclusion porte sur la période postérieure à sa publication ; ici, il n'a rien apporté.

---

## 22. Les commandes à connaître

Activer l'environnement (à faire à chaque nouveau terminal) :
```bash
source .venv/bin/activate
```
Lancer les tests :
```bash
pytest
```
Lancer le test réseau (après avoir rempli `.env`) :
```bash
pytest -m network
```
Vérifier et formater le code :
```bash
ruff check . && ruff format .
```
Voir l'historique git :
```bash
git log --oneline
```
Construire l'univers et la table d'identifiants :
```bash
python -m qcs.data.build_identifiers
```
Télécharger les prix et construire le panel quotidien :
```bash
python -m qcs.data.build_prices
```
Télécharger les facteurs Fama-French :
```bash
python -m qcs.data.build_factors
```
Construire les fondamentaux point-in-time :
```bash
python -m qcs.data.build_fundamentals
```
Tout reconstruire en une commande (≈ 1 h 30 la première fois, puis ≈ 35 min) :
```bash
python -m qcs.pipeline
```
Vérifier les panels construits :
```bash
python -m qcs.data.check_panels
```
```bash
pytest -m data
```
Construire seulement les panels (≈ 35 min) :
```bash
python -m qcs.data.build_panels
```
Lancer les 8 signaux un par un (phase 2A) :
```bash
python -m qcs.backtest.run_single_factors --tag v2
```
Lancer les modèles en walk-forward (phase 2B) :
```bash
python -m qcs.models.run_models --tag v2
```
Portefeuilles optimisés contre déciles (phase 2C ; essai à blanc d'abord) :
```bash
python -m qcs.portfolio.run_optimized --dry-run
```
```bash
python -m qcs.portfolio.run_optimized --tag v2
```
Volatilité, analyse et benchmarks (phase 3A ; essai à blanc d'abord) :
```bash
python -m qcs.volatility.run_benchmarks --dry-run
```
```bash
python -m qcs.volatility.run_benchmarks
```
Volatilité, modèles appris (phase 3B ; ≈ 2 h 30, étapes en processus séparés) :
```bash
python -m qcs.volatility.run_learners
```
Décomposition information / modèle (post-hoc) :
```bash
python -m qcs.volatility.har_gk_posthoc
```
Tests lents (réseaux) :
```bash
pytest -m slow
```
La prévision de volatilité dans le modèle de risque (phase 3C) :
```bash
python -m qcs.portfolio.run_vol_risk --tag v2
```
Deep learning sur les rendements (phase 4, ≈ 10 min) :
```bash
python -m qcs.models.run_deep --tag v2
```
Le texte des 10-K (phase 5 : ≈ 1 h 30 de téléchargement, ≈ 45 min d'embeddings, capot ouvert et Mac branché) :
```bash
python -m qcs.text.filings
python -m qcs.text.signals --stage parse
python -m qcs.text.signals --stage lexical
python -m qcs.text.signals --stage embed
python -m qcs.text.run_text
```
Rejouer une phase dans `results_repro/` et la comparer aux résultats officiels :
```bash
python -m qcs.reproduce --list
```
```bash
python -m qcs.reproduce --only 2a 2b
```
Régénérer les figures et tableaux du rapport, puis le PDF :
```bash
python -m qcs.report.build
```
```bash
cd report && tectonic report.tex
```
Comparer aux portefeuilles French « Big » :
```bash
python -m qcs.backtest.compare_french
```
Essayer le client à la main :
```bash
python -c "from qcs.data.sec_client import SecClient; c = SecClient.from_env(); print(list(c.companyfacts(320193)['facts']['us-gaap'])[:10])"
```

---

## 23. Questions d'entretien que tu dois savoir traiter

1. **« Comment évitez-vous le look-ahead bias sur les fondamentaux ? »** On date chaque valeur par sa date de dépôt (`filed`) et non par sa fin de période, et on garde la première version publiée, pas la version révisée.
2. **« Votre univers a-t-il un biais de survie ? »** Oui, en partie : composition historique du S&P 500, mais prix manquants pour certaines sociétés retirées. On le mesure par année dans `docs/biais.md` et on teste la sensibilité des résultats.
3. **« Pourquoi pas un simple train/test split ? »** Les données financières sont temporelles : mélanger passé et futur fait fuir de l'information. On utilise un walk-forward avec embargo.
4. **« Comment garantissez-vous la reproductibilité ? »** Seeds fixées, config YAML, données brutes en écriture unique, snapshots SEC datés avec hash, tests automatiques.
5. **« Pourquoi la volatilité est-elle plus prévisible que les rendements ? »** Elle est persistante (*volatility clustering*). Les rendements, eux, sont proches d'un bruit, car tout signal évident est vite arbitré par le marché.
6. **« Peut-on utiliser les prix ajustés de Yahoo pour calculer la capitalisation ? »** Non. Ils sont ajustés rétroactivement des splits futurs : la taille serait fausse, et ce serait une fuite d'information. On reconstruit le cours réel d'époque en défaisant les splits postérieurs.
7. **« Comment savez-vous que vos prix sont ceux de la bonne société ? »** Deux contrôles : les dates (la série doit couvrir l'intervalle d'appartenance) et la liquidité (le volume en dollars doit être plausible pour un membre du S&P 500). Le second a attrapé des cas que le premier laissait passer (GENZ).
8. **« Comment calculez-vous l'alpha d'une stratégie ? »** On régresse ses rendements en excès sur les facteurs Fama-French (marché, taille, value, rentabilité, investissement, momentum). L'alpha est la constante : le rendement que les facteurs connus n'expliquent pas.
9. **« Utilisez-vous le taux sans risque quotidien de French tel quel ? »** Non : il est arrondi à 0,01 % et ne prend que trois valeurs. On le recalcule à partir du taux mensuel, connu dès le début du mois, donc sans fuite.
10. **« Comment gérez-vous les retraitements comptables ? »** On garde toutes les versions de chaque chiffre avec leur date de dépôt, et on répond à « que savait-on le jour t » avec la version la plus récente *disponible à t*. Exemple : le bénéfice 2008 d'Apple vaut 4,83 Md$ jusqu'au 25/01/2010, puis 6,12 Md$.
11. **« Que faites-vous quand une entreprise change de structure juridique (Google → Alphabet) ? »** Une table de successions sourcée découpe la période au formulaire 8-K12B. Pour une date donnée, on cherche dans l'union des dépôts du prédécesseur et du successeur, tous publics à leur date.
12. **« Comment prouvez-vous l'absence de fuite d'information ? »** Par un test de troncature : on recalcule les features à la date t après avoir supprimé toutes les données postérieures à t, et on vérifie qu'elles sont identiques. Sur 8 dates tirées au hasard : 0 différence.
13. **« Votre cible est-elle biaisée ? »** Oui : les sociétés radiées n'ont pas de prix gratuits, donc on n'observe jamais de rendement de radiation (souvent très négatif). Nos résultats sont donc probablement optimistes ; on l'estime en comparant aux portefeuilles académiques construits sur l'univers complet.
14. **« Comment validez-vous un panel de données ? »** Par des contrôles locaux (pas de futur dans les features, cohérence quotidien/mensuel, sauts de prix expliqués par le volume) et un contrôle global : le rendement pondéré de nos actions doit suivre le marché calculé indépendamment par CRSP (corrélation 0,991). C'est ce contrôle global qui a trouvé une erreur d'un facteur un million sur le nombre d'actions de Sempra.
15. **« Comment évitez-vous de tromper vos propres backtests ? »** Pré-inscription des attentes avant tout calcul, registre des essais en ajout seul, et Sharpe dégonflé par le nombre d'essais. Notre meilleur signal (rentabilité, Sharpe 0,7) n'a qu'un Sharpe dégonflé de 0,74 : prometteur, pas prouvé.
16. **« Quels facteurs fonctionnent encore sur les grandes capitalisations américaines ? »** Sur 2011-2025 dans le S&P 500, seule la rentabilité donne un signal net de coûts (IC t = 2,9, alpha 5 %/an). La value, le momentum, la taille et la faible volatilité sont nuls ou négatifs ; le reversal est détruit par les coûts.
17. **« Le machine learning améliore-t-il vos prédictions ? »** Non, sur ce problème : ridge et LightGBM en walk-forward n'ont pas d'IC significatif et perdent de l'argent après coûts (rotation ≈ 2 par mois), alors que le signal de rentabilité seul tient. Avec 400 actions par mois et un IC de l'ordre de 0,01, la sélection d'hyperparamètres est du bruit et la combinaison dilue le seul signal utile.
18. **« Comment évitez-vous les fuites dans une validation croisée temporelle ? »** Walk-forward à fenêtre croissante, embargo d'un mois entre la fin de l'entraînement et la date où la dernière cible est connue, et purge de 2 mois entre apprentissage et validation interne (la cible d'un mois est la feature reversal du mois suivant).
19. **« À quoi sert un optimiseur de portefeuille si le signal est faible ? »** À ne pas perdre d'argent : sur nos 11 signaux, la pénalité de rotation divise les échanges par 5 à 10 et ramène les stratégies perdantes à zéro (+0,20 de Sharpe net en moyenne). Elle ne crée pas d'alpha, et coûte même un peu sur le seul bon signal, déjà lent.
20. **« Votre modèle de risque est-il bien calibré ? »** On le mesure par la statistique de biais (écart-type des rendements divisés par la volatilité prévue). Elle vaut 1 à 1,5 : le risque est sous-estimé, surtout pour les portefeuilles optimisés, qui se concentrent là où le modèle se trompe (malédiction de l'optimiseur). Une covariance Ledoit-Wolf est mieux calibrée sur nos portefeuilles par déciles.
21. **« HAR ou GARCH pour prévoir la volatilité ? »** Sur 548 actions du S&P 500 (2013-2025), HAR gagne en moyenne à 5 et 22 jours (Diebold-Mariano significatif), mais GJR-GARCH est légèrement meilleur dans le cas médian. La différence vient de rares échecs catastrophiques de GARCH (cours figés, petites capitalisations) : l'atout de HAR, c'est la robustesse.
22. **« Comment évalue-t-on une prévision de volatilité alors que la vraie volatilité est inobservable ? »** Avec une perte robuste au bruit de la mesure (QLIKE ou MSE, Patton 2011). La QLIKE est relative et peu sensible aux extrêmes ; la MSE est dominée par quelques journées (le 1 % des pires observations fait plus de 70 % de la MSE).
23. **« Une erreur que vous avez faite ? »** La correction de Jensen dans un HAR en logarithmes : elle suppose des erreurs normales, alors qu'à 1 jour le log d'un rendement au carré suit une loi log-χ² ; elle surestime alors la variance d'un facteur 3. Corrigée par l'estimateur de Duan, en amendement daté, sans effacer le résultat pré-inscrit.
24. **« Le deep learning marche-t-il en finance ? »** Pas pour prédire les rendements des grandes capitalisations (phase 2), mais oui pour la volatilité : un LSTM bat HAR de 5 à 15 % en QLIKE, significativement. Et une part importante de ce gain vient de l'information (l'amplitude intrajournalière) plutôt que du modèle ; la vraie valeur ajoutée des réseaux séquentiels apparaît à 22 jours.
25. **« Comment savez-vous que votre modèle complexe apporte quelque chose ? »** En donnant au modèle simple la même information. Un HAR linéaire avec les variables Garman-Klass récupère l'essentiel du gain à 1 jour ; seuls les réseaux séquentiels gardent un gain net à 22 jours (+7 à +9 %).
26. **« Une meilleure prévision de volatilité améliore-t-elle la gestion du risque d'un portefeuille ? »** Pas forcément. Injecter les prévisions du LSTM dans le risque propre du modèle factoriel a dégradé la calibration des portefeuilles optimisés : dans un portefeuille diversifié, c'est le risque commun (les facteurs) qui domine, et l'optimiseur exploite les fluctuations des prévisions.
27. **« Comment garantissez-vous la reproductibilité ? »** Graines, configs, données brutes en écriture unique… et des contrôles d'égalité exacte entre exécutions. L'un d'eux a révélé qu'un `set` Python, parcouru dans un ordre qui change à chaque lancement, rendait l'optimisation non reproductible à 10⁻⁵ près. Correction : trier.
28. **« Avez-vous essayé le deep learning sur les rendements ? »** Oui : un MLP et une attention entre actions, en ensembles de 5 graines, walk-forward pré-inscrit. IC négatifs et non significatifs, perte de validation proche de celle d'une constante. Avec 8 variables et ~400 actions, le signal est trop faible ; sur la volatilité, persistante, le même type de modèle marche.
29. **« Comment savez-vous qu'un écart de Sharpe est réel ? »** Bootstrap par blocs de 12 mois, apparié (mêmes mois pour les deux stratégies). Limites : une dizaine de blocs indépendants sur 155 mois, et pas de correction du nombre de comparaisons.
30. **« Avez-vous utilisé des LLM ? Comment évitez-vous qu'ils connaissent le futur ? »** Un petit transformer de phrases sert seulement à mesurer si deux rapports annuels successifs se ressemblent, sans aucun jugement sur l'entreprise. Un témoin sans modèle (comptage de mots) l'accompagne, et la conclusion porte sur la période postérieure à la publication du modèle (août 2021), avec le hash des poids vérifié.
31. **« Le texte des 10-K prédit-il les rendements ? »** Pas au-delà des 8 facteurs classiques sur le S&P 500 de 2013 à 2025 : coefficient Fama-MacBeth avec t = 0,9 (mots) et −0,5 (embeddings). Sur les 51 mois postérieurs au modèle, c'est inconclusif : la puissance ne permettait de détecter qu'un IC supérieur à ≈ 0,025.
32. **« Qu'est-ce qu'une régression de Fama-MacBeth ? »** Une régression transversale par mois (rendements des actions sur leurs caractéristiques), puis la moyenne des coefficients dans le temps, avec un t robuste à l'autocorrélation. Elle mesure l'effet propre d'une variable, les autres étant données.
33. **« Votre meilleure stratégie est-elle significative ? »** Non. La rentabilité opérationnelle a un Sharpe net de 0,64, mais son Sharpe dégonflé tombe à 0,43 quand on compte les 89 essais faits sur les mêmes données. Je publie ce chiffre plutôt que le 0,74 calculé avec 16 essais, au moment où le signal a été trouvé.
34. **« Comment prouvez-vous que vos résultats sont reproductibles ? »** Une commande relance chaque phase dans un dossier séparé, avec son propre registre pour ne pas gonfler le nombre d'essais, et compare chaque fichier de sortie : les phases relancées sont identiques au bit près. Les chiffres du rapport sont générés depuis les résultats, jamais recopiés.
35. **« Qu'est-ce qui ne marche pas dans votre projet ? »** Le biais de survie n'est pas quantifiable avec des données gratuites (il faudrait CRSP) ; la rentabilité, seul signal qui survit, a une définition qui diffère de celle de French (corrélation 0,37) ; l'extraction des sections des 10-K est imparfaite ; les coûts ignorent l'impact de marché.

---

## Glossaire

**Accruals** — Part du bénéfice comptable qui n'est pas encore encaissée en trésorerie.
**Ajustement (des prix)** — Correction rétroactive de l'historique pour les splits (et dividendes pour `adjclose`). Utile pour les rendements, faux pour les niveaux de prix d'époque.
**accn** — *Accession number* : identifiant unique d'un dépôt SEC.
**Alpha** — Rendement inexpliqué par les facteurs de risque connus : la « vraie » valeur ajoutée.
**Anomalie** — Régularité de rendement que les modèles financiers classiques n'expliquent pas (momentum, value…).
**API** — Interface web qui renvoie des données à un programme.
**ASC 606** — Norme comptable américaine sur la reconnaissance du chiffre d'affaires, en vigueur depuis 2018.
**Atomique (écriture)** — Opération qui se fait entièrement ou pas du tout, jamais à moitié.
**Backoff exponentiel** — Attendre de plus en plus longtemps entre deux tentatives (1, 2, 4, 8 s…).
**Backtest** — Simulation d'une stratégie sur des données passées.
**Biais de survie** — Erreur qui vient de n'étudier que ce qui existe encore aujourd'hui.
**Book-to-market** — Valeur comptable des fonds propres divisée par la capitalisation boursière.
**Boosting** — Méthode qui enchaîne de nombreux petits modèles, chacun corrigeant les erreurs des précédents (LightGBM).
**Biais (statistique de, risque)** — Écart-type des rendements réalisés divisés par la volatilité prévue ; 1 = modèle bien calibré, > 1 = risque sous-estimé.
**Bootstrap par blocs** — Estimer l'incertitude en rééchantillonnant des morceaux consécutifs de l'historique.
**Branche (git)** — Ligne de développement parallèle.
**Cache** — Copie locale d'une donnée pour ne pas la retélécharger.
**Capitalisation** — Prix de l'action × nombre d'actions.
**CIK** — *Central Index Key* : identifiant permanent d'une entreprise à la SEC.
**Composer (des rendements)** — Enchaîner des rendements en les multipliant : (1 + r₁)(1 + r₂)… − 1. Les gains se réinvestissent, d'où le produit et non la somme.
**Corrélation** — Mesure (de −1 à 1) de la tendance de deux séries à bouger ensemble.
**Comparatif** — Chiffre d'une année passée repris dans un rapport plus récent, pour comparaison.
**Cible (target)** — Ce que le modèle cherche à prédire ; ici, le rendement du mois suivant.
**Arrêt précoce (early stopping)** — Arrêter l'entraînement quand l'erreur de validation cesse de baisser, pour limiter le surapprentissage.
**Attention (mécanisme d')** — Chaque élément d'une séquence pondère l'importance de tous les autres (cœur du transformer).
**Attention transversale** — Attention appliquée entre les actions d'une même date.
**Autofinancé** — Portefeuille dont les ventes à découvert financent les achats (coût net nul à la mise en place).
**Clustering de volatilité** — Les périodes agitées se suivent, les périodes calmes aussi.
**Commit (figer un)** — Télécharger une source à une version précise (identifiée par son SHA) pour garantir la reproductibilité.
**Capitaux propres (book equity)** — Actif − dettes : ce qui revient aux actionnaires selon les comptes.
**Commit** — Version enregistrée du code dans git, avec un message.
**Cross-section (coupe transversale)** — Toutes les actions à une même date.
**Dataclass** — Classe Python qui sert à ranger des champs nommés.
**Diebold-Mariano (test de)** — Teste si deux prévisions ont la même perte moyenne.
**Duan (correction de, smearing)** — Retour d'une prévision en log vers le niveau, par la moyenne empirique de exp(résidus).
**Deflated Sharpe ratio** — Sharpe corrigé du nombre de stratégies essayées.
**Dépendance** — Bibliothèque externe dont le code a besoin.
**EDGAR** — Base publique des dépôts de la SEC.
**Date de formation** — Moment où l'on construit le portefeuille (dernière séance du mois) ; les features n'utilisent que l'information connue à cet instant.
**Détachement (ex-date)** — Jour où l'action cote sans le droit au dividende : son cours baisse d'environ le montant versé.
**Embedding** — Liste de nombres qui résume le sens d'un texte ; deux textes de sens proche ont des embeddings proches.
**ETF** — Fonds coté en bourse qui réplique un indice (SPY réplique le S&P 500).
**Étiquette de repli** — Étiquette XBRL utilisée quand l'étiquette préférée est absente.
**Exercice (fiscal)** — Période comptable de 12 mois (ou 52/53 semaines) ; ne coïncide pas toujours avec l'année civile.
**Dropout** — Éteindre au hasard des neurones pendant l'apprentissage, contre le surapprentissage.
**Ensemble (de graines)** — Moyenne de réseaux identiques initialisés différemment.
**Époque** — Passage complet sur les données d'entraînement.
**Embargo** — Période laissée vide entre entraînement et test pour éviter les fuites.
**Environnement virtuel** — Installation Python isolée propre à un projet.
**Facteur** — Caractéristique commune qui explique une partie des rendements (taille, value, momentum…).
**Fama-MacBeth (régression)** — Une régression transversale par mois, puis moyenne des coefficients dans le temps : effet propre d'une variable, les autres étant données.
**GARCH** — Modèle où la variance de demain dépend du choc et de la variance d'aujourd'hui (GJR : en plus, un terme activé après une baisse).
**Fama-French** — Modèle de référence qui explique les rendements par quelques facteurs (marché, taille, value, profitabilité, investissement).
**Feature** — Variable d'entrée d'un modèle.
**`filed`** — Date de dépôt d'un document à la SEC = date de disponibilité publique.
**GARCH** — Modèle économétrique de la volatilité, qui dépend des chocs et de la volatilité passés.
**Format long / large** — Long : une ligne par observation (date, ticker). Large : une ligne par date, plusieurs valeurs par ligne.
**Holding (réorganisation en)** — Création d'une nouvelle société mère qui détient l'ancienne (Google → Alphabet). Même entreprise économique, nouveau CIK.
**Gré à gré (OTC)** — Marché hors des grandes bourses, peu réglementé et souvent très peu liquide.
**Décile** — Un des 10 groupes de taille égale obtenus en triant les actions.
**Deflated Sharpe ratio (Sharpe dégonflé)** — Probabilité que le vrai Sharpe soit positif, compte tenu du nombre d'essais et de la forme de la distribution.
**Hyperparamètre** — Réglage d'un modèle fixé avant l'apprentissage (pénalité, nombre d'arbres), choisi par validation.
**Grinold (règle de)** — Rendement attendu = IC × volatilité × score du signal.
**Garman-Klass** — Estimation de la variance du jour à partir de l'ouverture, du plus haut, du plus bas et de la clôture.
**Hachage aléatoire (Python)** — Python mélange l'ordre interne des ensembles (`set`) de chaînes à chaque lancement ; un code qui parcourt un `set` n'est donc pas reproductible.
**HAR** — Régression de la variance future sur la variance passée du jour, de la semaine et du mois.
**Hash (sha256)** — Empreinte numérique unique d'un fichier.
**Garde-fou (test de régression)** — Test qui vérifie une propriété déjà garantie, pour détecter une erreur introduite plus tard.
**Heuristique** — Règle pratique choisie d'après l'observation, sans garantie théorique ; à documenter comme telle.
**HAR** — Modèle de volatilité qui combine les volatilités passées sur 1 jour, 1 semaine et 1 mois.
**Header HTTP** — Information jointe à une requête web.
**IC (Information Coefficient)** — Corrélation de rang entre prédictions et rendements réalisés.
**Intégration continue (CI)** — Robot qui installe le projet et lance les tests sur une machine neuve à chaque envoi de code.
**Intervalle de confiance** — Plage de valeurs compatibles avec les données ; s'il contient 0, l'effet n'est pas établi.
**Item 1A / Item 7** — Sections du 10-K : facteurs de risque, et analyse des résultats par la direction (MD&A).
**JSON** — Format texte de données structurées.
**Intervalle semi-ouvert [a, b)** — Contient a, exclut b. Deux intervalles consécutifs ne se chevauchent jamais.
**LaTeX** — Langage de mise en page des articles scientifiques, compilé en PDF.
**Lazy Prices** — Anomalie (Cohen, Malloy, Nguyen, 2020) : les entreprises qui modifient beaucoup leur rapport annuel ont ensuite de moins bons rendements.
**Levier brut** — Somme des positions en valeur absolue rapportée au capital (2 pour un long-short ±1).
**Levier (effet de)** — Une baisse du prix augmente la volatilité future plus qu'une hausse.
**Licence MIT** — Licence libre qui autorise tout usage du code, en gardant la mention de l'auteur.
**LSTM** — Réseau récurrent qui lit une séquence pas à pas en mettant à jour une mémoire interne.
**Linter** — Outil qui analyse le code pour trouver erreurs et problèmes de style.
**Long-short** — Acheter les meilleures actions et vendre à découvert les pires.
**Look-ahead bias** — Utiliser une information qui n'était pas encore disponible.
**Malédiction de l'optimiseur** — Un optimiseur se concentre là où les estimations sont le plus fausses, et sous-estime donc son propre risque.
**Modèle factoriel de risque** — Covariance des actions expliquée par quelques facteurs communs plus un risque propre (Σ = B F Bᵀ + D).
**Mémoire longue** — Autocorrélation qui décroît très lentement (en loi de puissance) avec le retard.
**MLP** — Réseau de neurones à couches successives (perceptron multicouche).
**Merge** — Intégrer une branche dans une autre.
**Mock** — Imitation d'un service externe dans un test.
**Momentum 12-1** — Rendement des 12 derniers mois en excluant le dernier.
**Multiple testing** — Plus on teste d'hypothèses, plus on trouve de faux positifs.
**Neutre au marché** — Portefeuille dont le rendement ne dépend pas de la direction du marché (bêta ≈ 0).
**Newey-West (t de)** — t de Student corrigé de l'autocorrélation et de l'hétéroscédasticité des observations.
**Non-linéarité / interaction** — Effet d'une variable qui dépend de son niveau ou d'une autre variable.
**Optimisation convexe** — Problème d'optimisation dont l'optimum global peut être trouvé exactement et rapidement.
**OpenMP** — Bibliothèque de calcul parallèle ; deux versions dans un même programme peuvent se bloquer.
**OHLC** — *Open, High, Low, Close* : prix d'ouverture, plus haut, plus bas et clôture.
**Paquet (Python)** — Dossier de code importable.
**Panel** — Tableau dates × actions : une ligne par (date, action).
**Parquet** — Format de fichier en colonnes, compact et rapide pour les tableaux.
**Point de base (pb)** — 0,01 %.
**Point-in-time** — Reconstruction de l'information telle qu'elle était connue à chaque date.
**Pousser (push)** — Envoyer ses commits vers le dépôt distant (GitHub).
**QLIKE** — Fonction de perte pour évaluer les prévisions de volatilité, robuste au bruit.
**Rate limiter** — Mécanisme qui plafonne le nombre de requêtes par unité de temps.
**Reproductibilité bit à bit** — Une relance produit exactement les mêmes fichiers, sans le moindre écart numérique.
**Retry** — Nouvelle tentative après un échec.
**Pré-inscription** — Écrire ses attentes et son protocole avant de calculer les résultats.
**Purge** — Écart laissé entre apprentissage et validation pour qu'aucune cible ne recoupe une feature.
**QLIKE** — Perte relative pour évaluer une prévision de variance : RV/F − log(RV/F) − 1.
**Risque commun / propre** — Partie de la volatilité d'une action expliquée par les facteurs (commune à toutes) / qui lui est propre ; la seconde se diversifie dans un portefeuille.
**Rachat d'actions (buyback)** — L'entreprise rachète ses propres actions, ce qui réduit ses capitaux propres.
**Rang cross-sectionnel** — Position d'une action parmi toutes celles de la même date, ramenée entre 0 et 1.
**Registre des essais** — Liste en ajout seul de tout ce qui a été essayé, y compris les échecs.
**Ridge** — Régression linéaire avec pénalité L2 sur les coefficients.
**Refactoring** — Réorganiser le code sans changer son comportement, sous la protection des tests.
**Rendement de détention** — Rendement d'une action entre deux dates d'exécution du portefeuille.
**Rendement de radiation (delisting return)** — Rendement d'une action le mois où elle quitte la cote ; absent des données gratuites.
**Rendement total** — Variation de cours + dividendes reçus, rapportée au cours de la veille.
**ReLU** — Fonction d'un neurone : garde les valeurs positives, met les autres à zéro.
**Rendement en excès** — Rendement moins taux sans risque : la rémunération du risque pris.
**Reclassement** — Changement de présentation des comptes passés (activité abandonnée, nouvelle ventilation) sans erreur d'origine.
**Retraitement** — Modification après coup d'un chiffre déjà publié (correction d'erreur, changement de méthode, reclassement).
**Seed** — Point de départ du générateur aléatoire.
**Sharpe ratio** — Rendement moyen excédentaire divisé par la volatilité : le rendement par unité de risque.
**Similarité cosinus** — Cosinus de l'angle entre deux vecteurs : 1 s'ils pointent dans la même direction.
**Split** — Division d'une action en plusieurs (4:1 : une action à 500 $ devient quatre à 125 $). Neutre pour l'actionnaire.
**Stock / flux** — Stock : mesuré à une date (bilan). Flux : mesuré sur une période (compte de résultat).
**Shrinkage (Ledoit-Wolf)** — Technique qui « rapproche » une matrice de covariance estimée d'une cible simple pour la stabiliser.
**Snapshot** — Photo datée de l'état d'une base de données.
**Surapprentissage** — Modèle qui apprend le bruit des données d'entraînement.
**Taux sans risque (RF)** — Rendement d'un placement sans risque de défaut ; ici, un bon du Trésor américain à 1 mois.
**Test sur données** — Contrôle portant sur les données produites, et non sur le code (`pytest -m data`).
**Test unitaire** — Test d'une fonction sur de petites données construites à la main, dont on connaît la bonne réponse.
**Test de troncature** — Recalculer une feature après avoir supprimé toutes les données postérieures à sa date : si elle change, elle regarde le futur.
**Spearman (corrélation de)** — Corrélation calculée sur les rangs plutôt que sur les valeurs.
**tf (term frequency)** — Nombre d'occurrences de chaque mot dans un document.
**Token** — Morceau de mot, unité de base lue par un modèle de langage.
**Transformer** — Réseau fondé sur l'attention, utilisé dans les modèles de langage et ici sur des séries temporelles.
**Thread-safe** — Qui fonctionne correctement même avec plusieurs fils d'exécution en parallèle.
**Ticker** — Symbole boursier (AAPL). Il peut changer ou être réutilisé.
**Succession de CIK** — Même action, nouvelle entité juridique déclarante (Google Inc → Alphabet).
**Ticker réutilisé** — Ticker libéré par une société disparue puis attribué à une autre (S : Sprint → SentinelOne).
**Volume en dollars** — Cours × nombre d'actions échangées : l'argent qui change de mains en une journée.
**Tracking error** — Écart-type (annualisé) de la différence de rendement entre deux portefeuilles.
**Turnover** — Part du portefeuille renouvelée à chaque rééquilibrage.
**Univers** — Ensemble des titres éligibles à une date donnée.
**VIX** — Volatilité implicite à 30 jours du S&P 500, déduite des prix des options (« indice de la peur »).
**User-Agent** — Header qui identifie l'auteur d'une requête web.
**Vintage (version)** — Version d'une base de données révisée dans le temps (ici, la version CRSP des facteurs).
**Validation (interne)** — Sous-période de la fenêtre d'entraînement servant à choisir les hyperparamètres, sans toucher au test.
**Variance réalisée** — Moyenne des rendements au carré sur une période ; mesure (bruitée) de la variance.
**Volatilité** — Ampleur des variations de prix (écart-type des rendements).
**Walk-forward** — Validation où l'on entraîne sur le passé et teste sur la période suivante, en avançant dans le temps.
**Weight decay** — Pénalité sur la taille des poids d'un réseau (équivalent de ridge).
**Winsorisation** — Ramener les valeurs extrêmes à un seuil (par exemple le 1er et le 99e percentile) pour limiter leur influence.
**XBRL** — Format où chaque chiffre d'un rapport financier est étiqueté pour les machines.
**YAML** — Format texte lisible pour les fichiers de configuration.
