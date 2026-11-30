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
8. [Les commandes à connaître](#8-les-commandes-à-connaître)
9. [Questions d'entretien que tu dois savoir traiter](#9-questions-dentretien-que-tu-dois-savoir-traiter)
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

On en est à la **phase 1, étapes 1, 2, 3 et 5 faites** sur 10 (les étapes 3 et 5 ont été fusionnées).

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

## 8. Les commandes à connaître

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
Essayer le client à la main :
```bash
python -c "from qcs.data.sec_client import SecClient; c = SecClient.from_env(); print(list(c.companyfacts(320193)['facts']['us-gaap'])[:10])"
```

---

## 9. Questions d'entretien que tu dois savoir traiter

1. **« Comment évitez-vous le look-ahead bias sur les fondamentaux ? »** On date chaque valeur par sa date de dépôt (`filed`) et non par sa fin de période, et on garde la première version publiée, pas la version révisée.
2. **« Votre univers a-t-il un biais de survie ? »** Oui, en partie : composition historique du S&P 500, mais prix manquants pour certaines sociétés retirées. On le mesure par année dans `docs/biais.md` et on teste la sensibilité des résultats.
3. **« Pourquoi pas un simple train/test split ? »** Les données financières sont temporelles : mélanger passé et futur fait fuir de l'information. On utilise un walk-forward avec embargo.
4. **« Comment garantissez-vous la reproductibilité ? »** Seeds fixées, config YAML, données brutes en écriture unique, snapshots SEC datés avec hash, tests automatiques.
5. **« Pourquoi la volatilité est-elle plus prévisible que les rendements ? »** Elle est persistante (*volatility clustering*). Les rendements, eux, sont proches d'un bruit, car tout signal évident est vite arbitré par le marché.

---

## Glossaire

**Accruals** — Part du bénéfice comptable qui n'est pas encore encaissée en trésorerie.
**accn** — *Accession number* : identifiant unique d'un dépôt SEC.
**Alpha** — Rendement inexpliqué par les facteurs de risque connus : la « vraie » valeur ajoutée.
**Anomalie** — Régularité de rendement que les modèles financiers classiques n'expliquent pas (momentum, value…).
**API** — Interface web qui renvoie des données à un programme.
**Atomique (écriture)** — Opération qui se fait entièrement ou pas du tout, jamais à moitié.
**Backoff exponentiel** — Attendre de plus en plus longtemps entre deux tentatives (1, 2, 4, 8 s…).
**Backtest** — Simulation d'une stratégie sur des données passées.
**Biais de survie** — Erreur qui vient de n'étudier que ce qui existe encore aujourd'hui.
**Book-to-market** — Valeur comptable des fonds propres divisée par la capitalisation boursière.
**Branche (git)** — Ligne de développement parallèle.
**Cache** — Copie locale d'une donnée pour ne pas la retélécharger.
**Capitalisation** — Prix de l'action × nombre d'actions.
**CIK** — *Central Index Key* : identifiant permanent d'une entreprise à la SEC.
**Commit (figer un)** — Télécharger une source à une version précise (identifiée par son SHA) pour garantir la reproductibilité.
**Commit** — Version enregistrée du code dans git, avec un message.
**Cross-section (coupe transversale)** — Toutes les actions à une même date.
**Dataclass** — Classe Python qui sert à ranger des champs nommés.
**Deflated Sharpe ratio** — Sharpe corrigé du nombre de stratégies essayées.
**Dépendance** — Bibliothèque externe dont le code a besoin.
**EDGAR** — Base publique des dépôts de la SEC.
**Embargo** — Période laissée vide entre entraînement et test pour éviter les fuites.
**Environnement virtuel** — Installation Python isolée propre à un projet.
**Facteur** — Caractéristique commune qui explique une partie des rendements (taille, value, momentum…).
**Fama-French** — Modèle de référence qui explique les rendements par quelques facteurs (marché, taille, value, profitabilité, investissement).
**Feature** — Variable d'entrée d'un modèle.
**`filed`** — Date de dépôt d'un document à la SEC = date de disponibilité publique.
**GARCH** — Modèle économétrique de la volatilité, qui dépend des chocs et de la volatilité passés.
**Format long / large** — Long : une ligne par observation (date, ticker). Large : une ligne par date, plusieurs valeurs par ligne.
**Holding (réorganisation en)** — Création d'une nouvelle société mère qui détient l'ancienne (Google → Alphabet). Même entreprise économique, nouveau CIK.
**Hash (sha256)** — Empreinte numérique unique d'un fichier.
**HAR** — Modèle de volatilité qui combine les volatilités passées sur 1 jour, 1 semaine et 1 mois.
**Header HTTP** — Information jointe à une requête web.
**IC (Information Coefficient)** — Corrélation de rang entre prédictions et rendements réalisés.
**JSON** — Format texte de données structurées.
**Intervalle semi-ouvert [a, b)** — Contient a, exclut b. Deux intervalles consécutifs ne se chevauchent jamais.
**Linter** — Outil qui analyse le code pour trouver erreurs et problèmes de style.
**Long-short** — Acheter les meilleures actions et vendre à découvert les pires.
**Look-ahead bias** — Utiliser une information qui n'était pas encore disponible.
**Merge** — Intégrer une branche dans une autre.
**Mock** — Imitation d'un service externe dans un test.
**Momentum 12-1** — Rendement des 12 derniers mois en excluant le dernier.
**Multiple testing** — Plus on teste d'hypothèses, plus on trouve de faux positifs.
**Neutre au marché** — Portefeuille dont le rendement ne dépend pas de la direction du marché (bêta ≈ 0).
**OHLC** — *Open, High, Low, Close* : prix d'ouverture, plus haut, plus bas et clôture.
**Paquet (Python)** — Dossier de code importable.
**Parquet** — Format de fichier en colonnes, compact et rapide pour les tableaux.
**Point de base (pb)** — 0,01 %.
**Point-in-time** — Reconstruction de l'information telle qu'elle était connue à chaque date.
**Pousser (push)** — Envoyer ses commits vers le dépôt distant (GitHub).
**QLIKE** — Fonction de perte pour évaluer les prévisions de volatilité, robuste au bruit.
**Rate limiter** — Mécanisme qui plafonne le nombre de requêtes par unité de temps.
**Retry** — Nouvelle tentative après un échec.
**Seed** — Point de départ du générateur aléatoire.
**Sharpe ratio** — Rendement moyen excédentaire divisé par la volatilité : le rendement par unité de risque.
**Shrinkage (Ledoit-Wolf)** — Technique qui « rapproche » une matrice de covariance estimée d'une cible simple pour la stabiliser.
**Snapshot** — Photo datée de l'état d'une base de données.
**Surapprentissage** — Modèle qui apprend le bruit des données d'entraînement.
**Test (unitaire)** — Fonction qui vérifie automatiquement un comportement du code.
**Thread-safe** — Qui fonctionne correctement même avec plusieurs fils d'exécution en parallèle.
**Ticker** — Symbole boursier (AAPL). Il peut changer ou être réutilisé.
**Ticker réutilisé** — Ticker libéré par une société disparue puis attribué à une autre (S : Sprint → SentinelOne).
**Turnover** — Part du portefeuille renouvelée à chaque rééquilibrage.
**Univers** — Ensemble des titres éligibles à une date donnée.
**User-Agent** — Header qui identifie l'auteur d'une requête web.
**Volatilité** — Ampleur des variations de prix (écart-type des rendements).
**Walk-forward** — Validation où l'on entraîne sur le passé et teste sur la période suivante, en avançant dans le temps.
**XBRL** — Format où chaque chiffre d'un rapport financier est étiqueté pour les machines.
**YAML** — Format texte lisible pour les fichiers de configuration.
