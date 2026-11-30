# Inventaire des biais des données gratuites

Chaque biais est **mesuré**, pas seulement mentionné. Les chiffres seront remplis au fil de la phase 1.

| Biais | Source | Mesure prévue | Statut |
|---|---|---|---|
| Survie (prix manquants des titres sortis de la cote) | Yahoo / Stooq | Part de l'univers S&P 500 à date sans prix, par année | À mesurer (étape 10) |
| Composition de l'univers | Liste open source S&P 500 | Comparaison avec une seconde source, écarts par année | À mesurer (étape 5) |
| Révisions des fondamentaux | SEC XBRL | Part des valeurs modifiées par un dépôt ultérieur (10-K/A, retraitement) | À mesurer (étape 4) |
| Couverture XBRL | SEC XBRL | Part des entreprises sans tag clé, par année (attendue faible avant 2011) | À mesurer (étape 4) |
| Snapshot des API SEC | SEC | Date de téléchargement conservée dans le cache (`data/raw/sec/<date>/`) | En place (étape 2) |
