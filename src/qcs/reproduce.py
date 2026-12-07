"""Toutes les phases en une commande, et vérification de la reproductibilité.

Usage :
    python -m qcs.reproduce --list                  # les étapes et leur durée
    python -m qcs.reproduce                         # tout (≈ 8 h ; données en cache)
    python -m qcs.reproduce --only 2a 2b            # quelques étapes
    python -m qcs.reproduce --official ...          # écrit dans results/ (déconseillé)

Par défaut, les résultats sont écrits dans results_repro/, avec leur propre registre
d'essais : relancer une phase ne doit pas ajouter d'essais au registre officiel (le
nombre d'essais entre dans le Sharpe dégonflé). Chaque étape est ensuite comparée,
fichier par fichier, à results/. Une étape lit les sorties des étapes précédentes dans
le même dossier : lancer une étape seule suppose que ses prédécesseurs y sont déjà.

Chaque étape tourne dans son propre processus (LightGBM et PyTorch ne doivent jamais
partager un processus : conflit OpenMP).
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qcs.config import PROJECT_ROOT

log = logging.getLogger(__name__)

OFFICIAL = PROJECT_ROOT / "results"
REPRO = PROJECT_ROOT / "results_repro"

# (clé, description, modules et arguments, durée indicative, dossier de résultats)
STEPS = [
    ("1", "Données et panels (phase 1)", [["qcs.pipeline"]], "1 h 30, puis 35 min", None),
    ("2a", "Signaux un par un", [["qcs.backtest.run_single_factors", "--tag", "v1"],
                                 ["qcs.backtest.compare_french"]], "1 min", "phase2a"),
    ("2b", "Modèles en walk-forward", [["qcs.models.run_models", "--tag", "v1"]], "1 min",
     "phase2b"),
    ("2c", "Portefeuilles optimisés", [["qcs.portfolio.run_optimized", "--tag", "v1"]],
     "1 h", "phase2c"),
    ("3a", "Volatilité : benchmarks", [["qcs.volatility.run_benchmarks"]], "1 h", "phase3a"),
    ("3b", "Volatilité : modèles appris", [["qcs.volatility.run_learners"],
                                           ["qcs.volatility.har_gk_posthoc"]], "2 h 30",
     "phase3b"),
    ("3c", "Volatilité dans le modèle de risque", [["qcs.portfolio.run_vol_risk", "--tag",
                                                    "v1"]], "1 h", "phase3c"),
    ("4", "Deep learning sur les rendements", [["qcs.models.run_deep", "--tag", "v1"]],
     "10 min", "phase4"),
    ("5", "Texte des 10-K", [["qcs.text.filings"],
                             ["qcs.text.signals", "--stage", "parse"],
                             ["qcs.text.signals", "--stage", "lexical"],
                             ["qcs.text.signals", "--stage", "embed"],
                             ["qcs.text.run_text", "--tag", "v1"]], "2 h 30", "phase5"),
    ("6", "Figures et tableaux du rapport", [["qcs.report.build"]], "1 min", None),
]  # fmt: skip


def compare(a: Path, b: Path) -> list[dict]:
    """Écart maximal entre deux dossiers de résultats, fichier par fichier."""
    rows = []
    for f in sorted(a.glob("*")):
        g = b / f.name
        if f.suffix not in {".csv", ".parquet"}:
            continue
        if not g.exists():
            rows.append({"file": f.name, "status": "absent", "max_abs_diff": np.nan})
            continue
        read = pd.read_csv if f.suffix == ".csv" else pd.read_parquet
        x, y = read(f), read(g)
        if x.shape != y.shape or list(x.columns) != list(y.columns):
            rows.append({"file": f.name, "status": "forme différente", "max_abs_diff": np.nan})
            continue
        num = x.select_dtypes("number").columns
        diff = float(np.nanmax(np.abs(x[num].to_numpy(float) - y[num].to_numpy(float)),
                               initial=0.0))  # fmt: skip
        same_text = x.drop(columns=num).astype(str).equals(y.drop(columns=num).astype(str))
        nan_same = x[num].isna().equals(y[num].isna())
        ok = same_text and nan_same and diff <= 1e-9
        rows.append({"file": f.name, "status": "identique" if ok else "différent",
                     "max_abs_diff": diff})  # fmt: skip
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", choices=[s[0] for s in STEPS])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--official", action="store_true",
                        help="écrire dans results/ (ajoute des essais au registre)")  # fmt: skip
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.list:
        for key, name, cmds, duration, _ in STEPS:
            print(f"{key:>3}  {name:<38} {duration:>20}  ({len(cmds)} commande(s))")
        return
    out = OFFICIAL if args.official else REPRO
    out.mkdir(exist_ok=True)
    env = {**os.environ, "QCS_RESULTS_DIR": str(out), "PYTHONHASHSEED": "0"}
    report = []
    for key, name, cmds, _, folder in STEPS:
        if args.only and key not in args.only:
            continue
        t0 = time.time()
        for cmd in cmds:
            log.info("[%s] %s : python -m %s", key, name, " ".join(cmd))
            subprocess.run([sys.executable, "-W", "ignore", "-m", *cmd], env=env, check=True)
        log.info("[%s] terminé en %.1f min", key, (time.time() - t0) / 60)
        if folder and out != OFFICIAL:
            for r in compare(OFFICIAL / folder, out / folder):
                report.append({"step": key, **r})
    if report:
        df = pd.DataFrame(report)
        df.to_csv(out / "comparison.csv", index=False)
        log.info("Comparaison avec results/ :\n%s", df.to_string(index=False))


if __name__ == "__main__":
    main()
