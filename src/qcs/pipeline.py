"""Pipeline complet de la phase 1, en une commande.

Usage :
    python -m qcs.pipeline

Enchaîne, dans l'ordre de leurs dépendances :
    1. univers S&P 500 et table ticker → CIK      (qcs.data.build_identifiers)
    2. prix quotidiens Yahoo et contrôles          (qcs.data.build_prices)
    3. facteurs Fama-French                        (qcs.data.build_factors)
    4. fondamentaux SEC XBRL point-in-time         (qcs.data.build_fundamentals)
    5. panels quotidien et mensuel + troncature    (qcs.data.build_panels)
    6. contrôles de cohérence des panels           (qcs.data.check_panels)

Toutes les réponses brutes sont en cache (data/raw) : un second lancement ne
retélécharge rien. Durée du premier lancement : environ 1 h 30 (téléchargements limités
en débit) ; ensuite environ 35 min (calcul des panels).
"""

from __future__ import annotations

import logging
import time

from qcs.config import load_config
from qcs.data import (
    build_factors,
    build_fundamentals,
    build_identifiers,
    build_panels,
    build_prices,
    check_panels,
)
from qcs.reproducibility import set_global_seed

STEPS = [
    ("Univers et identifiants", build_identifiers.main),
    ("Prix quotidiens", build_prices.main),
    ("Facteurs Fama-French", build_factors.main),
    ("Fondamentaux XBRL", build_fundamentals.main),
    ("Panels", build_panels.main),
    ("Contrôles des panels", check_panels.main),
]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("qcs.pipeline")
    set_global_seed(load_config().seed)
    for i, (name, step) in enumerate(STEPS, 1):
        t0 = time.time()
        log.info("=== Étape %d/%d : %s ===", i, len(STEPS), name)
        step()
        log.info("=== %s : %.0f s ===", name, time.time() - t0)


if __name__ == "__main__":
    main()
