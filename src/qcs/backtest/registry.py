"""Registre des essais : protection contre le surapprentissage par itérations successives.

Chaque essai (un signal, un modèle, un jeu de paramètres) est **inscrit avant d'être
lancé**, puis son résultat est ajouté. Le fichier est en ajout seul (JSON Lines) : on
n'efface jamais un essai décevant. Le nombre total d'essais sert à calculer le Sharpe
dégonflé (deflated Sharpe ratio) : plus on a essayé de choses, plus le meilleur Sharpe
doit être élevé pour être crédible.

Format : une ligne JSON par événement, {"event": "register" | "result", "trial_id", ...}.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd


class Registry:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), **record}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [
            json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line
        ]

    def register(
        self, trial_id: str, family: str, description: str, params: dict[str, Any]
    ) -> None:
        """Inscrit un essai avant de le lancer. Un identifiant ne peut être inscrit qu'une fois."""
        if any(e["trial_id"] == trial_id and e["event"] == "register" for e in self.events()):
            raise ValueError(f"Essai déjà inscrit : {trial_id}")
        self._append(
            {"event": "register", "trial_id": trial_id, "family": family,
             "description": description, "params": params}
        )  # fmt: skip

    def record_result(self, trial_id: str, metrics: dict[str, Any]) -> None:
        """Ajoute le résultat d'un essai inscrit."""
        if not any(e["trial_id"] == trial_id and e["event"] == "register" for e in self.events()):
            raise ValueError(f"Résultat d'un essai non inscrit : {trial_id}")
        self._append({"event": "result", "trial_id": trial_id, "metrics": metrics})

    def n_trials(self) -> int:
        return sum(e["event"] == "register" for e in self.events())

    def results(self) -> pd.DataFrame:
        """Dernier résultat de chaque essai, avec sa famille et sa description."""
        ev = self.events()
        reg = {e["trial_id"]: e for e in ev if e["event"] == "register"}
        rows = {}
        for e in ev:
            if e["event"] == "result":
                r = reg[e["trial_id"]]
                rows[e["trial_id"]] = {"trial_id": e["trial_id"], "family": r["family"],
                                       "description": r["description"], **e["metrics"]}  # fmt: skip
        return pd.DataFrame(list(rows.values()))
