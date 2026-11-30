"""Chargement de la configuration YAML dans des dataclasses immuables.

Pourquoi des dataclasses figées plutôt qu'un dict : une faute de frappe sur une clé
lève une erreur immédiate, et aucun module ne peut modifier la config en cours de run
(ce qui casserait la reproductibilité).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "base.yaml"


@dataclass(frozen=True)
class PeriodConfig:
    start: dt.date
    end: dt.date
    evaluation_start: dt.date

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"period.start ({self.start}) est après period.end ({self.end})")
        if not self.start <= self.evaluation_start <= self.end:
            raise ValueError("period.evaluation_start doit être dans [start, end]")


@dataclass(frozen=True)
class PathsConfig:
    raw: Path
    interim: Path
    processed: Path


@dataclass(frozen=True)
class SecConfig:
    max_requests_per_second: float
    timeout_seconds: float
    max_retries: int
    backoff_base_seconds: float

    def __post_init__(self) -> None:
        if not 0 < self.max_requests_per_second <= 10:
            raise ValueError("sec.max_requests_per_second doit être dans ]0, 10] (limite SEC)")


@dataclass(frozen=True)
class YahooConfig:
    max_requests_per_second: float
    timeout_seconds: float
    max_retries: int
    backoff_base_seconds: float
    history_start: dt.date

    def __post_init__(self) -> None:
        if not 0 < self.max_requests_per_second <= 2:
            raise ValueError(
                "yahoo.max_requests_per_second doit être dans ]0, 2] (API non officielle)"
            )


@dataclass(frozen=True)
class UniverseConfig:
    """Source de la composition historique du S&P 500, figée à un commit précis."""

    repo: str
    commit: str
    file: str

    def __post_init__(self) -> None:
        if len(self.commit) != 40:
            raise ValueError("universe.commit doit être un SHA git complet (40 caractères)")


@dataclass(frozen=True)
class Config:
    seed: int
    period: PeriodConfig
    paths: PathsConfig
    sec: SecConfig
    universe: UniverseConfig
    yahoo: YahooConfig


def _resolve(path: str, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (root / p).resolve()


def load_config(path: Path | str = DEFAULT_CONFIG, root: Path = PROJECT_ROOT) -> Config:
    """Charge un fichier YAML et renvoie une Config validée.

    Les chemins relatifs sont résolus par rapport à `root` (la racine du dépôt par défaut),
    pour que le résultat ne dépende pas du répertoire courant.
    """
    with open(path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    return Config(
        seed=int(raw["project"]["seed"]),
        period=PeriodConfig(**raw["period"]),
        paths=PathsConfig(**{k: _resolve(v, root) for k, v in raw["paths"].items()}),
        sec=SecConfig(**raw["sec"]),
        universe=UniverseConfig(**raw["universe"]),
        yahoo=YahooConfig(**raw["yahoo"]),
    )
