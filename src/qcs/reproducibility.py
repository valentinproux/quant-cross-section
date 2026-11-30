"""Fixation des graines aléatoires."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Fixe les graines de random et numpy (torch sera ajouté en phase 3).

    PYTHONHASHSEED n'agit que sur les sous-processus lancés après cet appel :
    pour le processus courant, il faut le définir avant de démarrer Python.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
