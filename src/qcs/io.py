"""Écriture des données brutes en « write-once ».

Règle du projet : `data/raw` n'est jamais modifié. Plutôt que de compter sur la
discipline, on l'impose ici :
- l'écriture échoue si le fichier existe déjà ;
- elle est atomique (un fichier à moitié écrit après un crash ne peut pas passer
  pour une donnée valide) ;
- le fichier final est en lecture seule (chmod 444).
"""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


def write_once(path: Path, data: bytes) -> None:
    """Écrit `data` dans `path` sans jamais écraser un fichier existant.

    Lève FileExistsError si `path` existe déjà.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, READ_ONLY)
        # os.link échoue si la destination existe : création atomique et sans écrasement,
        # même si deux processus écrivent le même fichier en même temps.
        os.link(tmp_name, path)
    finally:
        os.unlink(tmp_name)
