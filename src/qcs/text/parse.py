"""Nettoyage d'un 10-K et extraction des Items 1A et 7 (phase 5, protocole pré-inscrit)."""

from __future__ import annotations

import html
import re
from collections import Counter

import numpy as np

MIN_SECTION_WORDS = 500
CHUNK_WORDS = 200
SECTIONS = ("1a", "7")

_DROP = re.compile(r"(?is)<(script|style|ix:header)\b.*?</\1\s*>")
_COMMENT = re.compile(r"(?s)<!--.*?-->")
_TAG = re.compile(r"(?s)<[^>]*>")
_ITEM = re.compile(r"\bitem\s*(\d{1,2})\s*([abc])?\b")
_WORD = re.compile(r"[a-z]+")


def clean(raw: bytes) -> str:
    """Texte en minuscules, sans balises ni en-têtes iXBRL (nombres encore présents)."""
    t = raw.decode("utf-8", errors="replace")
    t = _TAG.sub(" ", _COMMENT.sub(" ", _DROP.sub(" ", t)))
    return re.sub(r"\s+", " ", html.unescape(t)).lower().strip()


def words(text: str) -> list[str]:
    """Mots alphabétiques : les nombres sont retirés."""
    return _WORD.findall(text)


def section(text: str, item: str) -> list[str] | None:
    """Mots de l'item : dernière occurrence du titre suivie d'au moins 500 mots avant le
    titre d'item suivant (différent). None si introuvable."""
    marks = [(m.start(), m.end(), m.group(1) + (m.group(2) or "")) for m in _ITEM.finditer(text)]
    found = None
    for k, (_, end, label) in enumerate(marks):
        if label != item:
            continue
        stop = next((s for s, _, lab in marks[k + 1 :] if lab != item), len(text))
        w = words(text[end:stop])
        if len(w) >= MIN_SECTION_WORDS:
            found = w
    return found


def parse(raw: bytes) -> dict:
    """Comptages de mots du document et mots des sections."""
    t = clean(raw)
    counts = Counter(words(t))
    return {
        "n_words": sum(counts.values()),
        "counts": dict(counts),
        "sections": {i: s for i in SECTIONS if (s := section(t, i)) is not None},
    }


def cosine_counts(a: dict[str, int], b: dict[str, int]) -> float:
    """Similarité cosinus de deux comptages de mots."""
    if not a or not b:
        return float("nan")
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na, nb = (np.sqrt(sum(v * v for v in x.values())) for x in (a, b))
    return float(dot / (na * nb))


def chunks(ws: list[str], size: int = CHUNK_WORDS, limit: int | None = None) -> list[str]:
    """Morceaux de `size` mots ; au plus `limit`, régulièrement espacés."""
    out = [" ".join(ws[k : k + size]) for k in range(0, len(ws), size)]
    if limit is not None and len(out) > limit:
        out = [out[i] for i in np.linspace(0, len(out) - 1, limit).round().astype(int)]
    return out
