"""Embeddings locaux (all-MiniLM-L6-v2, poids d'origine du 2021-08-30).

PyTorch : ne pas importer LightGBM dans le même processus.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel

MAX_TOKENS = 256
BATCH = 128


class Embedder:
    def __init__(self, folder: Path, device: str | None = None) -> None:
        # weights_only : le fichier ne peut contenir que des tableaux, pas de code.
        state = torch.load(folder / "pytorch_model.bin", weights_only=True, map_location="cpu")
        model = BertModel(BertConfig.from_json_file(folder / "config.json"), add_pooling_layer=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in [*missing, *unexpected] if "position_ids" not in k]
        if bad:
            raise RuntimeError(f"Poids incompatibles : {bad}")
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding()

    @torch.no_grad()
    def encode(self, texts: list[str]) -> np.ndarray:
        """Moyenne des tokens, normalisée (le pooling du modèle d'origine)."""
        out = []
        for k in range(0, len(texts), BATCH):
            enc = self.tok.encode_batch(texts[k : k + BATCH])
            ids = torch.tensor([e.ids for e in enc], device=self.device)
            att = torch.tensor([e.attention_mask for e in enc], device=self.device)
            h = self.model(input_ids=ids, attention_mask=att).last_hidden_state
            m = att.unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v, dim=1).float().cpu().numpy())
        return np.concatenate(out)

    def section_vector(self, texts: list[str]) -> np.ndarray:
        v = self.encode(texts).mean(axis=0)
        return v / np.linalg.norm(v)
