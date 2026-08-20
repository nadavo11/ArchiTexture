from __future__ import annotations

from typing import Any

import numpy as np


class ClipTextMapper:
    """Map free-form phrases to calibrated prompt-bank words.

    Uses CLIP text embeddings when available, with TF-IDF fallback.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cuda") -> None:
        self.model_name = model_name
        self.device = device
        self.available = False
        self.backend = "tfidf"
        self._tokenizer: Any = None
        self._model: Any = None

        try:
            from transformers import CLIPTextModel, CLIPTokenizer
            import torch

            self._tokenizer = CLIPTokenizer.from_pretrained(model_name)
            self._model = CLIPTextModel.from_pretrained(model_name)
            self._model.to(device)
            self._model.eval()
            self.available = True
            self.backend = "clip_text"
            self._torch = torch
        except Exception:
            self.available = False
            self.backend = "tfidf"

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
        return a @ b.T

    def _encode_clip(self, texts: list[str]) -> np.ndarray:
        toks = self._tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        toks = {k: v.to(self.device) for k, v in toks.items()}
        with self._torch.no_grad():
            out = self._model(**toks)
        emb = out.pooler_output.detach().cpu().numpy().astype(np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
        return emb

    @staticmethod
    def _encode_tfidf(texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not texts:
            return np.zeros((0, 8), dtype=np.float32)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        x = vec.fit_transform(texts).toarray().astype(np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        return x

    def map_to_bank(self, phrases: list[str], bank_words: list[str]) -> list[tuple[str, str, float]]:
        """Return list of (phrase, mapped_bank_word, similarity)."""
        if not phrases or not bank_words:
            return []

        # lexical direct contains match first
        lexical_map: list[tuple[str, str, float]] = []
        unresolved: list[str] = []
        for p in phrases:
            p_low = p.lower()
            hit = None
            for w in bank_words:
                if w.lower() in p_low:
                    hit = w
                    break
            if hit is not None:
                lexical_map.append((p, hit, 1.0))
            else:
                unresolved.append(p)

        if not unresolved:
            return lexical_map

        ref_words = bank_words
        if self.available:
            p_emb = self._encode_clip(unresolved)
            w_emb = self._encode_clip(ref_words)
            sim = self._cosine(p_emb, w_emb)
        else:
            all_texts = unresolved + ref_words
            emb = self._encode_tfidf(all_texts)
            p_emb = emb[: len(unresolved)]
            w_emb = emb[len(unresolved) :]
            sim = self._cosine(p_emb, w_emb)

        mapped: list[tuple[str, str, float]] = []
        for i, phrase in enumerate(unresolved):
            j = int(np.argmax(sim[i]))
            mapped.append((phrase, ref_words[j], float(sim[i, j])))

        return lexical_map + mapped
