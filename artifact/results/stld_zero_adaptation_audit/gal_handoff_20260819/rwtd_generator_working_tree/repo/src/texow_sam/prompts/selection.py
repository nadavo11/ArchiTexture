from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from texow_sam.models.clip_helper import ClipTextMapper
from texow_sam.models.vlm_helper import TextureVLMHelper
from texow_sam.prompts.normalize import phrase_to_candidate_words
from texow_sam.utils.io import load_json


@dataclass
class SelectedPrompts:
    prompts: list[dict[str, Any]]
    explain: dict[str, Any]


def load_prompt_bank(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Prompt bank not found: {path}. Run calibration first.")
    payload = load_json(path)
    bank = payload.get("bank", [])
    if not bank:
        raise RuntimeError(f"Prompt bank is empty: {path}")
    return list(bank)


def select_global_topk(bank: list[dict[str, Any]], k: int) -> SelectedPrompts:
    sel = sorted(bank, key=lambda x: float(x.get("combined_score", 0.0)), reverse=True)[:k]
    return SelectedPrompts(prompts=sel, explain={"strategy": "bank_topk_global", "k": k})


def select_vlm_guided(
    image_rgb: np.ndarray,
    bank: list[dict[str, Any]],
    k: int,
    vlm: TextureVLMHelper,
    clip_mapper: ClipTextMapper,
) -> SelectedPrompts:
    phrases = vlm.describe_texture_phrases(image_rgb=image_rgb, topk=max(8, k + 2))
    normalized = [" ".join(phrase_to_candidate_words(p)) for p in phrases]
    normalized = [p for p in normalized if p]

    bank_words = [str(x["word"]) for x in bank]
    mapped = clip_mapper.map_to_bank(normalized, bank_words)

    # rank mapped words by similarity then bank calibration score
    word_to_best_sim: dict[str, float] = {}
    for _, w, s in mapped:
        word_to_best_sim[w] = max(word_to_best_sim.get(w, -1.0), float(s))

    ranked = sorted(
        bank,
        key=lambda x: (
            float(word_to_best_sim.get(str(x["word"]), -1.0)),
            float(x.get("combined_score", 0.0)),
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for b in ranked:
        w = str(b["word"])
        if w in seen:
            continue
        selected.append(b)
        seen.add(w)
        if len(selected) >= k:
            break

    if len(selected) < k:
        # backfill from global topk
        for b in sorted(bank, key=lambda x: float(x.get("combined_score", 0.0)), reverse=True):
            w = str(b["word"])
            if w in seen:
                continue
            selected.append(b)
            seen.add(w)
            if len(selected) >= k:
                break

    explain = {
        "strategy": "vlm_guided",
        "vlm_backend": vlm.backend,
        "clip_backend": clip_mapper.backend,
        "phrases_raw": phrases,
        "phrases_normalized": normalized,
        "mapped": [{"phrase": p, "word": w, "similarity": s} for (p, w, s) in mapped],
    }
    return SelectedPrompts(prompts=selected[:k], explain=explain)


def select_prompts_for_image(
    strategy: str,
    image_rgb: np.ndarray,
    bank: list[dict[str, Any]],
    k: int,
    use_vlm: bool = True,
) -> SelectedPrompts:
    if strategy == "bank_topk_global":
        return select_global_topk(bank=bank, k=k)

    if strategy == "vlm_guided":
        vlm = TextureVLMHelper()
        clip = ClipTextMapper()
        if not use_vlm:
            return select_global_topk(bank=bank, k=k)
        return select_vlm_guided(image_rgb=image_rgb, bank=bank, k=k, vlm=vlm, clip_mapper=clip)

    # default safe fallback
    return select_global_topk(bank=bank, k=k)
