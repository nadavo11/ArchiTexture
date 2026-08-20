from __future__ import annotations

from dataclasses import dataclass


# Canonical DTD attributes (47)
DTD_TERMS = [
    "banded", "blotchy", "braided", "bubbly", "bumpy", "chequered", "cobwebbed",
    "cracked", "crosshatched", "crystalline", "dotted", "fibrous", "flecked",
    "freckled", "frilly", "gauzy", "grid", "grooved", "honeycombed", "interlaced",
    "knitted", "lacelike", "lined", "marbled", "matted", "meshed", "paisley",
    "perforated", "pitted", "pleated", "polka-dotted", "porous", "potholed",
    "scaly", "smeared", "spiralled", "sprinkled", "stained", "stratified",
    "striped", "studded", "swirly", "veined", "waffled", "woven", "wrinkled", "zigzagged",
]

# PTD-style texture terms (56; placeholder-safe and calibratable)
PTD_TERMS = [
    "brick", "wood", "marble", "granite", "concrete", "fabric", "canvas", "leather",
    "fur", "grass", "sand", "gravel", "pebble", "stone", "metal", "rusted",
    "painted", "plaster", "ceramic", "mosaic", "tile", "denim", "corduroy", "velvet",
    "silk", "wool", "linen", "paper", "cardboard", "plastic", "rubber", "foam",
    "mesh", "honeycomb", "gridlike", "speckled", "noisy", "grainy", "rough", "smooth",
    "glossy", "matte", "stripy", "wavy", "spiral", "radial", "fibery", "crumpled",
    "crinkled", "bark", "leafy", "waterlike", "cloudy", "crackled", "porous", "scaly",
]

# Hand-curated synonyms mapping to canonical texture words.
SYNONYMS = {
    "stripe": "striped",
    "stripes": "striped",
    "wavy": "swirly",
    "vein": "veined",
    "veins": "veined",
    "grid": "grid",
    "mesh": "meshed",
    "rough": "rough",
    "grain": "grainy",
    "grainy": "grainy",
    "porous": "porous",
    "wrinkly": "wrinkled",
    "zigzag": "zigzagged",
    "dot": "dotted",
    "dots": "dotted",
}


@dataclass(frozen=True)
class PromptWord:
    word: str
    canonical: str
    source: str  # dtd | ptd | synonym


def build_prompt_words(use_dtd_terms: bool, use_ptd_terms: bool, include_synonyms: bool, min_word_chars: int = 3) -> list[PromptWord]:
    out: list[PromptWord] = []
    seen: set[tuple[str, str]] = set()

    if use_dtd_terms:
        for w in DTD_TERMS:
            key = (w, w)
            if len(w) >= min_word_chars and key not in seen:
                seen.add(key)
                out.append(PromptWord(word=w, canonical=w, source="dtd"))

    if use_ptd_terms:
        for w in PTD_TERMS:
            key = (w, w)
            if len(w) >= min_word_chars and key not in seen:
                seen.add(key)
                out.append(PromptWord(word=w, canonical=w, source="ptd"))

    if include_synonyms:
        for w, c in SYNONYMS.items():
            key = (w, c)
            if len(w) >= min_word_chars and key not in seen:
                seen.add(key)
                out.append(PromptWord(word=w, canonical=c, source="synonym"))

    return out
