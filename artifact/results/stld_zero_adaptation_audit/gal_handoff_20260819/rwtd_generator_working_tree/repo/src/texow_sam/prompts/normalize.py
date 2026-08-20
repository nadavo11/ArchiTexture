from __future__ import annotations

import re


OBJECT_NOUN_STOPWORDS = {
    "person", "people", "man", "woman", "dog", "cat", "car", "chair", "table", "tree",
    "flower", "animal", "building", "house", "road", "sky", "water", "boat", "shirt",
    "face", "hand", "object", "thing", "item", "part", "surface", "region", "area",
}

NON_TEXTURE_WORDS = {
    "the", "a", "an", "with", "showing", "region", "pixels", "texture", "pattern", "surface",
    "very", "mostly", "looks", "like", "and", "or", "of", "in", "on", "to", "for", "is", "are",
}


def tokenize_text(text: str) -> list[str]:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    toks = [t for t in text.split() if t]
    return toks


def normalize_texture_phrase(text: str) -> str:
    toks = tokenize_text(text)
    kept = [t for t in toks if t not in OBJECT_NOUN_STOPWORDS and t not in NON_TEXTURE_WORDS]
    return " ".join(kept)


def phrase_to_candidate_words(text: str) -> list[str]:
    norm = normalize_texture_phrase(text)
    toks = [t for t in norm.split() if len(t) >= 3]
    # keep order, unique
    seen: set[str] = set()
    out: list[str] = []
    for t in toks:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out
