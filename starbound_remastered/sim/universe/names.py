"""Deterministic generator for original place names.

Names are built from syllable tables written for this game, so the same
random stream always produces the same name.
"""

from __future__ import annotations

import random

_ONSETS = ("k", "v", "th", "s", "r", "m", "n", "d", "z", "t", "l", "sh", "kr", "dr", "x", "b", "g", "h",
           "y", "q", "ph", "st", "tr", "vr", "zh", "c", "j", "f")
_VOWELS = ("a", "e", "i", "o", "u", "ae", "ia", "ou", "y", "ei", "oa", "u")
_CODAS = ("", "", "", "n", "r", "s", "th", "x", "l", "k", "m", "nd", "rr", "sk", "v")

_GALAXY_FORMS = {
    "spiral": ("Spiral", "Wheel", "Vortex", "Gyre"),
    "elliptical": ("Expanse", "Halo", "Lantern", "Dome"),
    "irregular": ("Drift", "Cloud", "Shoal", "Scatter"),
}
_SYSTEM_SUFFIXES = ("Prime", "Minor", "Major", "Reach", "Deep", "Gate", "Rest", "Hollow", "Crown", "Verge")
_POI_FORMS: dict[str, tuple[str, ...]] = {
    "asteroid_field": ("Belt", "Shoal", "Rubble", "Scree", "Field"),
    "derelict": ("Wreck", "Hulk", "Remnant", "Husk"),
    "anomaly": ("Rift", "Distortion", "Eddy", "Fold"),
    "nebula_pocket": ("Veil", "Haze", "Bloom", "Mist"),
    "comet": ("Comet", "Wanderer", "Streak"),
    "rogue_planet": ("Orphan", "Stray", "Nomad"),
    "signal": ("Signal", "Whisper", "Echo", "Pulse"),
}


MAX_WORD_LENGTH = 9


def word(rng: random.Random, min_syllables: int = 2, max_syllables: int = 3) -> str:
    """A pronounceable, capitalised invented word of at most ``MAX_WORD_LENGTH`` letters."""
    text = _raw_word(rng, min_syllables, max_syllables)
    for _ in range(6):
        if len(text) <= MAX_WORD_LENGTH:
            break
        text = _raw_word(rng, min_syllables, max_syllables)
    else:
        text = text[:MAX_WORD_LENGTH]
    return text[:1].upper() + text[1:]


def _raw_word(rng: random.Random, min_syllables: int, max_syllables: int) -> str:
    count = rng.randint(min_syllables, max_syllables)
    parts = []
    for i in range(count):
        onset = rng.choice(_ONSETS) if (i == 0 or rng.random() < 0.8) else ""
        coda = rng.choice(_CODAS) if i == count - 1 or rng.random() < 0.25 else ""
        parts.append(onset + rng.choice(_VOWELS) + coda)
    text = "".join(parts)
    # Avoid unwieldy runs of the same letter.
    for doubled in ("aa", "ee", "ii", "oo", "uu", "yy"):
        text = text.replace(doubled, doubled[0])
    return text


def galaxy_name(rng: random.Random, kind: str) -> str:
    forms = _GALAXY_FORMS.get(kind, _GALAXY_FORMS["irregular"])
    return f"{word(rng, 2, 3)} {rng.choice(forms)}"


def system_name(rng: random.Random) -> str:
    roll = rng.random()
    base = word(rng, 2, 3)
    if roll < 0.2:
        return f"{base} {rng.choice(_SYSTEM_SUFFIXES)}"
    if roll < 0.32:
        letters = "ABCDEFGHJKLMNPRSTVXZ"
        return f"{rng.choice(letters)}{rng.choice(letters)}-{rng.randint(100, 9999)}"
    return base


def poi_name(rng: random.Random, kind: str) -> str:
    forms = _POI_FORMS.get(kind, ("Site",))
    return f"{word(rng, 2, 2)} {rng.choice(forms)}"
