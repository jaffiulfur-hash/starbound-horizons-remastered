"""Alien civilisations, their territories, relations and the player's standing with them (SH-014).

**Generation.** Each galaxy has 5-9 civilisations, derived from the universe
seed. They are placed on its sector grid where stars are dense enough:
* one ("the neighbours") is placed so its border lies a few sectors from the
  player's starting system, so first contact comes early;
* the others are kept well away from the start, which stays unclaimed.

**Territory.** A civilisation claims sectors within its radius of its home.
Where claims overlap, the stronger influence, ``strength × (1 − d / radius)``,
wins. Lookups are cached per sector (bounded).

**Relations** between civilisations are fixed: seeded, nudged by temperament,
and tenser between civilisations whose borders touch. They are shown to the
player, and they make reputation ripple: helping one civilisation pleases its
friends and annoys its rivals.

**Diplomacy** (:class:`Diplomacy`) is the player's state: who has been
contacted, reputation per civilisation (−100 to 100), and how well their
language is understood. Comprehension starts higher with advanced
civilisations (they bring translators) and grows with every exchange.
Untranslated words are drawn in the civilisation's own alien script, made
by :func:`garble`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_remastered.content.civilisations import (
    BODY_PLANS,
    CIV_COLORS,
    GOVERNMENTS,
    TECH_LABELS,
    TEMPERAMENTS,
)
from starbound_remastered.core.rng import hash_ints, rng_for, unit_float
from starbound_remastered.sim.universe import names
from starbound_remastered.sim.universe.galaxy import Galaxy
from starbound_remastered.sim.universe.generator import SECTOR_SIZE

MIN_CIVS, MAX_CIVS = 5, 9
NEIGHBOUR_GAP = 4  # sectors between the start and the neighbours' border
HOME_CLEARANCE = 3  # other civilisations' borders stay this many sectors from the start
MIN_HOME_SPACING = 10  # sectors between civilisation homes
RADIUS_RANGE = (6, 13)  # territory radius, sectors
TERRITORY_CACHE = 8192

REPUTATION_RANGE = (-100.0, 100.0)
STANDINGS: tuple[tuple[float, str], ...] = (  # upper bounds (exclusive) and labels
    (-50, "HOSTILE"), (-15, "UNFRIENDLY"), (15, "NEUTRAL"), (50, "FRIENDLY"), (math.inf, "ALLIED"),
)
RELATION_LABELS: tuple[tuple[float, str], ...] = (
    (-50, "RIVALS"), (-15, "TENSE"), (15, "NEUTRAL"), (50, "FRIENDLY"), (math.inf, "ALLIED"),
)
RIPPLE = 0.4  # share of a reputation change passed on through relations
COMPREHENSION_START = 0.15
COMPREHENSION_PER_TECH = 0.1
COMPREHENSION_PER_EXCHANGE = 0.12
ALIEN_GLYPH_BASE = 0xE000
ALIEN_GLYPH_COUNT = 16


@dataclass(frozen=True)
class Civilisation:
    id: str
    name: str  # full name: "VELARI CONCORD"
    species: str  # "VELARI"
    body_plan: str
    temperament: str
    government: str
    tech: int  # 1-5
    color: str
    home: tuple[int, int]  # sector
    radius: float  # sectors
    strength: float
    seed: int

    @property
    def tech_label(self) -> str:
        return TECH_LABELS[self.tech]

    def influence(self, sx: int, sy: int) -> float:
        d = math.hypot(sx - self.home[0], sy - self.home[1])
        return self.strength * (1.0 - d / self.radius) if d < self.radius else 0.0


def standing_label(reputation: float) -> str:
    return next(label for bound, label in STANDINGS if reputation < bound)


def relation_label(value: float) -> str:
    return next(label for bound, label in RELATION_LABELS if value < bound)


class CivilisationMap:
    """The civilisations of one galaxy and their territories."""

    def __init__(self, galaxy: Galaxy, start_sector: tuple[int, int]) -> None:
        self.galaxy = galaxy
        self.start = start_sector
        self.civs: list[Civilisation] = _generate(galaxy, start_sector)
        self.by_id = {c.id: c for c in self.civs}
        self.relations = _relations(galaxy, self.civs)
        self._owner_cache: dict[tuple[int, int], Civilisation | None] = {}

    def owner_of_sector(self, sx: int, sy: int) -> Civilisation | None:
        key = (sx, sy)
        if key in self._owner_cache:
            return self._owner_cache[key]
        best, best_influence = None, 0.0
        for civ in self.civs:
            influence = civ.influence(sx, sy)
            if influence > best_influence:
                best, best_influence = civ, influence
        if len(self._owner_cache) >= TERRITORY_CACHE:
            self._owner_cache.clear()
        self._owner_cache[key] = best
        return best

    def owner_at(self, x: float, y: float) -> Civilisation | None:
        return self.owner_of_sector(math.floor(x / SECTOR_SIZE), math.floor(y / SECTOR_SIZE))

    def relation(self, a: str, b: str) -> float:
        if a == b:
            return 100.0
        return self.relations[(a, b) if (a, b) in self.relations else (b, a)]


def _generate(galaxy: Galaxy, start: tuple[int, int]) -> list[Civilisation]:
    rng = rng_for(galaxy.seed, 0xC1A1)
    count = max(MIN_CIVS, min(MAX_CIVS, galaxy.radius // 10))
    used_names: set[str] = set()
    civs: list[Civilisation] = []
    homes: list[tuple[int, int]] = []
    for i in range(count):
        radius = rng.uniform(*RADIUS_RANGE)
        home = None
        if i == 0:  # the neighbours: border NEIGHBOUR_GAP sectors from the start
            for _ in range(32):
                angle = rng.uniform(0, 2 * math.pi)
                d = radius + NEIGHBOUR_GAP
                candidate = (round(start[0] + math.cos(angle) * d), round(start[1] + math.sin(angle) * d))
                if galaxy.density(*candidate) > 0.05:
                    home = candidate
                    break
            if home is None:
                home = (round(start[0] + radius + NEIGHBOUR_GAP), start[1])
        else:
            for _ in range(200):
                r = galaxy.radius * 0.9 * math.sqrt(rng.random())
                angle = rng.uniform(0, 2 * math.pi)
                candidate = (round(math.cos(angle) * r), round(math.sin(angle) * r))
                if galaxy.density(*candidate) < 0.12:
                    continue
                if math.dist(candidate, start) < radius + HOME_CLEARANCE:
                    continue
                if any(math.dist(candidate, h) < MIN_HOME_SPACING for h in homes):
                    continue
                home = candidate
                break
            if home is None:
                continue  # crowded galaxy: fewer civilisations
        homes.append(home)
        species = names.word(rng, 2, 3).upper()
        while species in used_names:
            species = names.word(rng, 2, 3).upper()
        used_names.add(species)
        government, pattern = rng.choice(GOVERNMENTS)
        civs.append(Civilisation(
            id=f"g{galaxy.index}:civ{i}", name=pattern.format(name=species), species=species,
            body_plan=rng.choice(BODY_PLANS).id, temperament=rng.choice(TEMPERAMENTS).id, government=government,
            tech=rng.choices((1, 2, 3, 4, 5), weights=(1, 3, 4, 3, 1))[0], color=rng.choice(CIV_COLORS),
            home=home, radius=radius, strength=rng.uniform(0.8, 1.2), seed=hash_ints(galaxy.seed, 0xC1A2, i)))
    return civs


_TEMPERAMENT_BIAS = {"territorial": -20, "zealous": -15, "mercantile": 15, "contemplative": 10, "curious": 5,
                     "reclusive": 0}


def _relations(galaxy: Galaxy, civs: list[Civilisation]) -> dict[tuple[str, str], float]:
    relations = {}
    for i, a in enumerate(civs):
        for b in civs[i + 1:]:
            value = (unit_float(galaxy.seed, 0x4E1A, a.seed & 0xFFFF, b.seed & 0xFFFF) * 2 - 1) * 60
            value += (_TEMPERAMENT_BIAS[a.temperament] + _TEMPERAMENT_BIAS[b.temperament]) / 2
            if math.dist(a.home, b.home) < a.radius + b.radius:
                value -= 25  # touching borders breed friction
            relations[(a.id, b.id)] = max(-100.0, min(100.0, value))
    return relations


# --- Language --------------------------------------------------------------------------------------------


def garble(text: str, civ_seed: int, comprehension: float, salt: int = 0) -> str:
    """``text`` with the words not yet understood written in the civilisation's alien script.

    Which words are understood is fixed per word (so a message doesn't flicker), and more words come
    through as comprehension rises.
    """
    out = []
    for index, word in enumerate(text.split(" ")):
        core = word.strip(".,!?")
        if not core or unit_float(civ_seed, salt, index, len(core)) < comprehension:
            out.append(word)
            continue
        alien = "".join(chr(ALIEN_GLYPH_BASE + hash_ints(civ_seed, ord(c)) % ALIEN_GLYPH_COUNT)
                        if c.isalnum() else c for c in word)
        out.append(alien)
    return " ".join(out)


# --- The player's diplomacy ---------------------------------------------------------------------------------


@dataclass
class Diplomacy:
    reputation: dict[str, float] = field(default_factory=dict)
    contacted: set[str] = field(default_factory=set)
    comprehension: dict[str, float] = field(default_factory=dict)
    last_greeting: dict[str, float] = field(default_factory=dict)  # game time
    mined_in: dict[str, int] = field(default_factory=dict)  # ore units taken in a civilisation's space

    def standing(self, civ_id: str) -> float:
        return self.reputation.get(civ_id, 0.0)

    def label(self, civ_id: str) -> str:
        return standing_label(self.standing(civ_id)) if civ_id in self.contacted else "UNKNOWN"

    def make_contact(self, civ: Civilisation, base: float) -> None:
        if civ.id in self.contacted:
            raise ValueError("already contacted")
        self.contacted.add(civ.id)
        self.reputation[civ.id] = base
        self.comprehension[civ.id] = min(1.0, COMPREHENSION_START + COMPREHENSION_PER_TECH * (civ.tech - 1))

    def learn(self, civ_id: str, amount: float = COMPREHENSION_PER_EXCHANGE) -> None:
        self.comprehension[civ_id] = min(1.0, self.comprehension.get(civ_id, 0.0) + amount)

    def change(self, civ_map: CivilisationMap, civ_id: str, amount: float) -> dict[str, float]:
        """Change standing with ``civ_id`` and ripple it to the civilisations the player knows.
        Returns every change made, by civilisation id."""
        changes: dict[str, float] = {}

        def apply(target: str, delta: float) -> None:
            before = self.reputation.get(target, 0.0)
            after = max(REPUTATION_RANGE[0], min(REPUTATION_RANGE[1], before + delta))
            self.reputation[target] = after
            if after != before:
                changes[target] = after - before

        apply(civ_id, amount)
        for other in civ_map.civs:
            if other.id != civ_id and other.id in self.contacted:
                ripple = amount * RIPPLE * civ_map.relation(civ_id, other.id) / 100.0
                if abs(ripple) >= 0.05:
                    apply(other.id, ripple)
        return changes
