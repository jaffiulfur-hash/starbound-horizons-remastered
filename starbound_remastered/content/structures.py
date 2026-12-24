"""Discoverable surface structures (SH-007). Pure data; the art lives in ``render/surface_art.py``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StructureDef:
    id: str
    name: str
    size: tuple[int, int]  # footprint in tiles (w, h)
    planet_types: tuple[str, ...]  # where it can appear
    weight: float
    findings: tuple[str, ...]  # one is chosen as the discovery text


_ANY = ("rocky", "desert", "oceanic", "volcanic", "frozen")

STRUCTURE_LIST: tuple[StructureDef, ...] = (
    StructureDef("ancient_ruins", "Ancient ruins", (3, 3), _ANY, 1.0, (
        "Weathered walls aligned to the stars. Their builders are long gone.",
        "Collapsed halls covered in angular glyphs nobody can read.",
        "A plaza of fused stone, older than any known civilisation.",
    )),
    StructureDef("crashed_probe", "Crashed probe", (2, 2), _ANY, 1.4, (
        "A survey probe, its data core still faintly warm.",
        "Scorched wreckage of an automated lander. The flight log survived.",
    )),
    StructureDef("abandoned_outpost", "Abandoned outpost", (3, 2), _ANY, 1.0, (
        "Prefab shelters, sealed and empty. Supplies were taken in a hurry.",
        "A mining camp left mid-shift. The drill rigs are rusted solid.",
    )),
    StructureDef("alien_monolith", "Alien monolith", (1, 2), _ANY, 0.35, (
        "A seamless black pillar that hums at the edge of hearing.",
        "A slab that reflects stars which are not in this sky.",
    )),
    StructureDef("fossil_bed", "Fossil bed", (3, 2), ("desert", "oceanic", "rocky"), 0.7, (
        "Imprints of branching, many-limbed creatures in layered rock.",
        "Spiral shells the size of a shuttle, turned to stone.",
    )),
    StructureDef("crystal_spire", "Crystal spire", (2, 2), ("frozen", "volcanic", "rocky"), 0.7, (
        "A natural spire of lattice crystal that sings in the wind.",
        "Interlocking crystal columns that glow after sunset.",
    )),
    StructureDef("survey_beacon", "Survey beacon", (1, 1), _ANY, 0.9, (
        "An old navigation beacon, still pulsing on a forgotten frequency.",
        "A marker left by an earlier survey team, with their notes attached.",
    )),
)
STRUCTURES: dict[str, StructureDef] = {s.id: s for s in STRUCTURE_LIST}
