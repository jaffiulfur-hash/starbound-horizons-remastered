"""Planet types, biomes and environmental hazards.

Each biome gives the colours the renderer uses and the terrain features that
surface generation (SH-007) will build from.
"""

from __future__ import annotations

from dataclasses import dataclass

PLANET_TYPES: tuple[str, ...] = ("rocky", "desert", "oceanic", "volcanic", "frozen", "gaseous")
PLANET_TYPE_LABELS: dict[str, str] = {
    "rocky": "Rocky", "desert": "Desert", "oceanic": "Oceanic",
    "volcanic": "Volcanic", "frozen": "Frozen", "gaseous": "Gas giant",
}


@dataclass(frozen=True)
class BiomeDef:
    id: str
    name: str
    planet_type: str
    colors: tuple[str, str]  # palette names: (base, accent)
    features: tuple[str, ...]  # terrain features for surface generation (SH-007)


BIOME_LIST: tuple[BiomeDef, ...] = (
    # Rocky
    BiomeDef("cratered_highlands", "Cratered highlands", "rocky", ("slate", "steel"), ("craters", "boulders")),
    BiomeDef("barren_plains", "Barren plains", "rocky", ("steel", "gunmetal"), ("flat", "boulders")),
    BiomeDef("mesa_canyons", "Mesa canyons", "rocky", ("rust", "umber"), ("cliffs", "canyons")),
    BiomeDef("regolith_basins", "Regolith basins", "rocky", ("silver", "slate"), ("flat", "dust")),
    # Desert
    BiomeDef("dune_sea", "Dune sea", "desert", ("sand", "clay"), ("dunes",)),
    BiomeDef("salt_flats", "Salt flats", "desert", ("white", "sand"), ("flat", "crystals")),
    BiomeDef("red_canyons", "Red canyons", "desert", ("clay", "rust"), ("canyons", "cliffs")),
    BiomeDef("oasis_basins", "Oasis basins", "desert", ("green", "sand"), ("water", "vegetation")),
    # Oceanic
    BiomeDef("deep_ocean", "Deep ocean", "oceanic", ("indigo", "sky"), ("water",)),
    BiomeDef("archipelago", "Archipelago", "oceanic", ("sky", "sand"), ("water", "islands")),
    BiomeDef("temperate_forest", "Temperate forest", "oceanic", ("green", "moss"), ("vegetation", "hills")),
    BiomeDef("tundra_coast", "Tundra coast", "oceanic", ("slate", "ice"), ("ice", "flat")),
    BiomeDef("reef_shallows", "Reef shallows", "oceanic", ("teal", "cyan"), ("water", "reefs")),
    # Volcanic
    BiomeDef("lava_fields", "Lava fields", "volcanic", ("orange", "amber"), ("lava",)),
    BiomeDef("ash_plains", "Ash plains", "volcanic", ("gunmetal", "steel"), ("dust", "flat")),
    BiomeDef("basalt_ridges", "Basalt ridges", "volcanic", ("umber", "maroon"), ("cliffs", "lava")),
    BiomeDef("sulfur_vents", "Sulfur vents", "volcanic", ("gold", "umber"), ("vents", "crystals")),
    # Frozen
    BiomeDef("ice_sheet", "Ice sheet", "frozen", ("white", "ice"), ("ice", "flat")),
    BiomeDef("glacier_fields", "Glacier fields", "frozen", ("ice", "sky"), ("ice", "cliffs")),
    BiomeDef("cryovolcanic", "Cryovolcanic plains", "frozen", ("slate", "cyan"), ("vents", "ice")),
    BiomeDef("frozen_sea", "Frozen sea", "frozen", ("sky", "white"), ("ice", "water")),
    # Gaseous
    BiomeDef("cloud_bands", "Cloud bands", "gaseous", ("sand", "clay"), ("clouds",)),
    BiomeDef("storm_belt", "Storm belt", "gaseous", ("rust", "orange"), ("clouds", "storms")),
    BiomeDef("upper_haze", "Upper haze", "gaseous", ("pale_yellow", "sand"), ("clouds",)),
    BiomeDef("ammonia_clouds", "Ammonia clouds", "gaseous", ("sky", "ice"), ("clouds",)),
    BiomeDef("methane_depths", "Methane depths", "gaseous", ("teal", "indigo"), ("clouds", "storms")),
)
BIOMES: dict[str, BiomeDef] = {b.id: b for b in BIOME_LIST}


def biomes_for(planet_type: str) -> tuple[BiomeDef, ...]:
    return tuple(b for b in BIOME_LIST if b.planet_type == planet_type)


@dataclass(frozen=True)
class HazardDef:
    id: str
    name: str
    description: str


HAZARD_LIST: tuple[HazardDef, ...] = (
    HazardDef("extreme_heat", "Extreme heat", "Surface temperatures overwhelm unprotected cooling."),
    HazardDef("extreme_cold", "Extreme cold", "Systems freeze and power drains quickly."),
    HazardDef("toxic_atmosphere", "Toxic atmosphere", "Unbreathable gases; sealed suits required."),
    HazardDef("corrosive_atmosphere", "Corrosive atmosphere", "Acidic vapour eats through hull plating."),
    HazardDef("crushing_pressure", "Crushing pressure", "Atmospheric pressure strains hull integrity."),
    HazardDef("high_gravity", "High gravity", "Takeoff costs more fuel; movement is sluggish."),
    HazardDef("radiation", "Radiation", "Stellar radiation reaches the surface unshielded."),
    HazardDef("volcanic_activity", "Volcanic activity", "Eruptions and lava flows."),
    HazardDef("storms", "Violent storms", "High winds and lightning."),
    HazardDef("seismic", "Seismic activity", "Frequent quakes and rockfalls."),
)
HAZARDS: dict[str, HazardDef] = {h.id: h for h in HAZARD_LIST}

ATMOSPHERE_LABELS: dict[str, str] = {
    "none": "None", "thin": "Thin", "breathable": "Breathable", "toxic": "Toxic",
    "corrosive": "Corrosive", "dense": "Crushing (gas giant)",
}
