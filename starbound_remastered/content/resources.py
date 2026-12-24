"""Resource catalogue shared by planets (SH-006), mining (SH-008), inventory (SH-009) and the economy (SH-012)."""

from __future__ import annotations

from dataclasses import dataclass

CATEGORIES: tuple[str, ...] = ("metal", "mineral", "volatile", "organic", "exotic")


@dataclass(frozen=True)
class ResourceDef:
    id: str
    name: str
    category: str
    base_value: int  # credits per unit, before regional price modifiers
    mass: float  # tonnes per unit, for cargo capacity
    color: str  # palette name, for icons
    description: str


RESOURCE_LIST: tuple[ResourceDef, ...] = (
    ResourceDef("iron", "Iron ore", "metal", 8, 1.0, "rust", "Common structural metal ore."),
    ResourceDef("nickel", "Nickel", "metal", 12, 1.0, "silver", "Corrosion-resistant alloying metal."),
    ResourceDef("copper", "Copper", "metal", 15, 1.0, "clay", "Conductive metal used in ship electronics."),
    ResourceDef("titanium", "Titanium", "metal", 26, 0.8, "slate", "Light, strong hull metal."),
    ResourceDef("platinum", "Platinum", "metal", 70, 1.2, "white", "Precious catalyst metal."),
    ResourceDef("uranium", "Uranium", "metal", 55, 1.5, "lime", "Fissile fuel for reactors."),
    ResourceDef("silicates", "Silicates", "mineral", 5, 0.8, "sand", "Rock and glass feedstock."),
    ResourceDef("carbon", "Carbon", "mineral", 7, 0.6, "gunmetal", "Graphite and carbon composites."),
    ResourceDef("rare_earths", "Rare earths", "mineral", 48, 0.9, "orchid", "Elements for magnets and sensors."),
    ResourceDef("sulfur", "Sulfur", "mineral", 9, 0.7, "gold", "Chemical feedstock from volcanic vents."),
    ResourceDef("water_ice", "Water ice", "volatile", 10, 0.5, "ice", "Drinking water, oxygen and propellant."),
    ResourceDef("methane_ice", "Methane ice", "volatile", 11, 0.5, "sky", "Frozen hydrocarbon fuel."),
    ResourceDef("hydrogen", "Hydrogen", "volatile", 6, 0.3, "cyan", "Basic fusion and chemical fuel."),
    ResourceDef("helium3", "Helium-3", "volatile", 62, 0.3, "pale_yellow", "Premium clean fusion fuel."),
    ResourceDef("biomass", "Biomass", "organic", 18, 0.6, "green", "Organic matter from living worlds."),
    ResourceDef("aurorite", "Aurorite crystal", "exotic", 140, 0.4, "nebula_pink",
                "Glowing lattice crystal formed under intense stellar radiation."),
)
RESOURCES: dict[str, ResourceDef] = {r.id: r for r in RESOURCE_LIST}


def resource(resource_id: str) -> ResourceDef:
    try:
        return RESOURCES[resource_id]
    except KeyError:
        raise KeyError(f"Unknown resource {resource_id!r}") from None
