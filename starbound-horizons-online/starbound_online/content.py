"""Hulls, modules, skills, cosmetics, materials and recipes: the one catalogue the client, simulation and backend share.

Modules are sidegrades: each one trades something for what it adds, and each costs power. Every loadout has to fit
``POWER_BUDGET``. Skills never apply in ranked play, where any module may be fitted whether or not a pilot owns it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SLOTS = ("weapon", "shield", "engine", "utility")
POWER_BUDGET = 11
CONTENT_VERSION = 1


@dataclass(frozen=True)
class Hull:
    name: str
    blurb: str
    hull: float
    accel: float
    top: float
    turn: float  # radians a second
    radius: float


@dataclass(frozen=True)
class Module:
    name: str
    slot: str
    power: int
    blurb: str
    values: dict[str, float]


@dataclass(frozen=True)
class Skill:
    name: str
    blurb: str
    level: int
    values: dict[str, float]


@dataclass(frozen=True)
class Recipe:
    makes: str
    level: int
    credits: int
    materials: dict[str, int] = field(default_factory=dict)


HULLS = {
    "kestrel": Hull("Kestrel", "Balanced starter hull with swept wings.", 100, 520, 430, 6.0, 17),
    "heron": Hull("Heron", "Broad hauler: tougher, slower to turn and to get going.", 130, 440, 395, 4.6, 21),
    "swift": Hull("Swift", "Needle-nosed scout: quick, and easily broken.", 76, 640, 470, 7.5, 14),
}

MODULES = {
    "pulse": Module("Pulse cannon", "weapon", 3, "Steady fire at medium range.",
                    {"damage": 9, "speed": 1050, "cooldown": 5, "heat": 7, "spread": 0.02, "pellets": 1, "ttl": 27}),
    "scatter": Module("Scatter gun", "weapon", 3, "Five short-range pellets; runs hot.",
                      {"damage": 6, "speed": 900, "cooldown": 15, "heat": 20, "spread": 0.16, "pellets": 5, "ttl": 14}),
    "lance": Module("Rail lance", "weapon", 4, "One heavy, fast shot, and a long wait for the next.",
                    {"damage": 34, "speed": 1700, "cooldown": 30, "heat": 32, "spread": 0.0, "pellets": 1, "ttl": 24}),
    "aegis": Module("Aegis shield", "shield", 3, "Large capacity, patient recharge.",
                    {"shield": 70, "regen": 9, "delay": 100}),
    "capacitor": Module("Capacitor shield", "shield", 3, "Small capacity that comes back quickly.",
                        {"shield": 44, "regen": 20, "delay": 55}),
    "vector": Module("Vector drive", "engine", 2, "Even thrust in every direction.", {"accel": 1.0, "top": 1.0, "tow": 0.52}),
    "tug": Module("Tug drive", "engine", 2, "Tows well; slower with nothing in tow.", {"accel": 0.93, "top": 0.92, "tow": 0.78}),
    "repair": Module("Repair beam", "utility", 2, "Hold to mend and restart teammates (or yourself, slowly).", {"kind": 1}),
    "dash": Module("Dash thruster", "utility", 2, "A burst of speed the way you are steering.", {"kind": 2}),
    "shockwave": Module("Shockwave", "utility", 3, "Throws nearby hostiles and their shots away.", {"kind": 3}),
}
REPAIR, DASH, SHOCKWAVE = 1, 2, 3

SKILLS = {
    "hauler": Skill("Hauler", "Towing slows you 15% less.", 2, {"tow": 0.15}),
    "medic": Skill("Field medic", "Repairs and restarts are 20% faster.", 2, {"repair": 0.20}),
    "surveyor": Skill("Surveyor", "Scans finish 25% sooner.", 4, {"scan": 0.25}),
    "coolant": Skill("Coolant loop", "Weapon heat fades 12% faster.", 4, {"cooling": 0.12}),
    "stormrider": Skill("Storm rider", "Storms do 15% less damage.", 6, {"storm": 0.15}),
    "salvor": Skill("Salvor", "Wrecks give 15% more alloy.", 6, {"salvage": 0.15}),
}
SKILL_LEVELS = (2, 4, 6)  # one choice at each

PAINTS = {"dusk": "Dusk blue", "aurora": "Aurora green", "ember": "Ember orange", "ivory": "Ivory"}
MATERIALS = {"alloy": "Hull alloy", "circuits": "Circuits", "isotope": "Storm isotope"}
STACK_LIMIT = 999
ITEM_CAPACITY = 40  # module instances one pilot can hold
STARTER_HULL = "kestrel"
STARTER_LOADOUT = {"weapon": "pulse", "shield": "aegis", "engine": "vector", "utility": "repair"}

RECIPES = {
    "lance": Recipe("lance", 2, 150, {"alloy": 30, "circuits": 8}),
    "tug": Recipe("tug", 1, 80, {"alloy": 20}),
    "dash": Recipe("dash", 1, 90, {"alloy": 14, "circuits": 4}),
    "shockwave": Recipe("shockwave", 3, 160, {"circuits": 10, "isotope": 2}),
    "scatter": Recipe("scatter", 2, 100, {"alloy": 24, "circuits": 2}),
    "capacitor": Recipe("capacitor", 3, 110, {"alloy": 16, "circuits": 6}),
    "heron": Recipe("heron", 3, 400, {"alloy": 80, "circuits": 12}),
    "swift": Recipe("swift", 4, 450, {"alloy": 50, "circuits": 20, "isotope": 4}),
}
SALVAGE_VALUE = {"alloy": 6, "circuits": 1}  # what breaking down any crafted or earned module gives back


def loadout_problem(hull: str, modules: dict[str, str]) -> str:
    """Why this loadout can't fly, or ``""``."""
    if hull not in HULLS:
        return "unknown hull"
    if set(modules) != set(SLOTS):
        return "every slot needs a module"
    for slot, key in modules.items():
        module = MODULES.get(key)
        if module is None:
            return f"unknown module {key}"
        if module.slot != slot:
            return f"{module.name} does not fit the {slot} slot"
    power = sum(MODULES[key].power for key in modules.values())
    return f"needs {power} power; the budget is {POWER_BUDGET}" if power > POWER_BUDGET else ""
