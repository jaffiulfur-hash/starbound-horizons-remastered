"""What each kind of space station offers (SH-011, SH-012). Pure data.

``supply`` sets, per resource category, how much a station kind keeps in stock
at equilibrium relative to neutral. Producers (above 1) have plenty, so
prices are low; consumers (below 1) run short, so prices are high. The
economy (``sim/economy.py``) turns stock into prices. Stations sell at
``SELL_MARGIN`` and buy at ``BUY_MARGIN`` times the mid price.
"""

from __future__ import annotations

from dataclasses import dataclass

SELL_MARGIN = 1.15  # station sells to the player at this × the mid price
BUY_MARGIN = 0.80  # station buys from the player at this × the mid price
EQUIPMENT_BUYBACK = 0.6  # used equipment sells back for this × value


@dataclass(frozen=True)
class StationKindDef:
    id: str
    supply: dict[str, float]  # resource category -> equilibrium stock relative to neutral
    stocked: tuple[str, ...]  # resource categories it trades in
    equipment: tuple[str, ...]  # equipment item ids sold
    fuel_price: float  # credits per fuel unit
    repair_price: float  # credits per hull point
    oxygen_price: float  # credits per oxygen unit
    energy_price: float  # credits per power unit
    mission_kinds: tuple[str, ...]


_ALL_EQUIPMENT = ("laser_mk1", "laser_mk2", "laser_deep", "engine_std", "engine_sprint", "scanner_basic",
                  "scanner_survey", "cargo_pod_s", "cargo_pod_l", "aux_tank", "battery_pack", "shield_booster",
                  "heat_sink")

STATION_KIND_LIST: tuple[StationKindDef, ...] = (
    StationKindDef("trade_hub", {"metal": 1.0, "mineral": 1.0, "volatile": 1.0, "organic": 0.75, "exotic": 0.8},
                   ("metal", "mineral", "volatile", "organic", "exotic"),
                   ("cargo_pod_s", "cargo_pod_l", "aux_tank", "scanner_basic", "scanner_survey", "battery_pack"),
                   4.0, 6.0, 1.0, 0.5, ("supply", "courier", "survey", "rescue", "explore")),
    StationKindDef("refinery", {"metal": 0.55, "mineral": 0.65, "volatile": 2.0, "organic": 1.2, "exotic": 1.0},
                   ("metal", "mineral", "volatile"),
                   ("laser_mk1", "laser_mk2", "laser_deep", "heat_sink", "aux_tank"),
                   2.5, 7.0, 1.0, 0.5, ("supply", "courier", "rescue")),
    StationKindDef("research", {"metal": 1.3, "mineral": 0.9, "volatile": 1.0, "organic": 0.5, "exotic": 0.45},
                   ("mineral", "volatile", "organic", "exotic"),
                   ("scanner_basic", "scanner_survey", "battery_pack", "shield_booster"),
                   4.5, 6.0, 1.2, 0.4, ("survey", "science", "explore", "supply", "courier")),
    StationKindDef("outpost", {"metal": 0.8, "mineral": 1.0, "volatile": 0.5, "organic": 0.6, "exotic": 1.0},
                   ("metal", "volatile", "organic"),
                   ("laser_mk1", "cargo_pod_s", "aux_tank"),
                   5.5, 8.0, 1.5, 0.6, ("supply", "survey", "rescue", "explore", "science")),
    StationKindDef("shipyard", {"metal": 0.5, "mineral": 0.8, "volatile": 1.0, "organic": 1.0, "exotic": 0.9},
                   ("metal", "mineral"),
                   _ALL_EQUIPMENT,
                   3.5, 4.5, 1.0, 0.5, ("courier", "supply", "rescue")),
)
#: The Vanecroft Mining Company's depots (``content/company.py``): ore runs short there (it ships out as fast
#: as it comes in), so ore fetches the best prices; it sells mining gear, posts ore contracts (supply
#: missions) and does cheap repairs. Never chosen for the story's, side quests' or missions' sites.
MINING_DEPOT = StationKindDef("mining_depot", {"metal": 0.42, "mineral": 0.5, "volatile": 0.9, "organic": 1.0,
                                                "exotic": 0.7},
                              ("metal", "mineral", "volatile"),
                              ("laser_mk1", "laser_mk2", "laser_deep", "heat_sink", "cargo_pod_s", "cargo_pod_l"),
                              4.0, 4.0, 1.2, 0.5, ("supply",))
STATION_KIND_LIST = STATION_KIND_LIST + (MINING_DEPOT,)
STATION_KINDS: dict[str, StationKindDef] = {k.id: k for k in STATION_KIND_LIST}
