"""The Vanecroft Mining Company (the miner update, SHR-022): the belts' asteroid miners. Pure data.

An original, fictional company. It builds a depot onto an asteroid in every belt it works (one per galaxy belt,
one beside each of Sol's and ε Eridani's asteroid fields). A depot is a station of its own kind
(``mining_depot``): it buys ore dearly, sells mining gear, posts ore contracts, refuels and repairs, and sells
and services **mining rigs**: automated miners the player anchors to an asteroid in a field, which cut ore on
the game clock until the rock is spent. The company takes a royalty on what a rig cuts.
"""

from __future__ import annotations

COMPANY = "Vanecroft Mining Company"
COMPANY_SHORT = "Vanecroft"
MOTTO = "We cut the sky down to size."
#: Livery: hazard amber on charcoal, with a pale steel trim.
AMBER = (246, 168, 40)
CHARCOAL = (46, 44, 48)
STEEL = (176, 182, 190)

DEPOT_LABEL = "Vanecroft mining depot"
#: The second word of a depot's name ("Koronis Cutworks"), chosen from the depot's id.
DEPOT_WORDS = ("Cutworks", "Ore Yard", "Claimhouse", "Rigstead", "Smelter", "Quarry", "Ore Dock", "Deepcut")

# Mining rigs -------------------------------------------------------------------------------------------------
#: What a depot pays for ore and ice over the market's own price: the company buys at the source.
DEPOT_ORE_PREMIUM = 1.20

RIG_ITEM = "mining_rig"  # a packed rig in the hold (an item: it takes cargo space)
RIG_NAME = "Vanecroft mining rig"
RIG_PRICE = 2400  # credits, new from a depot
RIG_MAX = 5  # rigs deployed at once (the company's claim limit per pilot)
RIG_RATE = 36.0  # ore units cut per hour of game time
RIG_CAPACITY = 160  # units a rig's hopper holds; it stops when full
RIG_ROYALTY = 0.10  # the company's share of every collection, taken in ore
#: A rig digs a rock's whole body, not just the ore the laser can skim from its surface: this many times the
#: laser's yield. The laser can still finish a rigged rock off (and break it apart), which ends the rig's work.
RIG_DEPTH = 20
RIG_REACH = 2000.0  # m: how near the ship must be to anchor, collect or pack up a rig (600 before 1.9.1)
#: The rig's scheduler (1.9.1). ``sell``: the company's hauler calls every ``HAUL_INTERVAL`` of game time, takes
#: the hopper (less the royalty) and sells it to the field's depot, paying the pilot; the rig never fills up.
#: ``hold``: the ore waits in the hopper for the pilot (up to ``RIG_CAPACITY``). Either way, when the rock is
#: spent the company's tug moves the rig to the next free rock of its field, so it mines on without the pilot.
RIG_SCHEDULES = ("sell", "hold")
RIG_SCHEDULE_LABELS = {"sell": "Auto-sell to the depot", "hold": "Hold for pickup"}
HAUL_INTERVAL = 3600.0  # s of game time between the hauler's calls
RIG_FIELD_REACH = 1500.0  # m beyond a field's edge where its rocks can still take a rig
RIG_MIN_ROCK = 6.0  # m: smaller rocks can't take a rig's anchors


def depot_name(field_name: str, key: int) -> str:
    """A depot's name from the field it serves ("Koronis Field" -> "Koronis Cutworks")."""
    base = field_name.replace(" Field", "").replace(" Belt", "").strip() or COMPANY_SHORT
    return f"{base} {DEPOT_WORDS[key % len(DEPOT_WORDS)]}"
