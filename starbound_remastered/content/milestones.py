"""Milestones: long-term goals over a whole flight, each paid once in credits and sometimes in a paint job.

``measure`` names a count in ``sim.milestones.MEASURES``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Milestone:
    id: str
    name: str
    text: str
    measure: str
    goal: int
    credits: int
    paint: str = ""


MILESTONES: tuple[Milestone, ...] = (
    Milestone("systems_5", "New Horizons", "Enter 5 star systems", "systems", 5, 300),
    Milestone("systems_25", "Pathfinder", "Enter 25 star systems", "systems", 25, 1500, "pathfinder"),
    Milestone("systems_100", "Galaxy Walker", "Enter 100 star systems", "systems", 100, 6000, "aurora"),
    Milestone("worlds_10", "World Watcher", "Scan 10 worlds", "worlds", 10, 500),
    Milestone("worlds_50", "Planetologist", "Scan 50 worlds", "worlds", 50, 3000, "verdant"),
    Milestone("sites_10", "Curious Mind", "Find 10 points of interest", "sites", 10, 800),
    Milestone("structures_5", "Archaeologist", "Survey 5 sites on the ground", "structures", 5, 800),
    Milestone("contacts_3", "Good Neighbour", "Meet 3 civilisations", "contacts", 3, 1000),
    Milestone("landings_1", "One Small Step", "Land on a world in six-axis flight", "landings", 1, 200),
    Milestone("landings_10", "Well Travelled Boots", "Land on 10 different worlds in six-axis flight", "landings", 10, 2000),
    Milestone("missions_5", "Reliable", "Complete 5 missions", "missions", 5, 500),
    Milestone("missions_25", "First Name on the List", "Complete 25 missions", "missions", 25, 3000, "courier"),
    Milestone("side_3", "Friend in Need", "Complete 3 side quests", "side_quests", 3, 600),
    Milestone("side_12", "Known Everywhere", "Complete 12 side quests", "side_quests", 12, 2500),
    Milestone("ore_500", "Rock Breaker", "Cut 500 units from asteroids", "ore", 500, 400),
    Milestone("ore_5000", "Master Prospector", "Cut 5,000 units from asteroids", "ore", 5000, 3000, "prospector"),
    Milestone("rigs_3", "Foreman", "Run 3 mining rigs at once", "rigs", 3, 1500),
    Milestone("kills_5", "Steady Aim", "Destroy 5 hostile ships", "kills", 5, 500),
    Milestone("kills_30", "Night Watch", "Destroy 30 hostile ships", "kills", 30, 3500, "midnight"),
    Milestone("upgrades_6", "Tinkerer", "Fit 6 upgrade tiers", "upgrades", 6, 800),
    Milestone("story_1", "The First Page", "Finish the story's first chapter", "chapters", 1, 300),
    Milestone("story_all", "The Whole Story", "Finish every chapter of the story", "all_chapters", 1, 5000, "laureate"),
    Milestone("frontier_7", "Groundbreaker", "Found Port Selene on the Moon", "frontier", 7, 1000),
    Milestone("frontier_all", "First Citizen", "Finish the Lunar Frontier's missions", "frontier", 13, 6000, "selene"),
    Milestone("heritage_all", "Keeper of Footprints", "Visit every historic site on the Moon", "heritage", 8, 3000, "apollo"),
    Milestone("modules_all", "City Planner", "Build every module of Port Selene", "modules", 9, 5000),
    Milestone("contracts_10", "Lunar Regular", "Finish 10 Lunar Frontier contracts", "contracts", 10, 3000),
)
