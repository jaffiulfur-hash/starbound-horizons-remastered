"""The discovery journal (SH-016).

Every first discovery becomes a :class:`JournalEntry`:
* star systems (first entered);
* worlds (first scanned);
* points of interest (first approached);
* surveyed surface structures;
* civilisations (first contact).

Each entry carries a value in exploration data, which any station buys
(``Journal.sell_data``). Research stations pay a bonus. Entries are never
removed: the rescue tug, which takes your cargo, leaves the journal alone.

The journal is plain data with a stable dictionary form
(:meth:`Journal.to_dict` / :meth:`Journal.from_dict`), so saves (SH-019) can
store it unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

CATEGORIES: tuple[str, ...] = ("system", "world", "poi", "structure", "civilisation")
CATEGORY_LABELS = {"system": "STAR SYSTEMS", "world": "WORLDS", "poi": "POINTS OF INTEREST",
                   "structure": "SURFACE SITES", "civilisation": "CIVILISATIONS"}

#: Exploration data value (credits) of first discoveries.
SYSTEM_VALUE = {"O": 220, "B": 160, "A": 110, "F": 70, "G": 60, "K": 55, "M": 45, "D": 180}
WORLD_VALUE = {"gaseous": 40, "rocky": 50, "desert": 55, "frozen": 55, "volcanic": 80, "oceanic": 110}
LIFE_BONUS = 80  # worlds with biomass deposits
RINGS_BONUS = 20
POI_VALUE = {"anomaly": 250, "rogue_planet": 200, "derelict": 150, "signal": 120, "comet": 80, "nebula_pocket": 60,
             "asteroid_field": 40}
STRUCTURE_VALUE = 100
SOL_SAMPLE_VALUE = 60  # a rock sample from a body in Sol
SOL_LANDING_VALUE = 250  # the first landing on one
SOL_SYSTEM_VALUE = 500  # the first arrival in a star system of the Milky Way
SOL_OBSERVATION_VALUE = 80  # a deep-sky object or a named star first identified through the telescope
CIVILISATION_VALUE = 300
RESEARCH_BONUS = 1.25  # research stations pay this much more for data
POI_DISCOVERY_RANGE = 2.0e7  # m from a point of interest's edge (the warp drops out well inside it)


@dataclass
class JournalEntry:
    id: str
    category: str
    name: str
    detail: str
    location: str  # e.g. "SECTOR +21:-16"
    time: float  # game time
    value: int
    sold: bool = False

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"unknown journal category {self.category!r}")
        if self.value < 0:
            raise ValueError("a discovery can't have a negative value")


@dataclass
class Journal:
    entries: dict[str, JournalEntry] = field(default_factory=dict)
    data_sold: int = 0  # credits earned from exploration data

    def add(self, entry: JournalEntry) -> bool:
        """Record a discovery; ``False`` if it was already known."""
        if entry.id in self.entries:
            return False
        self.entries[entry.id] = entry
        return True

    def knows(self, entry_id: str) -> bool:
        return entry_id in self.entries

    def by_category(self, category: str) -> list[JournalEntry]:
        return [e for e in self.entries.values() if e.category == category]

    @property
    def unsold_value(self) -> int:
        return sum(e.value for e in self.entries.values() if not e.sold)

    def sale_value(self, research_station: bool) -> int:
        return round(self.unsold_value * (RESEARCH_BONUS if research_station else 1.0))

    def sell_data(self, research_station: bool) -> int:
        """Mark every unsold entry sold; returns the credits they fetch."""
        credits = self.sale_value(research_station)
        for entry in self.entries.values():
            entry.sold = True
        self.data_sold += credits
        return credits

    def to_dict(self) -> dict:
        return {"entries": [asdict(e) for e in self.entries.values()], "data_sold": self.data_sold}

    @classmethod
    def from_dict(cls, data: dict) -> "Journal":
        journal = cls(data_sold=int(data.get("data_sold", 0)))
        for raw in data.get("entries", []):
            entry = JournalEntry(**raw)
            journal.entries[entry.id] = entry
        return journal
