"""The ship's cargo hold: whole units of items, in stacks, limited by mass.

Introduced for mined ore in SH-008 and generalised to every item in SH-009.
Stacks are a presentation of the stored counts: an item's units fill stacks of
its ``stack_size`` in order, so the hold can never hold two part-filled stacks
of the same item.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from starbound_remastered.content.items import ItemDef, item


@dataclass(frozen=True)
class ItemStack:
    item_id: str
    count: int

    @property
    def definition(self) -> ItemDef:
        return item(self.item_id)

    @property
    def mass(self) -> float:
        return self.definition.mass * self.count


@dataclass
class Cargo:
    capacity: float = 60.0  # tonnes
    items: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("cargo capacity must be positive")
        for item_id, units in self.items.items():
            item(item_id)  # raises KeyError for unknown items
            if units < 0:
                raise ValueError("cargo units cannot be negative")

    @property
    def mass(self) -> float:
        return sum(item(i).mass * n for i, n in self.items.items())

    @property
    def free_mass(self) -> float:
        return max(0.0, self.capacity - self.mass)

    @property
    def fill(self) -> float:
        return min(1.0, self.mass / self.capacity)

    def units(self, item_id: str) -> int:
        return self.items.get(item_id, 0)

    def can_fit(self, item_id: str, units: int = 1) -> bool:
        return item(item_id).mass * units <= self.free_mass + 1e-9

    def add(self, item_id: str, units: int) -> int:
        """Store up to ``units``; returns how many fitted."""
        if units < 0:
            raise ValueError("cannot add a negative amount")
        per_unit = item(item_id).mass
        fitting = min(units, int((self.free_mass + 1e-9) // per_unit))
        if fitting > 0:
            self.items[item_id] = self.items.get(item_id, 0) + fitting
        return fitting

    def remove(self, item_id: str, units: int) -> int:
        """Take out up to ``units``; returns how many were removed."""
        if units < 0:
            raise ValueError("cannot remove a negative amount")
        taken = min(units, self.items.get(item_id, 0))
        if taken:
            left = self.items[item_id] - taken
            if left:
                self.items[item_id] = left
            else:
                del self.items[item_id]
        return taken

    def stacks(self) -> list[ItemStack]:
        """The hold as stacks: mission cargo, equipment, then resources, each by name; full stacks first."""
        out: list[ItemStack] = []
        order = {"mission": 0, "kit": 1, "equipment": 2, "resource": 3}
        for item_id in sorted(self.items, key=lambda i: (order[item(i).category], item(i).name)):
            count, size = self.items[item_id], item(item_id).stack_size
            while count > 0:
                out.append(ItemStack(item_id, min(size, count)))
                count -= size
        return out

    def total_value(self) -> int:
        return sum(item(i).value * n for i, n in self.items.items())
