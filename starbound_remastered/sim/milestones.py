"""Which milestones a flight has reached, the ship's paint, and the counts behind them.

Everything is counted from what the world already keeps, so an old save gets what it has earned on its first check. Only
the hostiles destroyed and the paint in use are new."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from starbound_remastered.content.milestones import MILESTONES, Milestone
from starbound_remastered.content.paints import DEFAULT_PAINT, PAINTS, STARTING_PAINTS


def _found(category: str) -> Callable[[Any], int]:
    return lambda w: len(w.journal.by_category(category))


def _landings(world: Any) -> int:
    session = world.sol
    return len({*world.planet_landings, *(world.sol_history.get("landings") or ()),
                *(session.landings if session is not None else ())})


def _all_chapters(world: Any) -> int:
    from starbound_remastered.content.story import CHAPTERS

    return int(len(set(world.story.completed)) >= len(CHAPTERS))


MEASURES: dict[str, Callable[[Any], int]] = {
    "systems": _found("system"),
    "worlds": _found("world"),
    "sites": _found("poi"),
    "structures": _found("structure"),
    "contacts": _found("civilisation"),
    "landings": _landings,
    "missions": lambda w: w.missions.completed,
    "side_quests": lambda w: w.sidequests.completed,
    "ore": lambda w: w.mining.cut,
    "rigs": lambda w: len(w.rigs.rigs),
    "kills": lambda w: w.milestones.kills,
    "upgrades": lambda w: sum(w.upgrades.tiers.values()),
    "chapters": lambda w: len(set(w.story.completed)),
    "all_chapters": _all_chapters,
    "frontier": lambda w: w.frontier.mission,
    "heritage": lambda w: len(w.frontier.visited),
    "modules": lambda w: len(w.frontier.built),
    "contracts": lambda w: w.frontier.contracts_done,
}


@dataclass
class MilestoneLog:
    done: dict[str, float] = field(default_factory=dict)  # milestone id -> game time
    kills: int = 0
    paint: str = DEFAULT_PAINT

    def progress(self, world: Any, milestone: Milestone) -> int:
        if milestone.id in self.done:
            return milestone.goal
        return min(milestone.goal, MEASURES[milestone.measure](world))

    def check(self, world: Any) -> list[Milestone]:
        """Pay for every milestone reached since the last check; returns them."""
        new = [m for m in MILESTONES if m.id not in self.done and self.progress(world, m) >= m.goal]
        for m in new:
            self.done[m.id] = world.elapsed
            world.credits += m.credits
        return new

    def unlocked(self, paint: str) -> bool:
        return paint in STARTING_PAINTS or any(m.paint == paint and m.id in self.done for m in MILESTONES)

    def set_paint(self, paint: str) -> bool:
        if paint not in PAINTS or not self.unlocked(paint):
            return False
        self.paint = paint
        return True

    def to_dict(self) -> dict[str, Any]:
        return {"done": dict(self.done), "kills": self.kills, "paint": self.paint}

    @classmethod
    def from_dict(cls, data: Any) -> "MilestoneLog":
        """Older saves have none; anything unknown is left out."""
        if not isinstance(data, dict):
            return cls()
        known = {m.id for m in MILESTONES}
        log = cls({str(k): float(v) for k, v in (data.get("done") or {}).items() if k in known},
                  max(0, int(data.get("kills", 0))))
        log.set_paint(str(data.get("paint", DEFAULT_PAINT)))
        return log


def paint_source(paint: str) -> Milestone | None:
    """The milestone that gives a paint."""
    return next((m for m in MILESTONES if m.paint == paint), None)
