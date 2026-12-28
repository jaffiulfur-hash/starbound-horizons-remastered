"""Paint jobs for the player's ship: its hull, its grey parts and its livery stripes. Some come with the ship; the
others are rewards of milestones (``content.milestones``)."""

from __future__ import annotations

from dataclasses import dataclass

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Paint:
    id: str
    name: str
    hull: RGB
    trim: RGB
    stripe: RGB


DEFAULT_PAINT = "survey"
STARTING_PAINTS = ("survey", "glacier", "ember")
PAINTS: dict[str, Paint] = {p.id: p for p in (
    Paint("survey", "Survey White", (228, 232, 238), (168, 176, 188), (246, 150, 40)),
    Paint("glacier", "Glacier", (196, 220, 236), (120, 150, 176), (40, 120, 220)),
    Paint("ember", "Ember", (190, 62, 40), (96, 84, 84), (250, 200, 90)),
    Paint("pathfinder", "Pathfinder Blue", (34, 72, 140), (120, 140, 170), (240, 236, 220)),
    Paint("verdant", "Verdant", (44, 110, 78), (118, 134, 120), (226, 214, 150)),
    Paint("courier", "Courier Red", (206, 30, 44), (210, 212, 216), (245, 245, 245)),
    Paint("prospector", "Prospector", (236, 168, 28), (58, 60, 66), (28, 28, 32)),
    Paint("midnight", "Midnight", (24, 26, 34), (48, 52, 64), (200, 40, 48)),
    Paint("aurora", "Aurora", (70, 40, 110), (110, 96, 150), (60, 230, 190)),
    Paint("selene", "Selene Grey", (138, 140, 146), (226, 226, 222), (255, 196, 84)),
    Paint("apollo", "Apollo Gold", (206, 150, 60), (40, 40, 44), (236, 236, 232)),
    Paint("laureate", "Laureate Gold", (212, 160, 60), (240, 232, 214), (60, 30, 90)),
)}
