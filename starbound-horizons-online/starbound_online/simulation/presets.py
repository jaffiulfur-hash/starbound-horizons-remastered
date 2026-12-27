"""The presets a match can be made from, and how to build the world for one."""

from __future__ import annotations

from dataclasses import dataclass

from .blackout import BlackoutWorld
from .heist import HeistWorld
from .world import PilotSpec, World


@dataclass(frozen=True)
class Preset:
    key: str
    name: str
    mode: str
    teams: int
    team_size: int
    min_pilots: int
    authority: str  # "peer": a pilot hosts; "worker": a dedicated worker is in charge
    rewards: bool  # whether a verified result can pay out
    blurb: str

    @property
    def seats(self) -> int:
        return self.teams * self.team_size


PRESETS = {p.key: p for p in (
    Preset("blackout_solo", "Blackout Run: solo route", "blackout", 1, 1, 1, "peer", True,
           "The same storm with fewer raiders and one emergency restart."),
    Preset("blackout", "Blackout Run", "blackout", 1, 4, 2, "peer", True,
           "Up to four pilots. Rescue research pods, then leave, or stay for more."),
    Preset("heist", "Signal Heist", "heist", 2, 2, 4, "peer", True, "Casual 2v2. Three deliveries win."),
    Preset("heist_1v1", "Signal Heist: 1v1 practice", "heist", 2, 1, 2, "peer", False,
           "Practice for two. Never counts towards records or rank."),
    Preset("ranked", "Ranked Signal Heist", "heist", 2, 2, 4, "worker", True,
           "Competitive 2v2 on a dedicated server, with equal equipment budgets."),
)}


def make_world(preset: str, seed: int, roster: list[PilotSpec]) -> World:
    kind = BlackoutWorld if PRESETS[preset].mode == "blackout" else HeistWorld
    return kind(seed=seed, roster=roster, preset=preset)
