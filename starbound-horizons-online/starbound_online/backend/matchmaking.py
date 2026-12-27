"""Who plays whom. Nothing here touches the database, so every rule can be tested directly."""

from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass, field

from ..simulation.presets import PRESETS
from .config import Geography


@dataclass(frozen=True)
class Seeker:
    """A queue ticket: one pilot, or a crew that stays together."""

    id: uuid.UUID
    accounts: tuple[uuid.UUID, ...]
    country: str
    strict: bool
    wide: bool  # everyone in it agreed to play further afield
    fill: bool
    rating: float
    waited: float  # seconds
    rtts: dict[str, float] = field(default_factory=dict)  # region -> the crew's worst

    @property
    def size(self) -> int:
        return len(self.accounts)


@dataclass(frozen=True)
class Group:
    seekers: tuple[Seeker, ...]
    teams: tuple[tuple[uuid.UUID, ...], ...]  # accounts by team
    country: str
    region: str
    widened: bool


UNKNOWN_RTT = 250.0


def rating_window(waited: float) -> float:
    return 100 + 10 * waited


def regions_for(seeker: Seeker, geo: Geography) -> tuple[str, ...]:
    country = geo.countries[seeker.country]
    return (country.region, *country.wider) if seeker.wide and not seeker.strict else (country.region,)


def choose_region(seekers: tuple[Seeker, ...], geo: Geography) -> str | None:
    """One country: its own region. Several: the region all of them accept where the worst line is best."""
    if len({s.country for s in seekers}) == 1:
        return geo.countries[seekers[0].country].region
    if any(s.strict or not s.wide for s in seekers):
        return None  # a pool is never broadened without everyone's say
    shared = set.intersection(*(set(regions_for(s, geo)) for s in seekers))
    return min(sorted(shared), key=lambda r: max(s.rtts.get(r, UNKNOWN_RTT) for s in seekers), default=None)


def split_teams(seekers: tuple[Seeker, ...], team_size: int) -> tuple[tuple[Seeker, ...], tuple[Seeker, ...]] | None:
    """Two even teams with no crew broken up, their ratings as close as they can be."""
    best, best_gap = None, 1e18
    for n in range(1, len(seekers)):
        for side in itertools.combinations(range(len(seekers)), n):
            a = tuple(seekers[i] for i in side)
            b = tuple(s for i, s in enumerate(seekers) if i not in side)
            if sum(s.size for s in a) != team_size or sum(s.size for s in b) != team_size:
                continue
            gap = abs(sum(s.rating * s.size for s in a) - sum(s.rating * s.size for s in b)) / team_size
            if gap < best_gap:
                best, best_gap = (a, b), gap
    return best


def find_groups(preset_key: str, waiting: list[Seeker], geo: Geography, blocked: set[tuple[uuid.UUID, uuid.UUID]] = frozenset(),  # type: ignore[assignment]
                fill_seconds: float = 12) -> list[Group]:
    """Longest wait first; for each, its own country before anywhere else, then the closest rating."""
    preset = PRESETS[preset_key]
    ranked = preset.authority == "worker"
    left = sorted(waiting, key=lambda s: (-s.waited, s.id.int))
    groups = []
    while left:
        anchor = left.pop(0)
        if preset.teams == 1 and (not anchor.fill or anchor.size == preset.seats) and anchor.size >= preset.min_pilots:
            groups.append(Group((anchor,), (anchor.accounts,), anchor.country, geo.countries[anchor.country].region, False))
            continue
        if preset.teams == 1 and not anchor.fill:
            continue
        others = [s for s in left if s.fill or preset.teams == 2]
        others.sort(key=lambda s: (s.country != anchor.country, abs(s.rating - anchor.rating) if ranked else 0, -s.waited))
        picked = [anchor]
        for other in others:
            trial = (*picked, other)
            if sum(s.size for s in trial) > preset.seats or choose_region(trial, geo) is None:
                continue
            if any((min(a, b), max(a, b)) in blocked for s in picked for a in s.accounts for b in other.accounts):
                continue
            if ranked and any(abs(s.rating - other.rating) > min(rating_window(s.waited), rating_window(other.waited)) for s in picked):
                continue
            picked.append(other)
        total = sum(s.size for s in picked)
        seekers = tuple(picked)
        if preset.teams == 2:
            sides = split_teams(seekers, preset.team_size) if total == preset.seats else None
            if sides is None:
                continue
            teams = tuple(tuple(a for s in side for a in s.accounts) for side in sides)
        else:
            if total < preset.min_pilots or (total < preset.seats and anchor.waited < fill_seconds):
                continue
            teams = (tuple(a for s in seekers for a in s.accounts),)
        region = choose_region(seekers, geo)
        assert region is not None
        for s in picked[1:]:
            left.remove(s)
        groups.append(Group(seekers, teams, anchor.country, region, len({s.country for s in seekers}) > 1))
    return groups


@dataclass(frozen=True)
class HostCandidate:
    slot: int
    rtt: float  # ms to the match's region: every pilot's line meets there, so it stands in for the distance to the rest
    loss: float = 0.0  # 0..1
    drops: int = 0
    cpu: float = 1.0  # ms for one simulated tick; a tick lasts 33
    relay_ok: bool = True
    online: bool = True


def host_score(c: HostCandidate) -> float:
    """Lower is better: milliseconds, with the rest converted into them."""
    return c.rtt + 600 * c.loss + 40 * min(5, c.drops) + 12 * max(0.0, c.cpu - 1.0) + (0 if c.relay_ok else 500)


def elect_host(candidates: list[HostCandidate]) -> int | None:
    able = [c for c in candidates if c.online and c.cpu < 12]
    return min(able, key=lambda c: (host_score(c), c.slot)).slot if able else None
