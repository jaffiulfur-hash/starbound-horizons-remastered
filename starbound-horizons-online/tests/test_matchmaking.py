"""Who gets matched with whom: the rules alone, without a database."""

from __future__ import annotations

import uuid

import pytest

from starbound_online.backend.config import ROOT, Geography, Progression
from starbound_online.backend.matchmaking import HostCandidate, Seeker, elect_host, find_groups, rating_window, split_teams

GEO = Geography.load(str(ROOT / "config" / "countries.toml"))


def seek(size=1, country="IS", waited=30.0, rating=1200.0, strict=False, wide=False, fill=True, **rtts) -> Seeker:
    return Seeker(uuid.uuid4(), tuple(uuid.uuid4() for _ in range(size)), country, strict, wide, fill, rating, waited,
                  rtts or {"local-a": 20.0, "sim-b": 60.0})


def test_crews_stay_together():
    crew, a, b = seek(2), seek(), seek()
    (group,) = find_groups("heist", [a, crew, b], GEO)
    assert set(crew.accounts) in [set(t) for t in group.teams] and [len(t) for t in group.teams] == [2, 2]


def test_two_and_two_never_makes_a_team_of_three():
    assert find_groups("heist", [seek(2), seek(1), seek(2)], GEO)[0].teams.__len__() == 2
    assert find_groups("heist", [seek(2), seek(1)], GEO) == []


def test_your_own_country_comes_first():
    me = seek(waited=60, wide=True)
    near = [seek(waited=5), seek(waited=4), seek(waited=3)]
    far = [seek(country="ZZ", waited=50, wide=True) for _ in range(3)]
    groups = find_groups("heist", [me, *far, *near], GEO)
    assert {s.country for s in groups[0].seekers} == {"IS"} and not groups[0].widened


def test_countries_only_mix_when_everyone_agreed():
    base = [seek(wide=True), seek(country="ZZ", wide=True), seek(wide=True)]
    assert find_groups("heist", [*base, seek(country="ZZ", wide=True)], GEO)[0].widened
    assert find_groups("heist", [*base, seek(country="ZZ", wide=False)], GEO) == []
    assert find_groups("heist", [*base, seek(country="ZZ", wide=True, strict=True)], GEO) == []


def test_a_strict_neighbour_does_not_stand_in_the_way():
    wide = [seek(2, wide=True), seek(country="ZZ", wide=True), seek(country="ZZ", wide=True)]
    (group,) = find_groups("heist", [seek(strict=True), *wide], GEO)
    assert {s.id for s in group.seekers} == {s.id for s in wide}


def test_an_odd_pilot_does_not_keep_two_crews_apart():
    a, b, odd = seek(2, waited=50), seek(2, waited=10), seek(1, waited=40)
    (group,) = find_groups("heist", [a, odd, b], GEO)
    assert {s.id for s in group.seekers} == {a.id, b.id}


def test_a_mixed_match_goes_where_the_worst_line_is_best():
    a = seek(wide=True, **{"local-a": 10, "sim-b": 90})
    b = seek(country="ZZ", wide=True, **{"local-a": 200, "sim-b": 20})
    (group,) = find_groups("heist_1v1", [a, b], GEO)
    assert group.region == "sim-b"


def test_blocked_pilots_are_kept_apart():
    a, b = seek(), seek()
    x, y = a.accounts[0], b.accounts[0]
    assert find_groups("heist_1v1", [a, b], GEO, {(min(x, y), max(x, y))}) == []


def test_ranked_looks_wider_the_longer_it_waits():
    close = [seek(waited=5, rating=r) for r in (1200, 1210, 1220, 1500)]
    assert find_groups("ranked", close, GEO) == []
    assert rating_window(5) < 300 < rating_window(30)
    assert len(find_groups("ranked", [seek(waited=30, rating=r) for r in (1200, 1210, 1220, 1500)], GEO)) == 1


def test_ranked_teams_are_balanced():
    seekers = tuple(seek(rating=r) for r in (1500, 1300, 1280, 1100))
    a, b = split_teams(seekers, 2)
    assert sorted(s.rating for s in a) in ([1100, 1500], [1280, 1300])


def test_a_crew_without_strangers_flies_at_once_and_others_wait_to_fill():
    assert len(find_groups("blackout", [seek(3, fill=False, waited=0)], GEO)) == 1
    assert find_groups("blackout", [seek(1, fill=False)], GEO) == []  # one can't fly it alone
    assert find_groups("blackout", [seek(waited=2), seek(waited=1)], GEO) == []
    assert len(find_groups("blackout", [seek(waited=15), seek(waited=1)], GEO)[0].teams[0]) == 2
    assert len(find_groups("blackout", [seek(2, waited=1), seek(2, waited=1)], GEO)) == 1  # full: no reason to wait
    assert len(find_groups("blackout_solo", [seek(waited=0)], GEO)) == 1


def test_nobody_is_in_two_groups():
    seekers = [seek(size=1 + i % 2, waited=i) for i in range(41)]
    seen = [a for g in find_groups("heist", seekers, GEO) for s in g.seekers for a in s.accounts]
    assert len(seen) == len(set(seen)) >= 40


def test_choosing_a_host():
    assert elect_host([HostCandidate(0, 80), HostCandidate(1, 20), HostCandidate(2, 40)]) == 1
    assert elect_host([HostCandidate(0, 20, loss=0.2), HostCandidate(1, 60)]) == 1
    assert elect_host([HostCandidate(0, 20, cpu=9), HostCandidate(1, 60)]) == 1
    assert elect_host([HostCandidate(0, 20, drops=3), HostCandidate(1, 60)]) == 1
    assert elect_host([HostCandidate(0, 20, relay_ok=False), HostCandidate(1, 60)]) == 1
    assert elect_host([HostCandidate(1, 30), HostCandidate(0, 30)]) == 0
    assert elect_host([HostCandidate(0, 5, cpu=50)]) is None


def test_levels_and_mistakes_in_the_data_files(tmp_path):
    p = Progression.load(str(ROOT / "config" / "progression.toml"))
    assert [p.level(x) for x in (0, 199, 200, 499, 500, 5400, 6599, 6600)] == [1, 1, 2, 2, 3, 10, 10, 11]
    bad = tmp_path / "countries.toml"
    bad.write_text('[[region]]\nid="a"\nname="A"\nprobe_url="x"\n[[country]]\ncode="IS"\nname="Iceland"\nregion="b"\n')
    with pytest.raises(ValueError, match="isn't there"):
        Geography.load(str(bad))


def test_a_long_queue_is_sorted_out_quickly():
    import time
    seekers = [seek(size=1 + (i % 3 == 0), waited=i % 90, rating=1000 + i % 400, wide=i % 2 == 0, country="IS" if i % 5 else "ZZ") for i in range(400)]
    start = time.perf_counter()
    groups = find_groups("ranked", seekers, GEO)
    assert len(groups) > 60 and time.perf_counter() - start < 3
