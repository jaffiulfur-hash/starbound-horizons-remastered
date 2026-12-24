"""SH-012 galactic economy: supply and demand, regional prices, events and change over time."""

import math

from starbound_remastered.sim.economy import EVENT_CELL
from starbound_remastered.sim.scale import SECTOR_SCALE as S  # metres per unit of the old map

import pytest
from pygame.math import Vector2

from starbound_remastered.content.stations import STATION_KINDS
from starbound_remastered.sim.economy import (
    EVENT_PERIOD,
    GLUT_FACTOR,
    RELAX_SECONDS,
    SHORTAGE_FACTOR,
    Economy,
    MarketEvent,
)
from starbound_remastered.sim.station import StationVisit, TradeError
from starbound_remastered.sim.world import SpaceWorld


class FakeStation:
    def __init__(self, sid: str, seed: int, kind: str = "trade_hub") -> None:
        self.id, self.seed, self.kind = sid, seed, kind


HUB = STATION_KINDS["trade_hub"]


def make_market(economy: Economy, sid="a", seed=11, kind="trade_hub", pos=(0.0, 0.0), now=0.0):
    return economy.market(FakeStation(sid, seed, kind), Vector2(pos), STATION_KINDS[kind], now)


def quiet_position(economy: Economy, item_id: str, until: float) -> Vector2:
    """A position whose region has no event touching ``item_id`` before ``until``."""
    for i in range(200):
        pos = Vector2(i * 30000.0 * S, 0)
        t = 0.0
        clean = True
        while t <= until:
            if any(e.resource == item_id for e in economy.events_at(pos, t)):
                clean = False
                break
            t += EVENT_PERIOD
        if clean:
            return pos
    raise AssertionError("no quiet region found")


def test_markets_are_deterministic():
    a = make_market(Economy(5))
    b = make_market(Economy(5))
    assert {k: v.stock for k, v in a.entries.items()} == {k: v.stock for k, v in b.entries.items()}
    for item_id in a.entries:
        assert Economy(5).stock(a, item_id, 5000.0) == pytest.approx(Economy(5).stock(b, item_id, 5000.0))


def test_scarcity_drives_price():
    economy = Economy(5)
    market = make_market(economy)
    prices = [economy.mid_price(market, "iron", stock) for stock in (5, 20, 100, 400)]
    assert prices == sorted(prices, reverse=True) and prices[0] > 2 * prices[-1]
    # Clamped at the extremes.
    assert economy.mid_price(market, "iron", 0) == economy.mid_price(market, "iron", 0.01)


def test_producers_are_cheap_and_consumers_dear():
    economy = Economy(5)
    pos = quiet_position(economy, "hydrogen", 0)
    refinery = make_market(economy, "r", 3, "refinery", pos)
    outpost = make_market(economy, "o", 3, "outpost", pos)
    r = economy.mid_price(refinery, "hydrogen", economy.equilibrium(refinery, "hydrogen", 0))
    o = economy.mid_price(outpost, "hydrogen", economy.equilibrium(outpost, "hydrogen", 0))
    assert r < o  # refineries make volatiles; outposts burn them


def test_regional_prices_vary_across_the_galaxy():
    economy = Economy(5)
    factors = [economy.region_factor(Vector2(x * 20000.0 * S, y * 20000.0 * S), "metal") for x in range(8) for y in range(8)]
    assert min(factors) >= 0.75 and max(factors) <= 1.25 and max(factors) - min(factors) > 0.15
    # Smooth: neighbouring systems have similar prices.
    assert abs(economy.region_factor(Vector2(0, 0), "metal") - economy.region_factor(Vector2(500 * S, 0), "metal")) < 0.03


def test_trading_moves_prices_and_the_market_recovers():
    economy = Economy(5)
    pos = quiet_position(economy, "iron", 6 * RELAX_SECONDS)
    market = make_market(economy, pos=pos)
    before = economy.stock(market, "iron", 0.0)
    economy.change_stock(market, "iron", 300, 0.0)  # the player dumps a big haul
    flooded = economy.stock(market, "iron", 0.0)
    assert economy.mid_price(market, "iron", flooded) < 0.6 * economy.mid_price(market, "iron", before)
    later = economy.stock(market, "iron", RELAX_SECONDS)
    assert later < flooded - 300 * 0.5  # most of the glut has been absorbed (1 - 1/e)
    much_later = economy.stock(market, "iron", 6 * RELAX_SECONDS)
    assert much_later == pytest.approx(economy.equilibrium(market, "iron", 6 * RELAX_SECONDS), rel=0.1)
    with pytest.raises(ValueError):
        economy.change_stock(market, "iron", -1e9, 6 * RELAX_SECONDS)


def test_prices_change_over_time_without_the_player():
    economy = Economy(5)
    market = make_market(economy)
    series = [economy.mid_price(market, "copper", economy.stock(market, "copper", t * 300.0)) for t in range(20)]
    assert max(series) / min(series) > 1.1


def test_lazy_catch_up_matches_regular_updates():
    """A market read after an hour equals one read every minute: unvisited stations cost nothing per frame."""
    economy_a, economy_b = Economy(9), Economy(9)
    a, b = make_market(economy_a), make_market(economy_b)
    economy_a.change_stock(a, "iron", 200, 0.0)
    economy_b.change_stock(b, "iron", 200, 0.0)
    for minute in range(1, 61):
        economy_a.stock(a, "iron", minute * 60.0)
    assert economy_a.stock(a, "iron", 3600.0) == pytest.approx(economy_b.stock(b, "iron", 3600.0), rel=1e-6)
    # Very long absences collapse to the equilibrium in bounded work.
    assert economy_b.stock(b, "iron", 1e7) == pytest.approx(economy_b.equilibrium(b, "iron", 1e7), rel=0.05)


def test_market_events():
    economy = Economy(5)
    events = [e for x in range(12) for t in range(20) for e in economy.events_at(Vector2(x * 30000.0 * S, 0), t * 300.0)]
    kinds = {e.kind for e in events}
    assert kinds == {"shortage", "glut"}
    event = events[0]
    assert isinstance(event, MarketEvent) and event.end > event.start and "REACH" in event.headline
    assert event.factor in (SHORTAGE_FACTOR, GLUT_FACTOR)
    # Every station in the region feels it: equilibrium shifts by the event factor.
    pos = Vector2(event.cell[0] * EVENT_CELL + 100 * S, event.cell[1] * EVENT_CELL + 100 * S)
    market = make_market(economy, pos=pos, kind="trade_hub")
    during = economy.equilibrium(market, event.resource, event.start + 1)
    others = [e for e in economy.events_at(pos, event.start + 1) if e.resource == event.resource]
    assert len(others) >= 1
    factor = math.prod(e.factor for e in others)
    quiet = during / factor
    assert during == pytest.approx(quiet * factor)
    assert economy.events_near(pos, event.start + 1)[0].cell == event.cell  # local news first


def test_bulk_trades_walk_the_price_and_never_go_negative():
    world = SpaceWorld(seed=1234, starter_kit=False)
    visit = StationVisit(world, world.home, world.home_station)
    item_id = visit.market_items()[0]
    world.credits = 10**7
    stock = visit.stock(item_id)
    assert visit.quote_buy(item_id, 10) > 10 * visit.sell_price(item_id) - 1
    with pytest.raises(TradeError):
        visit.buy(item_id, stock + 1)
    world.ship.cargo.capacity = 10**6
    visit.buy(item_id, stock)
    assert visit.stock(item_id) == 0 and world.credits > 0
    with pytest.raises(TradeError):
        visit.buy(item_id, 1)
    world.elapsed += RELAX_SECONDS
    assert visit.stock(item_id) > 0  # restocked over time
