"""Spacecraft survival systems (SH-010): fuel, power, hull, shields and oxygen.

Pure simulation; ``SpaceWorld.step`` feeds it each fixed step and acts on the
returned events.

* **Fuel** burns while the main drive, reverse thrusters or brakes work (the
  engine's ``fuel_use`` scales it). Turning is free. With an empty tank the
  drive cuts out.
* **Power** comes from the reactor at a steady rate, plus extra near stars
  (solar). It is used by life support, the mining laser, shield regeneration
  and the refinery. At zero the laser stops and shields stop regenerating.
  Life support then runs on a separate emergency cell.
* **Hull** takes damage from collisions above a safe speed, and from heat
  close to stars. Shields soak damage first. At zero hull the ship is lost.
* **Shields** regenerate after a few seconds without damage, using power.
* **Oxygen** is used by the crew in flight. It is topped up from water ice in
  the hold by electrolysis, and fully on breathable worlds. When it runs out
  the crew has a short grace period before passing out.
* **Closed-loop life support** (in the Solar System, where flights run on the
  real clock: ``SystemsInput.closed_loop``) recycles the cabin air the way a
  real station's does: carbon dioxide is scrubbed and reduced, water recovered
  and split back into oxygen. It recovers ``CLOSED_LOOP_RECOVERY`` of what the
  crew breathes, so a full tank lasts about 12 hours instead of 15 minutes,
  and costs ``CLOSED_LOOP_POWER``. With no power the loop stops and the tank
  drains at the full rate.

**Emergency systems:**

* A sealed **reserve fuel tank** opens automatically, once, when the main tank
  runs dry.
* The **refinery** turns hydrogen or methane ice in the hold into fuel, and
  water ice into oxygen, automatically when either runs low.
* **Gas-giant scooping** fills the tank while skimming a gas giant's cloud
  tops.
* **Field repairs** patch the hull using metal ore from the hold.
* A **rescue tug** brings a stranded or wrecked ship home, at the cost of its
  cargo.

**Warnings** go out at 25% ("low") and 10% ("critical") for every resource,
and early when the current burn would empty fuel or oxygen within a minute.
"""

from __future__ import annotations

import math

from dataclasses import dataclass

# --- Tunables --------------------------------------------------------------------------------------------

BASE_FUEL = 100.0
BASE_ENERGY = 100.0
BASE_HULL = 100.0
BASE_SHIELD = 40.0
BASE_OXYGEN = 100.0
RESERVE_FUEL = 15.0

FUEL_THRUST = 0.6  # per second at full main thrust
FUEL_REVERSE = 0.35
FUEL_BRAKE = 0.25
SCOOP_RATE = 3.0  # fuel per second while skimming a gas giant

REACTOR_OUTPUT = 2.5  # power per second
SOLAR_MAX = 3.0  # extra power per second right next to a star
SOLAR_FULL = 2.0  # insolation (solar constants) at which the panels give their full output (Venus's orbit)
LIFE_SUPPORT_POWER = 0.3
LASER_POWER = 3.0  # per second while firing
SHIELD_POWER_PER_POINT = 0.5
REFINERY_POWER = 1.0  # per second while converting

SAFE_IMPACT_SPEED = 35.0  # px/s: bumps below this do no damage
IMPACT_DAMAGE = 0.35  # hull per px/s above the safe speed (a full-speed crash: ~70, shields take the first 40)
STAR_HEAT_INSOLATION = 400.0  # solar constants where the hull starts to heat (0.05 AU from the Sun)
STAR_SURFACE_INSOLATION = 46_000.0  # a Sun-like star's surface, where the damage peaks
STAR_HEAT_DAMAGE = 9.0  # hull per second at the surface
#: Standoff the autopilot keeps from a star's surface: at least this many star radii, and always where its
#: light is at most half the heating threshold (``star_standoff``).
STAR_HEAT_RADII = 12.0


def star_standoff(star) -> float:  # type: ignore[no-untyped-def]
    """Metres from a star's surface that the autopilot keeps (warp exits, keep-at-range): clear of the heat."""
    from starbound_remastered.core.units import AU
    from starbound_remastered.sim.universe.planets import STAR_LUMINOSITY

    lit = AU * math.sqrt(STAR_LUMINOSITY.get(star.star_class, 1.0) / (STAR_HEAT_INSOLATION / 2))
    return max(STAR_HEAT_RADII * star.radius, lit - star.radius)

SHIELD_DELAY = 4.0  # seconds after damage before shields regenerate
SHIELD_REGEN = 6.0  # per second

OXYGEN_USE = BASE_OXYGEN / 900.0  # a full tank lasts 15 minutes
OXYGEN_GRACE = 30.0  # seconds without oxygen before the crew passes out
#: Share of the crew's oxygen the closed loop recovers. The ISS's system recovers about 98% of its water
#: (2023); the rest (vented methane from carbon dioxide reduction, leaks) is made up from the tank.
CLOSED_LOOP_RECOVERY = 0.98
CLOSED_LOOP_POWER = 0.4  # power per second while recycling (scrubbers, Sabatier reactor, electrolysis)

REFINE_SECONDS = 1.5  # per unit converted
FUEL_FROM = {"hydrogen": 8.0, "methane_ice": 6.0}
OXYGEN_FROM = {"water_ice": 20.0}
REFINE_FUEL_BELOW = 0.3
REFINE_OXYGEN_BELOW = 0.5

REPAIR_METALS = ("iron", "nickel", "titanium")
REPAIR_UNITS = 4  # metal units per repair
REPAIR_AMOUNT = 20.0  # hull per repair
REPAIR_SECONDS = 4.0
REPAIR_MAX_SPEED = 20.0

LOW, CRITICAL = 0.25, 0.10
WARNING_ORDER = ("", "soon", "low", "critical", "empty")
EARLY_WARNING_SECONDS = 60.0


# --- Events ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SystemWarning:
    system: str  # fuel | energy | hull | shield | oxygen
    level: str  # low | critical | empty | soon (projected to run out within a minute)


@dataclass(frozen=True)
class HullDamaged:
    amount: float  # after shields
    absorbed: float  # taken by the shields
    source: str  # collision | heat


@dataclass(frozen=True)
class ReserveTapped:
    amount: float


@dataclass(frozen=True)
class Refined:
    item_id: str
    product: str  # fuel | oxygen
    amount: float


@dataclass(frozen=True)
class RepairFinished:
    amount: float


@dataclass(frozen=True)
class RepairRefused:
    reason: str


@dataclass(frozen=True)
class ShipLost:
    cause: str  # "hull" | "oxygen"


SurvivalEvent = (SystemWarning | HullDamaged | ReserveTapped | Refined | RepairFinished | RepairRefused | ShipLost)


@dataclass
class Gauge:
    value: float
    capacity: float

    @property
    def fraction(self) -> float:
        return 0.0 if self.capacity <= 0 else max(0.0, min(1.0, self.value / self.capacity))

    @property
    def empty(self) -> bool:
        return self.value <= 1e-9

    def add(self, amount: float) -> float:
        """Add (or with a negative amount, remove) and clamp; returns the change actually applied."""
        before = self.value
        self.value = max(0.0, min(self.capacity, self.value + amount))
        return self.value - before

    def resize(self, capacity: float) -> None:
        self.capacity = capacity
        self.value = min(self.value, capacity)


@dataclass
class SystemsInput:
    """What the ship did this step, for consumption."""

    thrusting: bool = False
    reversing: bool = False
    braking: bool = False
    effort: float | None = None  # share of the main drive's output used (Newtonian flight); else the flags
    laser_firing: bool = False
    impacts: tuple[float, ...] = ()  # impact speeds this step
    insolation: float = 0.0  # starlight at the ship, in solar constants (1 = at Earth)
    scooping: bool = False
    breathable: bool = False
    closed_loop: bool = False  # the ship recycles its air (the Solar System, on the real clock)


class ShipSystems:
    def __init__(self, fuel_capacity: float = BASE_FUEL, energy_capacity: float = BASE_ENERGY,
                 hull_capacity: float = BASE_HULL, shield_capacity: float = BASE_SHIELD,
                 oxygen_capacity: float = BASE_OXYGEN, fuel_use: float = 1.0) -> None:
        self.fuel = Gauge(fuel_capacity, fuel_capacity)
        self.energy = Gauge(energy_capacity, energy_capacity)
        self.hull = Gauge(hull_capacity, hull_capacity)
        self.shield = Gauge(shield_capacity, shield_capacity)
        self.oxygen = Gauge(oxygen_capacity, oxygen_capacity)
        self.fuel_use = fuel_use
        self.shield_regen = 1.0  # multiplier from the shield upgrade (SH-013)
        self.reserve_fuel = RESERVE_FUEL  # sealed until the main tank runs dry
        self.refinery_enabled = True
        self.since_damage = SHIELD_DELAY
        self.suffocation = 0.0  # seconds without oxygen
        self.repair_timer = 0.0  # > 0 while a field repair is under way
        self.refine_timer = 0.0
        self.lost = False
        self.fuel_rate = 0.0  # last step's net fuel change per second (for projections)
        self.energy_rate = 0.0
        self.oxygen_rate = -OXYGEN_USE  # last step's net oxygen change per second (warnings, the HUD)
        self.recycling = False  # the closed loop ran in the last step
        self.recycler_down = False  # the closed loop was wanted but had no power
        self._warned: dict[str, str] = {}  # current level per gauge (for the HUD)
        self._announced: dict[str, str] = {}  # highest level announced since the gauge last recovered

    def gauges(self) -> dict[str, Gauge]:
        return {"fuel": self.fuel, "energy": self.energy, "hull": self.hull, "shield": self.shield,
                "oxygen": self.oxygen}

    # Capabilities ----------------------------------------------------------------------------------
    @property
    def can_thrust(self) -> bool:
        return not self.fuel.empty

    @property
    def can_fire_laser(self) -> bool:
        return not self.energy.empty

    @property
    def repairing(self) -> bool:
        return self.repair_timer > 0

    def stranded(self, cargo) -> bool:  # type: ignore[no-untyped-def]
        """No fuel, no reserve and nothing in the hold to refine into fuel."""
        return self.fuel.empty and self.reserve_fuel <= 0 and not any(cargo.units(i) for i in FUEL_FROM)

    def configure(self, fuel_capacity: float, energy_capacity: float, shield_capacity: float, fuel_use: float,
                  shield_regen: float = 1.0) -> None:
        """Apply equipment and upgrades (keeps current levels, clamped to the new capacities)."""
        self.fuel.resize(fuel_capacity)
        self.energy.resize(energy_capacity)
        self.shield.resize(shield_capacity)
        self.fuel_use = fuel_use
        self.shield_regen = shield_regen

    def restore(self) -> None:
        """Everything full and healthy (rescue tug, later station services)."""
        for gauge in self.gauges().values():
            gauge.value = gauge.capacity
        self.reserve_fuel = RESERVE_FUEL
        self.suffocation = 0.0
        self.repair_timer = 0.0
        self.lost = False
        self.since_damage = SHIELD_DELAY
        self._warned.clear()
        self._announced.clear()

    # Damage -----------------------------------------------------------------------------------------
    def damage(self, amount: float, source: str) -> HullDamaged | None:
        if amount <= 0:
            return None
        absorbed = min(self.shield.value, amount)
        self.shield.add(-absorbed)
        rest = amount - absorbed
        self.hull.add(-rest)
        self.since_damage = 0.0
        self.repair_timer = 0.0  # interrupted
        return HullDamaged(rest, absorbed, source)

    @staticmethod
    def impact_damage(speed: float) -> float:
        return max(0.0, speed - SAFE_IMPACT_SPEED) * IMPACT_DAMAGE

    @staticmethod
    def solar_power(insolation: float) -> float:
        """Panel output: proportional to the starlight, full from ``SOLAR_FULL`` solar constants."""
        return SOLAR_MAX * min(1.0, max(0.0, insolation) / SOLAR_FULL)

    @staticmethod
    def heat_damage(insolation: float) -> float:
        """Hull damage per second from starlight: from ``STAR_HEAT_INSOLATION`` (about 9 solar radii from a
        Sun-like star) rising to the full rate at its surface, on a log scale of the light."""
        if insolation <= STAR_HEAT_INSOLATION:
            return 0.0
        f = math.log(insolation / STAR_HEAT_INSOLATION) / math.log(STAR_SURFACE_INSOLATION / STAR_HEAT_INSOLATION)
        return STAR_HEAT_DAMAGE * min(1.0, f) ** 2

    # Repairs --------------------------------------------------------------------------------------------
    def start_repair(self, cargo, speed: float) -> RepairRefused | None:  # type: ignore[no-untyped-def]
        if self.repairing:
            return RepairRefused("REPAIR ALREADY UNDER WAY")
        if self.hull.value >= self.hull.capacity - 0.5:
            return RepairRefused("HULL IS INTACT")
        if speed > REPAIR_MAX_SPEED:
            return RepairRefused("SLOW DOWN TO REPAIR")
        if sum(cargo.units(m) for m in REPAIR_METALS) < REPAIR_UNITS:
            return RepairRefused(f"NEED {REPAIR_UNITS} METAL ORE (IRON, NICKEL OR TITANIUM)")
        left = REPAIR_UNITS
        for metal in REPAIR_METALS:
            left -= cargo.remove(metal, left)
        self.repair_timer = REPAIR_SECONDS
        return None

    # Step -------------------------------------------------------------------------------------------------
    def step(self, dt: float, inp: SystemsInput, cargo) -> list[SurvivalEvent]:  # type: ignore[no-untyped-def]
        events: list[SurvivalEvent] = []
        if self.lost:
            return events
        fuel_before, energy_before, oxygen_before = self.fuel.value, self.energy.value, self.oxygen.value

        # Fuel.
        burn = 0.0
        if inp.effort is not None:
            burn = FUEL_THRUST * inp.effort
        else:
            if inp.thrusting:
                burn += FUEL_THRUST
            elif inp.reversing:
                burn += FUEL_REVERSE
            if inp.braking:
                burn += FUEL_BRAKE
        self.fuel.add(-burn * self.fuel_use * dt)
        if inp.scooping:
            self.fuel.add(SCOOP_RATE * dt)
        if self.fuel.empty and self.reserve_fuel > 0:
            self.fuel.add(self.reserve_fuel)
            events.append(ReserveTapped(self.reserve_fuel))
            self.reserve_fuel = 0.0

        # Power.
        self.energy.add((REACTOR_OUTPUT + self.solar_power(inp.insolation) - LIFE_SUPPORT_POWER) * dt)
        if inp.laser_firing:
            self.energy.add(-LASER_POWER * dt)

        # Damage.
        for speed in inp.impacts:
            hit = self.damage(self.impact_damage(speed), "collision")
            if hit:
                events.append(hit)
        heat = self.heat_damage(inp.insolation) * dt
        if heat > 0:
            hit = self.damage(heat, "heat")
            if hit:
                events.append(hit)
        self.since_damage += dt

        # Shields regenerate after a pause, paid for with power.
        if self.since_damage >= SHIELD_DELAY and self.shield.value < self.shield.capacity and not self.energy.empty:
            want = min(SHIELD_REGEN * self.shield_regen * dt, self.shield.capacity - self.shield.value)
            affordable = min(want, self.energy.value / SHIELD_POWER_PER_POINT)
            self.shield.add(affordable)
            self.energy.add(-affordable * SHIELD_POWER_PER_POINT)

        # Oxygen: the tank, or the closed loop while it has power.
        self.recycling = inp.closed_loop and not inp.breathable and not self.energy.empty
        self.recycler_down = inp.closed_loop and not inp.breathable and not self.recycling
        if inp.breathable:
            self.oxygen.value = self.oxygen.capacity
        elif self.recycling:
            self.energy.add(-CLOSED_LOOP_POWER * dt)
            self.oxygen.add(-OXYGEN_USE * (1.0 - CLOSED_LOOP_RECOVERY) * dt)
        else:
            self.oxygen.add(-OXYGEN_USE * dt)

        # Refinery (an emergency system: runs on its own when fuel or oxygen is low).
        self._refine(dt, cargo, events)

        # Field repair.
        if self.repair_timer > 0:
            self.repair_timer -= dt
            if self.repair_timer <= 0:
                self.repair_timer = 0.0
                events.append(RepairFinished(self.hull.add(REPAIR_AMOUNT)))

        # Loss conditions.
        if self.oxygen.empty:
            self.suffocation += dt
        else:
            self.suffocation = 0.0
        if self.hull.empty:
            self.lost = True
            events.append(ShipLost("hull"))
        elif self.suffocation >= OXYGEN_GRACE:
            self.lost = True
            events.append(ShipLost("oxygen"))

        self.fuel_rate = (self.fuel.value - fuel_before) / dt if dt > 0 else 0.0
        self.energy_rate = (self.energy.value - energy_before) / dt if dt > 0 else 0.0
        if dt > 0:
            self.oxygen_rate = (self.oxygen.value - oxygen_before) / dt
        self._warnings(events)
        return events

    def idle(self, seconds: float) -> None:
        """Time passing while the ship is landed: power and shields recover; the crew is outside in suits."""
        self.energy.add(REACTOR_OUTPUT * seconds)
        self.shield.add(SHIELD_REGEN * self.shield_regen * seconds)
        self.since_damage = SHIELD_DELAY

    def _refine(self, dt: float, cargo, events: list[SurvivalEvent]) -> None:  # type: ignore[no-untyped-def]
        if not self.refinery_enabled or self.energy.empty:
            self.refine_timer = 0.0
            return
        job: tuple[str, str, float] | None = None
        if self.fuel.fraction < REFINE_FUEL_BELOW:
            job = next(((i, "fuel", a) for i, a in FUEL_FROM.items() if cargo.units(i)), None)
        if job is None and self.oxygen.fraction < REFINE_OXYGEN_BELOW:
            job = next(((i, "oxygen", a) for i, a in OXYGEN_FROM.items() if cargo.units(i)), None)
        if job is None:
            self.refine_timer = 0.0
            return
        self.energy.add(-REFINERY_POWER * dt)
        self.refine_timer += dt
        if self.refine_timer >= REFINE_SECONDS:
            self.refine_timer = 0.0
            item_id, product, amount = job
            if cargo.remove(item_id, 1):
                (self.fuel if product == "fuel" else self.oxygen).add(amount)
                events.append(Refined(item_id, product, amount))

    def _warnings(self, events: list[SurvivalEvent]) -> None:
        for name, gauge in self.gauges().items():
            if name == "shield":
                continue  # shields come and go; the HUD shows them, no alarms
            level = ""
            if gauge.empty:
                level = "empty"
            elif gauge.fraction <= CRITICAL:
                level = "critical"
            elif gauge.fraction <= LOW:
                level = "low"
            elif name in ("fuel", "oxygen"):
                rate = self.fuel_rate if name == "fuel" else self.oxygen_rate
                if rate < 0 and gauge.value / -rate < EARLY_WARNING_SECONDS:
                    level = "soon"
            # Announce each level once; re-arm only after a real recovery, so a gauge hovering
            # around a threshold (or the burn rate flickering with the throttle) doesn't spam.
            announced = self._announced.get(name, "")
            if WARNING_ORDER.index(level) > WARNING_ORDER.index(announced):
                events.append(SystemWarning(name, level))
                self._announced[name] = level
            elif gauge.fraction > LOW + 0.1:
                self._announced[name] = level
            self._warned[name] = level

    def alerts(self) -> list[tuple[str, str]]:
        """Current (system, level) warnings for the HUD, most severe first."""
        order = {"empty": 0, "critical": 1, "low": 2, "soon": 3}
        return sorted(((s, lv) for s, lv in self._warned.items() if lv), key=lambda a: order[a[1]])
