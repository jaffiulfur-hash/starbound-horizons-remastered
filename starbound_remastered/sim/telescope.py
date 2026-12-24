"""The ship's telescope (SHR-015): aim, magnification, simulated exposures, identification, tracking, the
catalogue, the discovery log and a pulsar's light curve.

The telescope looks out from the ship along ``aim`` (a unit vector in the ecliptic frame) with a field of view
``BASE_FOV / magnification``. Its *exposure* is a long exposure processed as astronomers process them: the sky's
diffuse background (the Milky Way's glow, which a thousandfold exposure would turn white) is subtracted, so
the exposure multiplies the light of the deep-sky objects over a sky that stays at the eye's level; the faint
galaxies and nebulae, their outer disks and filaments, come out of the dark. (Stars are drawn as the eye sees
them: a real long exposure would saturate them and show many fainter ones that the bundled catalogue and the
generated field stars do not reach.) The images are rendered by the game, not taken from observatories: the
view is labelled SIMULATED IMAGE.

Identification picks what lies nearest the centre of the field among the bodies of the system the ship is in,
the deep-sky objects (``sim.dso``), the catalogue stars (``sim.catalogue``, seen from the ship with parallax)
and the stars of other systems (``sim.sol.systems``). The first time an object of the deep sky, a named star or
another system's star is identified it goes into the journal (``SpaceWorld.record_sol_observation``).

The aperture is 0.5 m: its diffraction limit, 1.22 λ/D = 0.28 arcsec at 550 nm, sets the highest useful
magnification (``MAGNIFICATIONS``), where a screen pixel is about that size at 1080p.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from starbound_remastered.core.units import AU, LIGHT_YEAR, PARSEC
from starbound_remastered.sim import astro, dso

Vec3 = tuple[float, float, float]

BASE_FOV = 60.0  # degrees at 1x
MAGNIFICATIONS = (1, 4, 16, 64, 256, 1024, 4096)
#: Exposure: light gathered relative to the dark-adapted eye (the eye's own is 1). Ten times brings a galaxy's
#: mean surface brightness (about 22 mag/arcsec²) to mid-grey; a hundred times the faintest objects here (the
#: Horsehead's IC 434, 24 mag/arcsec²).
EXPOSURES = (1, 3, 10, 30, 100, 300, 1000)
APERTURE_M = 0.5
SLEW_RATE = 1.2  # field widths per second at full stick
IDENTIFY_HOLD = 1.0  # seconds an object must stay identified to be logged
#: The Vela pulsar's optical pulse: two peaks 0.42 of a turn apart (Gouiffès 1998), as Gaussians in phase.
PULSE_PEAKS = ((0.0, 0.035, 1.0), (0.42, 0.06, 0.65))
LIGHT_CURVE_BINS = 64


def diffraction_limit_arcsec(wavelength: float = 550e-9) -> float:
    return math.degrees(1.22 * wavelength / APERTURE_M) * 3600.0


def spectral_class(bv: float) -> str:
    """An approximate spectral class from the B-V colour index (main sequence; Pecaut & Mamajek 2013)."""
    if not math.isfinite(bv):
        return "?"
    for limit, cls in ((-0.30, "O"), (-0.02, "B"), (0.30, "A"), (0.58, "F"), (0.81, "G"), (1.40, "K")):
        if bv < limit:
            return cls
    return "M"


def pulse_profile(phase: float) -> float:
    """The pulsar's relative brightness at a rotation phase (0..1)."""
    total = 0.02
    for centre, width, height in PULSE_PEAKS:
        d = (phase - centre + 0.5) % 1.0 - 0.5
        total += height * math.exp(-0.5 * (d / width) ** 2)
    return total


@dataclass
class Identification:
    kind: str  # body, star, dso, system star
    key: str  # what tracking follows: body id, "hip:<index>", dso id, system body id
    name: str
    rows: tuple[tuple[str, str], ...]
    separation: float  # radians from the centre of the field
    log: str = ""  # the journal category when it is worth logging ("" when not)


@dataclass
class Telescope:
    active: bool = False
    aim: Vec3 = (1.0, 0.0, 0.0)  # ecliptic unit vector
    zoom_index: int = 2
    exposure_index: int = 0
    tracking: str = ""  # the key of the object followed ("" when free)
    identified: Identification | None = None
    held: float = 0.0
    logged: set = field(default_factory=set)
    light_curve: list = field(default_factory=lambda: [0.0] * LIGHT_CURVE_BINS)
    curve_counts: list = field(default_factory=lambda: [0] * LIGHT_CURVE_BINS)
    captures: int = 0

    @property
    def magnification(self) -> int:
        return MAGNIFICATIONS[self.zoom_index]

    @property
    def exposure(self) -> int:
        return EXPOSURES[self.exposure_index]

    @property
    def fov_degrees(self) -> float:
        return BASE_FOV / self.magnification

    def zoom(self, step: int) -> None:
        self.zoom_index = max(0, min(len(MAGNIFICATIONS) - 1, self.zoom_index + step))

    def expose(self, step: int) -> None:
        self.exposure_index = max(0, min(len(EXPOSURES) - 1, self.exposure_index + step))

    def slew(self, yaw: float, pitch: float, dt: float) -> None:
        """Turn the aim by stick inputs (-1..1), at a rate proportional to the field of view. Slewing by hand
        stops tracking."""
        if not yaw and not pitch:
            return
        self.tracking = ""
        rate = math.radians(self.fov_degrees) * SLEW_RATE * dt
        a = np.asarray(self.aim, dtype=np.float64)
        pole = np.array([0.0, 0.0, 1.0])
        east = np.cross(pole, a)
        if np.linalg.norm(east) < 1e-9:
            east = np.array([0.0, 1.0, 0.0])
        east /= np.linalg.norm(east)
        north = np.cross(a, east)
        a = a + east * (-yaw * rate) + north * (pitch * rate)
        a /= np.linalg.norm(a)
        self.aim = (float(a[0]), float(a[1]), float(a[2]))

    def point_at(self, direction: Vec3) -> None:
        n = math.sqrt(sum(c * c for c in direction)) or 1.0
        self.aim = (direction[0] / n, direction[1] / n, direction[2] / n)

    # Identification -------------------------------------------------------------------------------------------
    def identify(self, session: Any, cat: Any) -> Identification | None:
        """What is nearest the centre of the field (within a few pixels at 1080p, or inside a body's disc)."""
        aim = self.aim
        px = math.radians(self.fov_degrees) / 1080.0
        reach = 12.0 * px
        observer = session.observer_pc()
        best: Identification | None = None

        def better(sep: float) -> bool:
            return best is None or sep < best.separation

        # Bodies of this system.
        from starbound_remastered.sim.sol.bodies import BY_ID

        ship = session.ship.pos
        for k, b in session.snapshot.bodies.items():
            rel = (b.pos[0] - ship[0], b.pos[1] - ship[1], b.pos[2] - ship[2])
            d = math.sqrt(sum(c * c for c in rel))
            if d <= 0:
                continue
            sep = _angle(aim, rel, d)
            body = BY_ID[k]
            radius = math.asin(min(1.0, body.radius / d))
            if sep <= radius + reach and better(sep):
                best = Identification("body", k, body.name, self._body_rows(session, body, d), sep,
                                      "star" if body.stellar and session.system != "sol" else "")
        # Deep-sky objects.
        aim_eq = astro.ecliptic_to_equatorial(aim)
        hit = dso.nearest(aim_eq, observer, reach)
        if hit is not None and better(hit[1]):
            obj = hit[0]
            best = Identification("dso", obj.id, obj.name, self._dso_rows(obj, observer), hit[1], "dso")
        # Catalogue stars, seen from here.
        if cat is not None:
            dirs, mags = cat.seen_from(observer)
            dots = dirs @ np.asarray(aim_eq, dtype=np.float64)
            i = int(np.argmax(dots))
            sep = math.acos(max(-1.0, min(1.0, float(dots[i]))))
            if sep <= reach and better(sep):
                best = Identification("star", f"hip:{i}", cat.label(i), self._star_rows(cat, i, observer,
                                                                                        float(mags[i])), sep,
                                      "star" if i in cat.names else "")
        # Other systems' stars the catalogue lacks.
        from starbound_remastered.sim.sol import systems

        for sys in systems.SYSTEMS.values():
            if sys.id == session.system or sys.kind == "galaxy":  # a galaxy system isn't in the Milky Way
                continue
            rel = tuple(sys.position_pc[i] - observer[i] for i in range(3))
            d = math.sqrt(sum(c * c for c in rel))
            if d <= 0:
                continue
            sep = _angle(aim_eq, rel, d)
            if sep <= reach and better(sep):
                first = systems.bodies_of(sys.id)[0]
                best = Identification("system star", first.id, sys.name, self._system_rows(sys, d), sep, "star")
        return best

    def step(self, session: Any, world: Any, cat: Any, dt: float) -> None:
        """Follow the tracked object, identify what is centred, log first identifications, and fold the pulsar's
        light into its light curve."""
        if not self.active:
            return
        if self.tracking:
            d = self.direction_of(session, cat, self.tracking)
            if d is not None:
                self.point_at(d)
        found = self.identify(session, cat)
        if found is None or self.identified is None or found.key != self.identified.key:
            self.held = 0.0
        else:
            self.held += dt
        self.identified = found
        if found is not None and found.log and self.held >= IDENTIFY_HOLD and found.key not in self.logged:
            self.logged.add(found.key)
            if world is not None:
                world.record_sol_observation(found.name, found.kind)
        self._photometry(session, found)

    def _photometry(self, session: Any, found: Identification | None) -> None:
        from starbound_remastered.sim.sol.bodies import BY_ID

        if found is None or found.kind != "body" or BY_ID[found.key].kind != "neutron star":
            return
        b = BY_ID[found.key]
        # The rotation phase now, from the body's spin (its prime meridian angle).
        period = abs(b.rotation_hours) * 3600.0
        phase = (session.t / period) % 1.0 if period > 0 else 0.0
        k = int(phase * LIGHT_CURVE_BINS) % LIGHT_CURVE_BINS
        self.light_curve[k] += pulse_profile(phase)
        self.curve_counts[k] += 1

    def curve(self) -> list[float]:
        """The folded light curve so far (relative brightness per phase bin; 0 where unsampled)."""
        return [v / c if c else 0.0 for v, c in zip(self.light_curve, self.curve_counts)]

    def track(self) -> str:
        """Lock onto what is identified (or let go). Returns the object's name or ``""``."""
        if self.tracking:
            self.tracking = ""
            return ""
        if self.identified is None:
            return ""
        self.tracking = self.identified.key
        return self.identified.name

    def direction_of(self, session: Any, cat: Any, key: str) -> Vec3 | None:
        """Where an object is from the ship (ecliptic unit vector), for tracking and the catalogue."""
        from starbound_remastered.sim.sol import systems

        observer = session.observer_pc()
        if key in session.snapshot.bodies:
            p = session.snapshot[key].pos
            s = session.ship.pos
            return _unit((p[0] - s[0], p[1] - s[1], p[2] - s[2]))
        if key.startswith("hip:") and cat is not None:
            dirs, _ = cat.seen_from(observer)
            return astro.equatorial_to_ecliptic(tuple(float(x) for x in dirs[int(key[4:])]))
        if key in dso.BY_ID:
            seen = dso.seen_from(dso.BY_ID[key], observer)
            return astro.equatorial_to_ecliptic(seen[0]) if seen else None
        sys_id = systems.SYSTEM_OF.get(key)
        if sys_id is not None:
            pos = systems.SYSTEMS[sys_id].position_pc
            return astro.equatorial_to_ecliptic(_unit(tuple(pos[i] - observer[i] for i in range(3))))
        return None

    # Rows ----------------------------------------------------------------------------------------------------
    @staticmethod
    def _body_rows(session: Any, b: Any, d: float) -> tuple[tuple[str, str], ...]:
        from starbound_remastered.core.units import distance as fmt

        rows = [("Type", b.kind), ("Distance", fmt(d))]
        if b.stellar and b.star_class:
            rows.append(("Spectral class", b.surface if b.kind != "neutron star" else "neutron star"))
        if b.temperature:
            rows.append(("Temperature", f"{b.temperature:,.0f} K"))
        rows.append(("Radius", f"{b.radius / 1000:,.0f} km"))
        rows.extend(b.facts[:4])
        return tuple(rows)

    @staticmethod
    def _dso_rows(obj: dso.DeepSkyObject, observer: Vec3) -> tuple[tuple[str, str], ...]:
        dist = math.dist(obj.position_pc, observer)
        rows = [("Type", obj.kind), ("Catalogue", obj.designation), ("Distance", distance_ly(dist * PARSEC))]
        if obj.v_mag < 90:
            rows.append(("Surface brightness", f"{obj.surface_brightness:.1f} mag/arcsec²"))
        rows.extend(obj.facts[:3])
        return tuple(rows)

    @staticmethod
    def _star_rows(cat: Any, i: int, observer: Vec3, mag: float) -> tuple[tuple[str, str], ...]:
        rec = cat.records[i]
        bv = float(rec["ci"])
        rows = [("Catalogue", cat.label(i) if i not in cat.names else f"HIP {int(rec['hip'])}" if rec["hip"] else "HYG"),
                ("Apparent magnitude", f"{mag:.2f}"), ("Spectral class (from B-V)", spectral_class(bv))]
        if math.isfinite(bv):
            rows.append(("Temperature (from B-V)", f"{astro.bv_to_temperature(bv):,.0f} K"))
        d = float(rec["dist"])
        if d > 0:
            here = astro.radec_to_vector(math.radians(float(rec["ra"])), math.radians(float(rec["dec"])))
            dist = math.dist(tuple(c * d for c in here), observer)
            rows.append(("Distance", distance_ly(dist * PARSEC)))
        return tuple(rows)

    @staticmethod
    def _system_rows(sys: Any, d_pc: float) -> tuple[tuple[str, str], ...]:
        from starbound_remastered.sim.sol import systems

        first = systems.bodies_of(sys.id)[0]
        rows = [("System", sys.name), ("Distance", distance_ly(d_pc * PARSEC))]
        if first.stellar and first.surface:
            rows.append(("Spectral class", first.surface))
        if first.temperature:
            rows.append(("Temperature", f"{first.temperature:,.0f} K"))
        return tuple(rows)


def distance_ly(metres: float) -> str:
    """Distances to the stars: AU near, then light years (and parsecs)."""
    if metres < 0.05 * LIGHT_YEAR:
        return f"{metres / AU:,.1f} AU"
    ly = metres / LIGHT_YEAR
    if ly < 10_000:
        return f"{ly:,.2f} ly ({metres / PARSEC:,.2f} pc)"
    return f"{ly / 1e6:,.2f} million ly" if ly >= 1e6 else f"{ly:,.0f} ly ({metres / PARSEC / 1000:,.2f} kpc)"


def _angle(a: Vec3, b, n: float) -> float:  # type: ignore[no-untyped-def]
    c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / n
    return math.acos(max(-1.0, min(1.0, c)))


def _unit(v) -> Vec3:  # type: ignore[no-untyped-def]
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    return (v[0] / n, v[1] / n, v[2] / n)
