"""The star systems the 6DOF ship can fly in (SHR-016, SHR-017): the Solar System and real destinations in
the Milky Way, reached by the interstellar drive.

Every system has a place in the Galaxy (J2000 right ascension, declination and distance from the Sun) and its
bodies' motion about its barycentre. The session's frame is always one system's barycentre, with the
ecliptic J2000 axes, so physics, rendering and the HUD treat every system alike; the Solar System's bodies
come from :mod:`sim.sol.ephemeris`, the others from the orbits here.

**Orbits.** Binary stars follow their published *visual orbits*: period, semi-major axis (converted from
arcseconds with the system's distance), eccentricity, inclination, position angle of the node and argument
of periastron in the plane of the sky (Thiele-Innes), placed about the barycentre by mass. Planets orbit their
star; where the orbit's orientation is unmeasured (radial-velocity planets) the inclination and node are
assumed and the body's facts say so. Close-in planets are tidally locked (``Rotation.model == "locked"``):
the same face looks at the star.

Where the bundled catalogue (HYG) holds a destination's star, the system sits at the catalogue's position and
distance, so the star drawn on the sky from afar and the system the ship arrives in agree; the catalogue's
stars that the system draws as bodies are listed in ``hips`` and left out of its sky.

Sources (numbers quoted, not derived, unless marked as assumed):

* α Centauri A/B: Akeson et al. 2021 (AJ 162, 14) orbit; Kervella et al. 2017 masses and radii.
* Proxima Centauri and its planets b and d: Faria et al. 2022 (A&A 658, A115); radius Boyajian et al. 2012.
* Barnard's Star b: González Hernández et al. 2024 (A&A 690, A79).
* Sirius A/B: Bond et al. 2017 (ApJ 840, 70). Procyon A/B: Bond et al. 2015 (ApJ 813, 106).
* ε Eridani and ε Eridani b: Llop-Sayson et al. 2021 (AJ 162, 181).
* TRAPPIST-1 and its seven planets: Agol et al. 2021 (PSJ 2, 1).
* Arcturus: Ramírez & Allende Prieto 2011 (ApJ 743, 135). Betelgeuse: Joyce et al. 2020 (ApJ 902, 63).
* Gaia BH1: El-Badry et al. 2023 (MNRAS 518, 1057). Cygnus X-1: Miller-Jones et al. 2021 (Science 371,
  1046) and Orosz et al. 2011. The Vela pulsar: Dodson et al. 2003 (ApJ 596, 1137), ATNF catalogue.

Planet radii given as "estimated" follow the mass-radius relation of Chen & Kipping 2017 (R ∝ M^0.279 below
two Earth masses) from the minimum mass; unknown neutron-star radii use the canonical 12 km.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_remastered.core.units import AU, C, G, GM_SUN, PARSEC, SOLAR_LUMINOSITY, SOLAR_RADIUS
from starbound_remastered.sim import astro
from starbound_remastered.sim.sol import ephemeris
from starbound_remastered.sim.sol.bodies import BY_ID, Body, Rotation, field_body
from starbound_remastered.sim.sol.ephemeris import DAY, BodyState, Vec3

EARTH_RADIUS = 6_371_000.0
EARTH_GM = 3.986_004_418e14
JUPITER_RADIUS = 71_492_000.0
JUPITER_GM = 1.266_865_34e17
J2000_JD = 2_451_545.0


def year_to_jd(year: float) -> float:
    """A decimal Julian-epoch year as a Julian date."""
    return J2000_JD + (year - 2000.0) * 365.25


def jd_to_t(jd: float) -> float:
    """A Julian date as the game clock (TT seconds since J2000)."""
    return (jd - J2000_JD) * DAY


def schwarzschild_radius(gm: float) -> float:
    return 2.0 * gm / (C * C)


@dataclass(frozen=True)
class SkyOrbit:
    """A body's orbit about ``primary``: period, relative semi-major axis, eccentricity, and the orientation in
    the plane of the sky (inclination, position angle of the ascending node from north through east, argument
    of periastron), with the time of periastron. ``binary``: the two orbit their common barycentre (stars);
    otherwise the body orbits the primary's centre (planets, whose reflex motion is left out)."""

    primary: str
    period_days: float
    a_au: float
    e: float
    i_deg: float
    node_deg: float
    peri_deg: float
    tp_jd: float
    binary: bool = False


@dataclass(frozen=True)
class StarSystem:
    id: str
    name: str
    ra_deg: float
    dec_deg: float
    dist_pc: float
    bodies: tuple[str, ...]  # body ids, the primary first
    orbits: dict[str, SkyOrbit] = field(default_factory=dict)
    #: Where the interstellar drive drops out, from the barycentre: gravity there is below the drive's limit
    #: (``session.VOYAGE_GRAVITY_LIMIT``), so a ship can leave from where it arrived.
    arrival_au: float = 1.0
    hips: tuple[int, ...] = ()  # the bundled catalogue's stars that are this system's
    kind: str = "star"  # for the map: star, binary, planetary, black hole, pulsar, giant, supergiant
    blurb: str = ""
    #: Visual extinction by interstellar dust between the Sun and the system (mag): the far systems lie
    #: behind dust (Cygnus X-1: Orosz et al. 2011; Gaia BH1: El-Badry et al. 2023; Vela: Mignani et al.).
    #: Spread evenly along the line, so an observer part-way sees that share of it.
    extinction_v: float = 0.0

    @property
    def los(self) -> Vec3:
        """The unit vector from the Sun towards the system (equatorial)."""
        return astro.radec_to_vector(math.radians(self.ra_deg), math.radians(self.dec_deg))

    @property
    def position_pc(self) -> Vec3:
        """Where the system is, from the Sun (equatorial, parsecs)."""
        d = self.los
        return (d[0] * self.dist_pc, d[1] * self.dist_pc, d[2] * self.dist_pc)

    @property
    def position_ecliptic(self) -> Vec3:
        """Where the system is, from the Sun (ecliptic, metres)."""
        e = astro.equatorial_to_ecliptic(self.position_pc)
        return (e[0] * PARSEC, e[1] * PARSEC, e[2] * PARSEC)

    @property
    def primary(self) -> Body:
        return BY_ID[self.bodies[0]]


# Building bodies ------------------------------------------------------------------------------------------------
def _sky_axes(ra_deg: float, dec_deg: float) -> tuple[Vec3, Vec3, Vec3]:
    """North, east and away-from-the-Sun unit vectors at a place on the sky (equatorial)."""
    a, d = math.radians(ra_deg), math.radians(dec_deg)
    north = (-math.sin(d) * math.cos(a), -math.sin(d) * math.sin(a), math.cos(d))
    east = (-math.sin(a), math.cos(a), 0.0)
    los = (math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d))
    return north, east, los


def orbit_normal(system_ra: float, system_dec: float, o: SkyOrbit) -> Vec3:
    """The orbit's angular-momentum direction (equatorial unit vector)."""
    north, east, los = _sky_axes(system_ra, system_dec)
    i, node = math.radians(o.i_deg), math.radians(o.node_deg)
    # The in-plane directions at arguments of latitude 0 and 90° (Thiele-Innes), then their cross product.
    p0 = _plane_point(north, east, los, i, node, 0.0)
    p1 = _plane_point(north, east, los, i, node, math.pi / 2)
    n = (p0[1] * p1[2] - p0[2] * p1[1], p0[2] * p1[0] - p0[0] * p1[2], p0[0] * p1[1] - p0[1] * p1[0])
    return astro.normalize(n)


def _plane_point(north: Vec3, east: Vec3, los: Vec3, i: float, node: float, u: float) -> Vec3:
    """The unit vector at argument of latitude ``u`` in an orbit of inclination ``i`` and node ``node`` (sky
    plane: x north, y east, z away from the observer)."""
    x = math.cos(u) * math.cos(node) - math.sin(u) * math.sin(node) * math.cos(i)
    y = math.cos(u) * math.sin(node) + math.sin(u) * math.cos(node) * math.cos(i)
    z = math.sin(u) * math.sin(i)
    return tuple(x * north[k] + y * east[k] + z * los[k] for k in range(3))  # type: ignore[return-value]


def _pole_rotation(normal_eq: Vec3, period_days: float, w0: float = 0.0, model: str = "") -> Rotation:
    ra, dec = astro.vector_to_radec(normal_eq)
    w_rate = 360.0 / period_days if period_days else 0.0
    return Rotation(math.degrees(ra) % 360.0, math.degrees(dec), w0, w_rate, model=model)


def _star(id_: str, name: str, system: str, spectral: str, star_class: str, mass_sun: float, radius_sun: float,
          teff: float, lum_sun: float, abs_mag: float, rotation_days: float, pole: Vec3, kind: str = "star",
          facts: tuple[tuple[str, str], ...] = (), surface: str = "") -> Body:
    gm = GM_SUN * mass_sun
    r = radius_sun * SOLAR_RADIUS
    fact_rows = (("Spectral type", spectral), ("Mass", f"{mass_sun:g} M☉"),
                 ("Radius", f"{radius_sun:g} R☉" if radius_sun >= 0.05 else f"{r / 1000:,.0f} km"),
                 ("Temperature", f"{teff:,.0f} K"), ("Luminosity", f"{lum_sun:g} L☉")) + facts
    material = "white dwarf" if kind == "white dwarf" else "star"
    return Body(id_, name, kind, gm, gm / G, r, r, gm / (r * r), rotation_days * 24.0, 0.0,
                _pole_rotation(pole, rotation_days), 0.0, abs_mag, surface or spectral, None, None, parent="",
                temperature=teff, material=material, facts=fact_rows, luminosity=lum_sun * SOLAR_LUMINOSITY,
                star_class=star_class, abs_mag=abs_mag, system=system)


def _compact(id_: str, name: str, system: str, kind: str, mass_sun: float, radius_m: float, pole: Vec3,
             spin_s: float, facts: tuple[tuple[str, str], ...], abs_mag: float = 99.0, teff: float = 0.0,
             lum_w: float = 0.0) -> Body:
    gm = GM_SUN * mass_sun
    return Body(id_, name, kind, gm, gm / G, radius_m, radius_m, gm / (radius_m * radius_m), spin_s / 3600.0,
                0.0, _pole_rotation(pole, spin_s / DAY), 0.0, abs_mag, kind, None, None, parent="", temperature=teff,
                material=kind, facts=facts, luminosity=lum_w, star_class="D" if lum_w else "", abs_mag=abs_mag,
                system=system)


def _planet(id_: str, name: str, system: str, host: str, kind: str, mass_earth: float, radius_earth: float,
            albedo: float, temperature: float, material: str, normal: Vec3, period_days: float,
            facts: tuple[tuple[str, str], ...], locked: bool = True, surface: str = "") -> Body:
    gm = EARTH_GM * mass_earth
    r = EARTH_RADIUS * radius_earth
    # V(1,0) of a Lambert sphere of this size and geometric albedo, lit by the Sun; other stars' light is
    # scaled by their V luminosity where the magnitude is used (``planet_magnitude``).
    v10 = -26.74 - 2.5 * math.log10(albedo * (r / AU) ** 2)
    rot = _pole_rotation(normal, period_days, model="locked" if locked else "")
    return Body(id_, name, kind, gm, gm / G, r, r, gm / (r * r), period_days * 24.0, 0.0, rot, albedo, v10,
                surface or "Unknown: only the mass (and for transiting planets the radius) is measured", None,
                None, parent=host, temperature=temperature, material=material, facts=facts, system=system)


# The systems ---------------------------------------------------------------------------------------------------
SOL = StarSystem("sol", "Solar System", 0.0, 0.0, 0.0, ("sun",), kind="planetary",
                 blurb="The Sun, eight planets, dwarf planets, the Kuiper belt and the Oort cloud.")


def _system(sys: StarSystem, bodies: list[Body]) -> StarSystem:
    for b in bodies:
        BY_ID[b.id] = b
    return sys


def _build() -> dict[str, StarSystem]:
    out: dict[str, StarSystem] = {"sol": SOL}

    # α Centauri A and B (Rigil Kentaurus, Toliman).
    ra, dec, d = 219.91148, -60.83397, 1.3248
    ab = SkyOrbit("alpha-cen-a", 79.762 * 365.25, 17.4930 * d, 0.51947, 79.243, 205.073, 231.519,
                  year_to_jd(1955.5944), binary=True)
    n = orbit_normal(ra, dec, ab)
    out["alpha-centauri"] = _system(StarSystem(
        "alpha-centauri", "Alpha Centauri A and B", ra, dec, d, ("alpha-cen-a", "alpha-cen-b"), {"alpha-cen-b": ab},
        arrival_au=40.0, hips=(71683, 71681), kind="binary",
        blurb="The nearest Sun-like stars: a G2 and a K1 dwarf on an 80-year orbit, 11 to 35 AU apart."), [
        _star("alpha-cen-a", "Rigil Kentaurus", "alpha-centauri", "G2 V", "G", 1.0788, 1.2175, 5790.0, 1.5059, 4.38,
              22.0, n, facts=(("Also known as", "Alpha Centauri A"),)),
        _star("alpha-cen-b", "Toliman", "alpha-centauri", "K1 V", "K", 0.9092, 0.8591, 5260.0, 0.4981, 5.71, 36.0, n,
              facts=(("Also known as", "Alpha Centauri B"),)),
    ])

    # Proxima Centauri and its planets (the orbits' orientation is unmeasured: inclination and node assumed).
    ra, dec, d = 217.42895, -62.67949, 1.3020
    pb = SkyOrbit("proxima", 11.18418, 0.04856, 0.02, 60.0, 0.0, 0.0, 2_458_000.0)
    pd = SkyOrbit("proxima", 5.12338, 0.02885, 0.0, 60.0, 0.0, 0.0, 2_458_000.0)
    n = orbit_normal(ra, dec, pb)
    assumed = (("Orbit orientation", "assumed (inclination unknown)"), ("Mass", "minimum (m sin i)"))
    out["proxima"] = _system(StarSystem(
        "proxima", "Proxima Centauri", ra, dec, d, ("proxima", "proxima-b", "proxima-d"),
        {"proxima-b": pb, "proxima-d": pd}, arrival_au=0.12, kind="planetary",
        blurb="The nearest star to the Sun: a flaring red dwarf 13,000 AU from Alpha Centauri A and B, with an "
              "Earth-mass planet in its habitable zone."), [
        _star("proxima", "Proxima Centauri", "proxima", "M5.5 Ve", "M", 0.1221, 0.1542, 3042.0, 0.00155, 15.53, 83.0,
              n, facts=(("Flares", "frequent: a flare star"), ("From Alpha Cen A/B", "about 13,000 AU"))),
        _planet("proxima-b", "Proxima Centauri b", "proxima", "proxima", "terrestrial", 1.07, 1.07 ** 0.279, 0.3,
                234.0, "exo-rock", n, 11.18418,
                (("Orbit", "0.0486 AU, 11.19 days"), ("Mass", "1.07 Earth masses (minimum)"),
                 ("Radius", "estimated from the mass"), ("Equilibrium temperature", "about 234 K")) + assumed[:1]),
        _planet("proxima-d", "Proxima Centauri d", "proxima", "proxima", "terrestrial", 0.26, 0.26 ** 0.279, 0.3,
                360.0, "exo-rock", n, 5.12338,
                (("Orbit", "0.0289 AU, 5.12 days"), ("Mass", "0.26 Earth masses (minimum)"),
                 ("Radius", "estimated from the mass")) + assumed[:1]),
    ])

    # Barnard's Star.
    ra, dec, d = 269.45208, 4.69339, 1.8282
    bb = SkyOrbit("barnard", 3.1542, 0.0229, 0.0, 60.0, 0.0, 0.0, 2_459_000.0)
    n = orbit_normal(ra, dec, bb)
    out["barnard"] = _system(StarSystem(
        "barnard", "Barnard's Star", ra, dec, d, ("barnard", "barnard-b"), {"barnard-b": bb}, arrival_au=0.11,
        kind="planetary",
        blurb="An old, quiet red dwarf with the largest proper motion of any star: 10.4 arcseconds a year."), [
        _star("barnard", "Barnard's Star", "barnard", "M4 V", "M", 0.162, 0.1869, 3223.0, 0.0034, 13.21, 145.0, n,
              facts=(("Proper motion", "10.4″ per year"), ("Age", "about 10 billion years"))),
        _planet("barnard-b", "Barnard b", "barnard", "barnard", "terrestrial", 0.37, 0.37 ** 0.279, 0.3, 400.0,
                "exo-rock", n, 3.1542,
                (("Orbit", "0.0229 AU, 3.15 days"), ("Mass", "0.37 Earth masses (minimum)"),
                 ("Radius", "estimated from the mass"), ("Orbit orientation", "assumed (inclination unknown)"))),
    ])

    # Sirius A and the white dwarf Sirius B.
    ra, dec, d = 101.28722, -16.71612, 2.6371
    sab = SkyOrbit("sirius-a", 50.1284 * 365.25, 7.4957 * d, 0.59142, 136.336, 45.400, 149.161,
                   year_to_jd(1994.5715), binary=True)
    n = orbit_normal(ra, dec, sab)
    out["sirius"] = _system(StarSystem(
        "sirius", "Sirius A and B", ra, dec, d, ("sirius-a", "sirius-b"), {"sirius-b": sab}, arrival_au=45.0,
        hips=(32349,), kind="binary",
        blurb="The brightest star in Earth's night sky, an A1 dwarf, and its white dwarf companion: a star's "
              "mass packed into a body the size of the Earth."), [
        _star("sirius-a", "Sirius A", "sirius", "A1 V", "A", 2.063, 1.711, 9940.0, 25.4, 1.42, 5.4, n),
        _star("sirius-b", "Sirius B", "sirius", "DA2 (white dwarf)", "D", 1.018, 0.0081, 25_000.0, 0.056, 11.18,
              1.0, n, kind="white dwarf",
              facts=(("Density", "about 2.4 tonnes per cm³ on average"), ("Surface gravity", "about 4×10⁶ m/s²"),
                     ("Rotation", "unknown (assumed one day)")),
              surface="Degenerate carbon-oxygen interior under a thin hydrogen atmosphere"),
    ])

    # Procyon A and the white dwarf Procyon B.
    ra, dec, d = 114.82549, 5.22499, 3.5142
    pab = SkyOrbit("procyon-a", 40.840 * 365.25, 4.3075 * d, 0.40, 31.1, 97.3, 92.2, year_to_jd(1967.97),
                   binary=True)
    n = orbit_normal(ra, dec, pab)
    out["procyon"] = _system(StarSystem(
        "procyon", "Procyon A and B", ra, dec, d, ("procyon-a", "procyon-b"), {"procyon-b": pab}, arrival_au=35.0,
        hips=(37279,), kind="binary",
        blurb="An F5 subgiant leaving the main sequence and a cool white dwarf."), [
        _star("procyon-a", "Procyon A", "procyon", "F5 IV-V", "F", 1.478, 2.048, 6530.0, 6.93, 2.66, 23.0, n),
        _star("procyon-b", "Procyon B", "procyon", "DQZ (white dwarf)", "D", 0.592, 0.01234, 7740.0, 0.00049, 13.0,
              1.0, n, kind="white dwarf", facts=(("Rotation", "unknown (assumed one day)"),),
              surface="Degenerate interior under a helium atmosphere with carbon"),
    ])

    # ε Eridani and its giant planet.
    ra, dec, d = 53.23272, -9.45826, 3.2161
    eb = SkyOrbit("epsilon-eridani", 2692.0, 3.53, 0.07, 78.81, 0.0, 47.0, year_to_jd(2008.47))
    n = orbit_normal(ra, dec, eb)
    # Its belts (``sim.sol.belts``): an asteroid field in each, on the planet's plane (the game's clumps).
    fi = SkyOrbit("epsilon-eridani", math.sqrt(2.7 ** 3 / 0.82) * 365.25, 2.7, 0.03, 78.81, 0.0, 120.0,
                  year_to_jd(2003.0))
    fo = SkyOrbit("epsilon-eridani", math.sqrt(69.0 ** 3 / 0.82) * 365.25, 69.0, 0.02, 78.81, 0.0, 300.0,
                  year_to_jd(1800.0))
    assumed_belt = "the belt's numbers are unmeasured (assumed)"
    out["epsilon-eridani"] = _system(StarSystem(
        "epsilon-eridani", "ε Eridani", ra, dec, d,
        ("epsilon-eridani", "epsilon-eridani-b", "field-eps-inner", "field-eps-outer"),
        {"epsilon-eridani-b": eb, "field-eps-inner": fi, "field-eps-outer": fo}, arrival_au=6.0, hips=(16537,),
        kind="planetary",
        blurb="A young, active K dwarf with a Jupiter-like planet and two dusty debris belts."), [
        field_body("field-eps-inner", "Ran Inner Field", "ε Eridani's warm inner belt", None,
                   parent="epsilon-eridani", system="epsilon-eridani", note=assumed_belt),
        field_body("field-eps-outer", "Ran Outer Field", "ε Eridani's cold outer ring", None,
                   parent="epsilon-eridani", system="epsilon-eridani", note=assumed_belt),
        _star("epsilon-eridani", "Ran", "epsilon-eridani", "K2 V", "K", 0.82, 0.735, 5084.0, 0.32, 6.19, 11.4, n,
              facts=(("Also known as", "ε Eridani"), ("Age", "400-800 million years"))),
        _planet("epsilon-eridani-b", "AEgir", "epsilon-eridani", "epsilon-eridani", "gas giant", 0.66 * 317.83,
                JUPITER_RADIUS / EARTH_RADIUS, 0.5, 110.0, "exo-giant", n, 2692.0,
                (("Also known as", "ε Eridani b"), ("Orbit", "3.53 AU, 7.4 years"),
                 ("Mass", "0.66 Jupiter masses"), ("Radius", "assumed one Jupiter radius"),
                 ("Node", "assumed")), locked=False,
                surface="Hydrogen and helium; its look is unknown and shown as a cool giant's bands"),
    ])

    # TRAPPIST-1: seven transiting Earth-sized planets (radii and masses measured; the orbits are edge-on as
    # seen from the Sun, the node's position angle is unknown and assumed).
    ra, dec, d = 346.62234, -5.04128, 12.467
    rows = (("b", 1.510826, 0.01154, 1.116, 1.374, 400.0), ("c", 2.421937, 0.01580, 1.097, 1.308, 342.0),
            ("d", 4.049219, 0.02227, 0.788, 0.388, 288.0), ("e", 6.101013, 0.02925, 0.920, 0.692, 251.0),
            ("f", 9.207540, 0.03849, 1.045, 1.039, 219.0), ("g", 12.352446, 0.04683, 1.129, 1.321, 199.0),
            ("h", 18.772866, 0.06189, 0.755, 0.326, 173.0))
    orbits = {f"trappist-1{k}": SkyOrbit("trappist-1", p, a, 0.0, 89.7, 0.0, 0.0, 2_457_000.0 + j * 0.37)
              for j, (k, p, a, *_rest) in enumerate(rows)}
    n = orbit_normal(ra, dec, orbits["trappist-1b"])
    planets = [_planet(f"trappist-1{k}", f"TRAPPIST-1{k}", "trappist-1", "trappist-1", "terrestrial", m, rad, 0.3,
                       teq, "exo-rock", n, p,
                       (("Orbit", f"{a:.4f} AU, {p:.2f} days"), ("Radius", f"{rad:.3f} Earth radii (transits)"),
                        ("Mass", f"{m:.3f} Earth masses (transit timing)"), ("Equilibrium temperature", f"{teq:.0f} K"),
                        ("Density", f"{m / rad ** 3:.2f} of Earth's")))
               for k, p, a, rad, m, teq in rows]
    out["trappist-1"] = _system(StarSystem(
        "trappist-1", "TRAPPIST-1", ra, dec, d, ("trappist-1",) + tuple(orbits), orbits, arrival_au=0.09,
        kind="planetary",
        blurb="An ultracool dwarf barely larger than Jupiter with seven rocky planets packed inside the orbit "
              "Mercury would have: from any of them the others show discs."),
        [_star("trappist-1", "TRAPPIST-1", "trappist-1", "M8 V", "M", 0.0898, 0.1192, 2566.0, 0.000553, 18.4, 3.3,
               n, facts=(("Size", "about 1.2 Jupiter radii"),))] + planets)

    # Arcturus, a red giant.
    ra, dec, d = 213.91530, 19.18241, 11.2575
    n = astro.radec_to_vector(math.radians(ra + 90.0), 0.0)
    out["arcturus"] = _system(StarSystem(
        "arcturus", "Arcturus", ra, dec, d, ("arcturus",), arrival_au=1.5, hips=(69673,), kind="giant",
        blurb="A red giant: a star like the Sun grown old, 25 times its width, fusing helium soon."), [
        _star("arcturus", "Arcturus", "arcturus", "K1.5 III", "giant", 1.08, 25.4, 4286.0, 170.0, -0.30, 2.0 * 365.25,
              n, kind="giant", facts=(("Age", "about 7 billion years"),)),
    ])

    # Betelgeuse, a red supergiant (the catalogue's Hipparcos distance; modern estimates reach 170-220 pc).
    ra, dec, d = 88.79294, 7.40706, 152.6718
    n = astro.radec_to_vector(math.radians(ra + 90.0), 0.0)
    out["betelgeuse"] = _system(StarSystem(
        "betelgeuse", "Betelgeuse", ra, dec, d, ("betelgeuse",), arrival_au=40.0, hips=(27989,), kind="supergiant",
        blurb="A red supergiant wider than Jupiter's orbit, with a handful of convection cells each larger than "
              "the Sun; it will end as a supernova."), [
        _star("betelgeuse", "Betelgeuse", "betelgeuse", "M1-2 Ia-ab", "supergiant", 18.0, 764.0, 3600.0, 90_000.0,
              -5.85, 36.0 * 365.25, n, kind="supergiant",
              facts=(("Distance", "uncertain: 150-220 pc"), ("Mean density", "about 10⁻⁸ of the Sun's"),
                     ("Surface gravity", "about 0.008 m/s²"))),
    ])

    # Gaia BH1: a dormant black hole with a Sun-like companion (no accretion disk: nothing feeds it).
    ra, dec, d = 262.17121, -0.58109, 478.0
    bh_orbit = SkyOrbit("gaia-bh1", 185.59, 1.40, 0.451, 126.6, 97.8, 12.8, 2_457_389.0, binary=True)
    n = orbit_normal(ra, dec, bh_orbit)
    gm = GM_SUN * 9.62
    out["gaia-bh1"] = _system(StarSystem(
        "gaia-bh1", "Gaia BH1", ra, dec, d, ("gaia-bh1", "gaia-bh1-star"), {"gaia-bh1-star": bh_orbit},
        arrival_au=3.0, kind="black hole", extinction_v=1.0,
        blurb="The nearest known black hole: dark, quiet, found only by the wobble of the Sun-like star that "
              "orbits it. Nothing falls in, so nothing glows."), [
        _compact("gaia-bh1", "Gaia BH1", "gaia-bh1", "black hole", 9.62, schwarzschild_radius(gm), n, 1.0,
                 (("Mass", "9.62 M☉"), ("Event horizon", f"{schwarzschild_radius(gm) / 1000:.1f} km radius"),
                  ("Accretion", "none (dormant)"), ("Spin", "unknown (drawn non-rotating)"))),
        _star("gaia-bh1-star", "Gaia BH1 companion", "gaia-bh1", "G V", "G", 0.93, 0.99, 5850.0, 1.06, 4.6, 25.0,
              n, facts=(("Orbit", "1.4 AU, 185.6 days, e 0.45"),)),
    ])

    # Cygnus X-1: a black hole fed by its blue supergiant's wind, with an accretion disk.
    ra, dec, d = 299.59032, 35.20160, 2220.0
    cx = SkyOrbit("cygnus-x1", 5.599829, 0.244, 0.018, 27.51, 140.0, 0.0, 2_451_545.0, binary=True)
    n = orbit_normal(ra, dec, cx)
    gm = GM_SUN * 21.2
    out["cygnus-x1"] = _system(StarSystem(
        "cygnus-x1", "Cygnus X-1", ra, dec, d, ("cygnus-x1", "hde-226868"), {"hde-226868": cx}, arrival_au=2.5,
        kind="black hole", extinction_v=3.3,
        blurb="The first black hole known (1964-1972): 21 solar masses on a 5.6-day orbit with a blue "
              "supergiant whose wind feeds a hot accretion disk, bright in X-rays."), [
        _compact("cygnus-x1", "Cygnus X-1", "cygnus-x1", "black hole", 21.2, schwarzschild_radius(gm), n, 1.0,
                 (("Mass", "21.2 M☉"), ("Event horizon", f"{schwarzschild_radius(gm) / 1000:.1f} km radius"),
                  ("Accretion", "wind-fed disk, about 10⁷ K inside"), ("Spin", "near maximal (drawn non-rotating)"))),
        _star("hde-226868", "HDE 226868", "cygnus-x1", "O9.7 Iab", "O", 40.6, 22.3, 31_000.0, 4.1e5, -6.3, 5.6, n,
              kind="supergiant", facts=(("Wind", "about 2×10⁻⁶ M☉ per year"),)),
    ])

    # The Vela pulsar: a young neutron star (mass and radius assumed canonical).
    ra, dec, d = 128.83606, -45.17643, 287.0
    n = astro.radec_to_vector(math.radians(ra + 30.0), math.radians(20.0))
    out["vela-pulsar"] = _system(StarSystem(
        "vela-pulsar", "Vela Pulsar", ra, dec, d, ("vela-pulsar",), arrival_au=0.35, kind="pulsar", extinction_v=0.2,
        blurb="A neutron star left by a supernova 11,000 years ago, turning 11.2 times a second and sweeping "
              "beams of radio and gamma rays across the Galaxy."), [
        _compact("vela-pulsar", "Vela Pulsar", "vela-pulsar", "neutron star", 1.4, 12_000.0, n, 0.08933,
                 (("Rotation period", "89.33 ms"), ("Spin-down", "1.25×10⁻¹³ s/s"), ("Magnetic field", "3.4×10⁸ T"),
                  ("Mass and radius", "assumed 1.4 M☉, 12 km"), ("Characteristic age", "11,000 years"),
                  ("Visible magnitude from Earth", "23.6")),
                 abs_mag=16.3, teff=700_000.0, lum_w=4.0 * math.pi * 12_000.0 ** 2 * 5.670_374e-8 * 7.0e5 ** 4),
    ])
    return out


SYSTEMS: dict[str, StarSystem] = _build()
SYSTEM_OF: dict[str, str] = {b: s.id for s in SYSTEMS.values() for b in s.bodies}
for _b in BY_ID.values():
    SYSTEM_OF.setdefault(_b.id, _b.system)
#: Where each system's catalogue stars are (HIP number -> system), for the sky.
SYSTEM_HIPS: dict[int, str] = {h: s.id for s in SYSTEMS.values() for h in s.hips}


def system(system_id: str) -> StarSystem:
    try:
        return SYSTEMS[system_id]
    except KeyError:
        raise KeyError(f"no star system {system_id!r}") from None


def bodies_of(system_id: str) -> tuple[Body, ...]:
    """Every body of a system (the Solar System's from ``sim.sol.bodies``)."""
    if system_id == "sol":
        from starbound_remastered.sim.sol.bodies import BODIES

        return BODIES
    return tuple(BY_ID[b] for b in SYSTEMS[system_id].bodies)


# States -----------------------------------------------------------------------------------------------------
def _relative(sys: StarSystem, o: SkyOrbit, t: float) -> Vec3:
    """The body's position relative to its primary (ecliptic, metres) at ``t``."""
    north, east, los = _sky_axes(sys.ra_deg, sys.dec_deg)
    jd = J2000_JD + t / DAY
    m = 2.0 * math.pi * (jd - o.tp_jd) / o.period_days
    ea = ephemeris.solve_kepler(m, o.e)
    nu = 2.0 * math.atan2(math.sqrt(1 + o.e) * math.sin(ea / 2), math.sqrt(1 - o.e) * math.cos(ea / 2))
    r = o.a_au * AU * (1.0 - o.e * math.cos(ea))
    u = math.radians(o.peri_deg) + nu
    p = _plane_point(north, east, los, math.radians(o.i_deg), math.radians(o.node_deg), u)
    e = astro.equatorial_to_ecliptic(p)
    return (e[0] * r, e[1] * r, e[2] * r)


def _positions(sys: StarSystem, t: float) -> dict[str, Vec3]:
    out: dict[str, Vec3] = {sys.bodies[0]: (0.0, 0.0, 0.0)}
    # Binaries first (both stars about their barycentre), then everything that orbits a body's centre.
    for body_id, o in sys.orbits.items():
        if not o.binary:
            continue
        rel = _relative(sys, o, t)
        m1, m2 = BY_ID[o.primary].gm, BY_ID[body_id].gm
        k = m2 / (m1 + m2)
        out[o.primary] = (-rel[0] * k, -rel[1] * k, -rel[2] * k)
        out[body_id] = (rel[0] * (1 - k), rel[1] * (1 - k), rel[2] * (1 - k))
    for body_id, o in sys.orbits.items():
        if o.binary:
            continue
        host = out.get(o.primary, (0.0, 0.0, 0.0))
        rel = _relative(sys, o, t)
        out[body_id] = (host[0] + rel[0], host[1] + rel[1], host[2] + rel[2])
    return out


_VEL_DT = 30.0


def states(system_id: str, t: float) -> dict[str, BodyState]:
    """Every body's state about the system's barycentre (ecliptic J2000 axes). The velocities are the central
    differences of the positions over a minute (so a body's motion and its velocity always agree)."""
    if system_id == "sol":
        return ephemeris.states(t)
    if system_id.startswith("gx:"):  # a galaxy star system (``sim.planet.system``): its own orbits
        from starbound_remastered.sim.planet.system import positions

        return {k: BodyState(BY_ID[k], pv[0], pv[1]) for k, pv in positions(system_id, t).items()}
    sys = SYSTEMS[system_id]
    p = _positions(sys, t)
    a = _positions(sys, t - _VEL_DT)
    b = _positions(sys, t + _VEL_DT)
    out = {}
    for k in sys.bodies:
        v = tuple((b[k][i] - a[k][i]) / (2 * _VEL_DT) for i in range(3))
        out[k] = BodyState(BY_ID[k], p[k], v)  # type: ignore[arg-type]
    return out


def locked_axes(b: Body, t: float) -> ephemeris.Mat3:
    """A tidally locked planet's body axes (rows, ecliptic): x towards its star, z along the orbit's pole."""
    sys = SYSTEMS[b.system]
    o = sys.orbits[b.id]
    rel = _relative(sys, o, t)
    r = math.sqrt(sum(x * x for x in rel)) or 1.0
    x = (-rel[0] / r, -rel[1] / r, -rel[2] / r)
    z = astro.equatorial_to_ecliptic(orbit_normal(sys.ra_deg, sys.dec_deg, o))
    y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
    return (x, y, z)  # type: ignore[return-value]


def stars_of(system_id: str) -> tuple[str, ...]:
    """The bodies that shine (stars and white dwarfs), brightest first."""
    return tuple(sorted((b.id for b in bodies_of(system_id) if b.luminous), key=lambda k: -BY_ID[k].luminosity))


def compact_objects(system_id: str) -> tuple[str, ...]:
    return tuple(b.id for b in bodies_of(system_id) if b.kind in ("black hole", "neutron star"))


def distance_between(a: str, b: str) -> float:
    """Metres between two systems."""
    pa, pb = SYSTEMS[a].position_pc, SYSTEMS[b].position_pc
    return math.dist(pa, pb) * PARSEC


def observer_pc(system_id: str, offset_ecliptic: Vec3) -> Vec3:
    """A point ``offset_ecliptic`` metres from a system's barycentre, in parsecs from the Sun (equatorial)."""
    base = SYSTEMS[system_id].position_pc
    eq = astro.ecliptic_to_equatorial(offset_ecliptic)
    return (base[0] + eq[0] / PARSEC, base[1] + eq[1] / PARSEC, base[2] + eq[2] / PARSEC)


def arrival_point(system_id: str) -> tuple[Vec3, Vec3]:
    """Where a ship arriving from the Sun's direction drops out of the interstellar drive (ecliptic, about the
    barycentre), and the velocity of a circular orbit about the system's mass there."""
    sys = SYSTEMS[system_id]
    los = astro.equatorial_to_ecliptic(sys.los)
    back = (-los[0], -los[1], -los[2])
    r = sys.arrival_au * AU
    pos = (back[0] * r, back[1] * r, back[2] * r)
    side = (back[1] * 0.0 - back[2] * 1.0, back[2] * 0.0 - back[0] * 0.0, back[0] * 1.0 - back[1] * 0.0)
    if math.sqrt(sum(x * x for x in side)) < 0.2:
        side = (0.0, -back[2], back[1])
    side = astro.normalize(side)
    gm = sum(BY_ID[k].gm for k in sys.bodies)
    v = math.sqrt(gm / r)
    return pos, (side[0] * v, side[1] * v, side[2] * v)
