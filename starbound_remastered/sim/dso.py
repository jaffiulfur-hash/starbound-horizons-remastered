"""Deep-sky objects (SHR-014): real positions, distances, sizes and brightnesses; procedural appearance.

Each object is placed by its J2000 right ascension and declination and its distance, so it keeps its true
direction from Earth and shifts with parallax from another star system. Its brightness comes from its
integrated V magnitude spread over its apparent area: the *surface brightness* (mag/arcsec²), which, unlike a
star's brightness, does not change with distance. The sky turns that into light with the same gain as the
Milky Way (``sim.sky.SKY_GAIN``), so what the dark-adapted eye shows of an object is what a real one shows:
the Andromeda galaxy's bright core and not its faint spiral arms, the Orion Nebula as a grey-green smudge, the
Whirlpool, the Crab and the Horsehead not at all. The telescope's simulated exposures (``sim.telescope``)
reveal them, labelled as simulated imagery.

Data: positions from SIMBAD (J2000); distances and sizes as noted per object; integrated magnitudes from the
NASA/IPAC Extragalactic Database and SEDS Messier catalogue values. The appearance (arms, filaments, pillars,
the horse's head) is generated, not imaged: no telescope pictures are used (none of their redistribution terms
are needed). The Magellanic Clouds are part of the Milky Way model's light (``sim.sky.SATELLITES``) and are
listed here for identification only; Sagittarius A* is hidden behind about 30 magnitudes of dust in visible
light, so nothing of it is drawn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from starbound_remastered.sim import astro

Vec3 = tuple[float, float, float]

#: Square arcseconds per square arcminute.
ARCMIN2 = 3600.0


@dataclass(frozen=True)
class DeepSkyObject:
    id: str
    name: str
    designation: str
    kind: str  # spiral galaxy, emission nebula, dark nebula, open cluster, supernova remnant, irregular galaxy, black hole
    style: str  # how it is drawn: spiral, emission, eagle, horsehead, reflection, crab; "" when not drawn
    ra_deg: float
    dec_deg: float
    distance_pc: float
    major_arcmin: float
    minor_arcmin: float
    pa_deg: float  # position angle of the major axis, from north through east
    v_mag: float  # integrated V magnitude ("" objects: 99)
    colour: tuple[float, float, float]  # dominant linear colour (telescope view; the eye sees it greyer)
    facts: tuple[tuple[str, str], ...] = ()
    blurb: str = ""

    @property
    def direction_eq(self) -> Vec3:
        return astro.radec_to_vector(math.radians(self.ra_deg), math.radians(self.dec_deg))

    @property
    def position_pc(self) -> Vec3:
        d = self.direction_eq
        return (d[0] * self.distance_pc, d[1] * self.distance_pc, d[2] * self.distance_pc)

    @property
    def area_arcsec2(self) -> float:
        return math.pi / 4.0 * self.major_arcmin * self.minor_arcmin * ARCMIN2

    @property
    def surface_brightness(self) -> float:
        """Mean surface brightness over its ellipse, mag/arcsec²."""
        return self.v_mag + 2.5 * math.log10(self.area_arcsec2)

    @property
    def drawn(self) -> bool:
        return bool(self.style)


CATALOGUE: tuple[DeepSkyObject, ...] = (
    DeepSkyObject(
        "m31", "Andromeda Galaxy", "M31 · NGC 224", "spiral galaxy", "spiral", 10.6847, 41.2692, 765_000.0,
        190.0, 60.0, 35.0, 3.44, (1.0, 0.86, 0.72),
        (("Type", "SA(s)b spiral, inclined 77°"), ("Distance", "2.5 million light years (765 kpc)"),
         ("Diameter", "about 46,000 pc of disk"), ("Stars", "about a trillion")),
        "The nearest large galaxy. To the eye its bright core is a smudge a few Moon-widths long; long exposures "
        "trace its dusty arms across six Moon widths."),
    DeepSkyObject(
        "m42", "Orion Nebula", "M42 · NGC 1976", "emission nebula", "emission", 83.8221, -5.3911, 412.0,
        85.0, 60.0, 0.0, 4.0, (1.0, 0.38, 0.42),
        (("Type", "H II region lit by the Trapezium stars"), ("Distance", "1,344 light years (412 pc)"),
         ("Width", "about 7 pc")),
        "The nearest large star-forming region, glowing in hydrogen red and oxygen teal around the hot young "
        "Trapezium stars; to the eye a grey-green glow in Orion's sword."),
    DeepSkyObject(
        "b33", "Horsehead Nebula", "Barnard 33", "dark nebula", "horsehead", 85.2458, -2.4583, 422.0,
        8.0, 6.0, 0.0, 11.0, (0.95, 0.32, 0.38),
        (("Type", "dark dust cloud before the emission nebula IC 434"), ("Distance", "about 1,380 light years"),
         ("Height", "about 1 pc")),
        "A pillar of cold dust silhouetted against glowing hydrogen. Far below the eye's reach: it needs a "
        "long exposure."),
    DeepSkyObject(
        "m16", "Eagle Nebula", "M16 · NGC 6611", "emission nebula", "eagle", 274.7000, -13.8167, 1740.0,
        35.0, 28.0, 0.0, 6.0, (1.0, 0.42, 0.38),
        (("Type", "H II region and young star cluster"), ("Distance", "about 5,700 light years (1.74 kpc)"),
         ("Pillars of Creation", "columns of gas and dust about 1.5 pc tall")),
        "A young cluster carving its parent cloud into the dusty pillars where stars are still forming."),
    DeepSkyObject(
        "m45", "Pleiades", "M45", "open cluster", "reflection", 56.85, 24.1167, 135.8, 110.0, 110.0, 0.0, 6.0,
        (0.62, 0.72, 1.0),
        (("Type", "open cluster with a reflection nebula"), ("Distance", "443 light years (135.8 pc, Gaia)"),
         ("Age", "about 100 million years"), ("Cluster", "V 1.6 in all, its stars drawn from the catalogue"),
         ("Nebulosity", "about V 6 spread over two degrees (assumed)")),
        "A cluster of hot blue stars drifting through a dust cloud that reflects their light. Its bright stars "
        "are drawn from the star catalogue; this is the faint blue nebulosity round them."),
    DeepSkyObject(
        "m1", "Crab Nebula", "M1 · NGC 1952", "supernova remnant", "crab", 83.6331, 22.0145, 2000.0,
        7.0, 5.0, 130.0, 8.4, (1.0, 0.55, 0.4),
        (("Type", "pulsar wind nebula, remnant of SN 1054"), ("Distance", "about 6,500 light years (2 kpc)"),
         ("Pulsar", "the Crab pulsar, 33.7 ms")),
        "The wreck of a star seen exploding in 1054: red filaments round a blue glow powered by its pulsar."),
    DeepSkyObject(
        "m33", "Triangulum Galaxy", "M33 · NGC 598", "spiral galaxy", "spiral", 23.4621, 30.6599, 840_000.0,
        70.8, 41.7, 23.0, 5.72, (0.82, 0.86, 1.0),
        (("Type", "SA(s)cd spiral, inclined 55°"), ("Distance", "2.7 million light years (840 kpc)"),
         ("Diameter", "about 18,000 pc")),
        "A loose, gas-rich spiral: large and faint, a challenge to see without a telescope."),
    DeepSkyObject(
        "m51", "Whirlpool Galaxy", "M51 · NGC 5194", "spiral galaxy", "spiral", 202.4696, 47.1952, 8_600_000.0,
        11.2, 6.9, 163.0, 8.4, (0.86, 0.86, 1.0),
        (("Type", "SA(s)bc grand-design spiral with NGC 5195"), ("Distance", "about 28 million light years"),
         ("Companion", "NGC 5195, pulling on its arm")),
        "The first galaxy whose spiral shape was seen (Lord Rosse, 1845), tugged by its small companion."),
    DeepSkyObject(
        "lmc", "Large Magellanic Cloud", "LMC", "irregular galaxy", "", 80.8942, -69.7561, 49_970.0,
        645.0, 550.0, 0.0, 0.9, (0.9, 0.9, 1.0),
        (("Type", "Magellanic spiral, a satellite of the Milky Way"), ("Distance", "163,000 light years (49.97 kpc)")),
        "The Milky Way's largest satellite, plainly visible from the southern hemisphere."),
    DeepSkyObject(
        "smc", "Small Magellanic Cloud", "SMC", "irregular galaxy", "", 13.1867, -72.8286, 62_000.0,
        320.0, 205.0, 0.0, 2.7, (0.9, 0.9, 1.0),
        (("Type", "dwarf irregular, a satellite of the Milky Way"), ("Distance", "about 200,000 light years")),
        "The LMC's smaller companion, stretched by the tides of both."),
    DeepSkyObject(
        "sgr-a", "Sagittarius A*", "Sgr A*", "black hole", "", 266.4168, -29.0078, 8178.0, 0.0, 0.0, 0.0, 99.0,
        (1.0, 1.0, 1.0),
        (("Mass", "4.15 million M☉ (GRAVITY Collaboration 2019)"), ("Distance", "26,700 light years (8.18 kpc)"),
         ("Shadow", "about 52 microarcseconds across (Event Horizon Telescope 2022)"),
         ("In visible light", "hidden behind about 30 magnitudes of dust")),
        "The supermassive black hole at the centre of the Milky Way, known from the stars racing round it."),
)

BY_ID: dict[str, DeepSkyObject] = {o.id: o for o in CATALOGUE}


def seen_from(obj: DeepSkyObject, observer_pc: Vec3) -> tuple[Vec3, float, float] | None:
    """The object's direction (equatorial unit vector) and apparent size (major, minor in arcmin) from a
    point ``observer_pc`` parsecs from the Sun, or None when the observer is inside it."""
    p = obj.position_pc
    rel = (p[0] - observer_pc[0], p[1] - observer_pc[1], p[2] - observer_pc[2])
    dist = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    extent = obj.distance_pc * math.radians(obj.major_arcmin / 60.0) / 2.0
    if dist <= max(extent, 1e-6):
        return None
    k = obj.distance_pc / dist
    return ((rel[0] / dist, rel[1] / dist, rel[2] / dist), obj.major_arcmin * k, obj.minor_arcmin * k)


def sky_axes(direction_eq: Vec3) -> tuple[Vec3, Vec3]:
    """North and east unit vectors on the sky at a direction (equatorial)."""
    d = np.asarray(direction_eq, dtype=np.float64)
    pole = np.array([0.0, 0.0, 1.0])
    east = np.cross(pole, d)
    n = np.linalg.norm(east)
    east = np.array([0.0, 1.0, 0.0]) if n < 1e-9 else east / n
    north = np.cross(d, east)
    return tuple(float(x) for x in north), tuple(float(x) for x in east)  # type: ignore[return-value]


def radiance(obj: DeepSkyObject) -> float:
    """Its mean surface brightness in sky flux per steradian (``astro.surface_brightness_to_radiance``)."""
    return astro.surface_brightness_to_radiance(obj.surface_brightness)


def nearest(direction_eq: Vec3, observer_pc: Vec3, within_rad: float) -> tuple[DeepSkyObject, float] | None:
    """The object whose centre (or ellipse) is nearest a direction, within ``within_rad`` of its edge."""
    best: tuple[DeepSkyObject, float] | None = None
    for obj in CATALOGUE:
        seen = seen_from(obj, observer_pc)
        if seen is None:
            continue
        d, major, _ = seen
        cos = max(-1.0, min(1.0, sum(d[i] * direction_eq[i] for i in range(3))))
        sep = math.acos(cos)
        reach = math.radians(major / 60.0) / 2.0 + within_rad
        if sep <= reach and (best is None or sep < best[1]):
            best = (obj, sep)
    return best
