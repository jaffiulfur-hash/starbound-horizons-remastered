"""The real Solar System's bodies: physical data, orbital elements and rotation models.

Sources (all public, the numbers are facts and are quoted, not derived):

* **Physical data:** NASA GSFC *Planetary Fact Sheets* (D. R. Williams, 2024 revision) for masses, radii,
  gravity, rotation periods, axial tilts, albedos and atmospheres; the gravitational parameters ``gm`` are
  the JPL DE440 values (Park et al. 2021, AJ 161, 105), and the Sun's radius and luminosity the IAU 2015 B3
  nominal values.
* **Orbits:** E. M. Standish, *Keplerian Elements for Approximate Positions of the Major Planets* (JPL
  Solar System Dynamics, Table 1: valid 1800-2050, mean ecliptic and equinox of J2000). The Earth row is
  the Earth-Moon barycentre; :mod:`sim.sol.ephemeris` places the Earth and the Moon about it.
* **Rotation:** the IAU Working Group on Cartographic Coordinates and Rotational Elements, 2015 report
  (Archinal et al. 2018, Celest. Mech. Dyn. Astr. 130, 22): the north pole's right ascension and
  declination (ICRF) and the prime meridian angle ``W`` at a day count ``d`` from J2000 TDB.
* **Magnitudes:** V(1,0), the visual magnitude at 1 AU from the Sun and the observer at zero phase angle
  (Mallama & Hilton 2018, Astron. Comput. 25, 10).

Units are SI (metres, seconds, kilograms) except where a name says otherwise (``_deg``, ``_au``,
``_days``, ``_bar``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_remastered.core.units import GM_SUN, SOLAR_LUMINOSITY, SOLAR_RADIUS, SOLAR_TEFF


@dataclass(frozen=True)
class Elements:
    """Standish's mean elements at J2000 and their rates per Julian century: semi-major axis (AU),
    eccentricity, inclination, mean longitude, longitude of perihelion and longitude of the ascending node
    (degrees)."""

    a_au: float
    e: float
    i_deg: float
    l_deg: float
    peri_deg: float
    node_deg: float
    a_rate: float
    e_rate: float
    i_rate: float
    l_rate: float
    peri_rate: float
    node_rate: float


@dataclass(frozen=True)
class Rotation:
    """IAU rotation model: ``pole_ra = ra0 + ra_rate * T``, ``pole_dec = dec0 + dec_rate * T`` (degrees, T in
    Julian centuries from J2000) and ``W = w0 + w_rate * d`` (degrees, d in days). A body with a
    ``model`` other than "" adds that body's periodic terms (``sim.sol.ephemeris``)."""

    ra0: float
    dec0: float
    w0: float
    w_rate: float
    ra_rate: float = 0.0
    dec_rate: float = 0.0
    model: str = ""


@dataclass(frozen=True)
class Atmosphere:
    """A body's atmosphere: composition by volume (largest first), surface (or 1 bar level) pressure, and the
    density scale height used for drag, scattering and the horizon."""

    composition: tuple[tuple[str, float], ...]
    surface_bar: float
    scale_height: float  # m
    surface_density: float  # kg/m³ at the reference level
    #: Scattering for rendering (``gfx.solar``): Rayleigh coefficients at sea level (1/m, R G B), the Mie
    #: coefficient (1/m), its scale height (m), the Mie asymmetry and the haze colour (linear RGB).
    rayleigh: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mie: float = 0.0
    mie_height: float = 1200.0
    mie_g: float = 0.76
    mie_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    #: How far up the drawn shell reaches, in scale heights.
    top_heights: float = 10.0

    @property
    def top(self) -> float:
        return self.scale_height * self.top_heights

    def density(self, altitude: float) -> float:
        """kg/m³ at ``altitude`` metres above the reference level (isothermal exponential profile)."""
        if altitude >= self.top * 1.5:
            return 0.0
        return self.surface_density * math.exp(-max(altitude, -5 * self.scale_height) / self.scale_height)


@dataclass(frozen=True)
class Rings:
    """A ring system in the body's equatorial plane: ``bands`` of (inner, outer radius in m, normal optical
    depth, brightness)."""

    bands: tuple[tuple[float, float, float, float], ...]
    color: tuple[float, float, float]

    @property
    def inner(self) -> float:
        return self.bands[0][0]

    @property
    def outer(self) -> float:
        return self.bands[-1][1]

    def optical_depth(self, r: float) -> float:
        for lo, hi, tau, _ in self.bands:
            if lo <= r < hi:
                return tau
        return 0.0


STELLAR_KINDS = ("star", "giant", "supergiant", "white dwarf", "neutron star", "black hole")
FIELD_KIND = "asteroid field"


@dataclass(frozen=True)
class Body:
    id: str
    name: str
    kind: str  # STELLAR_KINDS, "terrestrial", "gas giant", "ice giant", "dwarf planet", "asteroid", "moon",
    #: or FIELD_KIND (an asteroid field's centre: ``sim.sol.belts``)
    gm: float  # m³/s²
    mass: float  # kg
    radius: float  # equatorial radius, m
    polar_radius: float
    gravity: float  # surface (equatorial, 1 bar level for the giants) gravity, m/s², from the fact sheets
    rotation_hours: float  # sidereal, negative when retrograde
    axial_tilt_deg: float
    rotation: Rotation
    geometric_albedo: float
    v10: float  # V(1,0) magnitude
    surface: str
    atmosphere: Atmosphere | None = None
    elements: Elements | None = None
    parent: str = "sun"
    rings: Rings | None = None
    #: Mean temperature at the surface (1 bar level for the giants), K.
    temperature: float = 0.0
    #: The rendering material (``gfx.solar`` picks its shader branch from it).
    material: str = "rock"
    #: Facts for the information panel (label, value).
    facts: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    #: Stars and compact objects: bolometric luminosity (W), the class the renderer details them by
    #: (``sim.stellar.ACTIVITY``: O B A F G K M, D for white dwarfs), and the absolute V magnitude.
    luminosity: float = 0.0
    star_class: str = ""
    abs_mag: float = 99.0
    #: The star system the body belongs to (``sim.sol.systems``).
    system: str = "sol"

    @property
    def stellar(self) -> bool:
        """A star or a stellar remnant: no ground, no air to fly in."""
        return self.kind in STELLAR_KINDS

    @property
    def solid(self) -> bool:
        """Has a surface the ship can stand on."""
        return not self.stellar and self.kind not in ("gas giant", "ice giant", FIELD_KIND)

    @property
    def field(self) -> bool:
        """An asteroid field's centre: a place to fly to, not a body (no mass, no surface, never drawn)."""
        return self.kind == FIELD_KIND

    @property
    def luminous(self) -> bool:
        """Shines by its own light (stars and white dwarfs; not black holes)."""
        return self.luminosity > 0.0

    @property
    def flattening(self) -> float:
        return 1.0 - self.polar_radius / self.radius

    @property
    def mean_radius(self) -> float:
        return (2.0 * self.radius + self.polar_radius) / 3.0

    @property
    def derived_gravity(self) -> float:
        """GM / R² at the equator (no rotation): close to ``gravity``, which the tests check."""
        return self.gm / (self.radius * self.radius)

    @property
    def escape_velocity(self) -> float:
        return math.sqrt(2.0 * self.gm / self.radius)

    @property
    def orbital_period_days(self) -> float:
        """Sidereal orbital period from Kepler's third law (heliocentric bodies)."""
        if self.elements is None:
            return 0.0
        a = self.elements.a_au * 149_597_870_700.0
        return 2.0 * math.pi * math.sqrt(a ** 3 / (GM_SUN + self.gm)) / 86_400.0

    @property
    def rotation_rate(self) -> float:
        """Angular velocity about the IAU pole of ``rotation`` (rad/s; negative when the prime meridian angle
        decreases), from the rotation model itself so that motion and orientation always agree."""
        return self.rotation.w_rate * math.pi / 180.0 / 86_400.0


KM = 1000.0

# Earth's sea-level Rayleigh coefficients (Bucholtz 1995, at 680, 550 and 440 nm) and a clear-sky aerosol.
EARTH_AIR = Atmosphere(
    (("N₂", 78.08), ("O₂", 20.95), ("Ar", 0.93), ("CO₂", 0.042)), 1.014, 8_500.0, 1.225,
    rayleigh=(5.8e-6, 13.5e-6, 33.1e-6), mie=3.996e-6, mie_height=1_200.0, mie_g=0.8,
    mie_color=(1.0, 1.0, 1.0), top_heights=11.8)
# Mars: 1/170 of Earth's column, and suspended dust that scatters forward and reddens (Ehlmann et al.).
MARS_AIR = Atmosphere(
    (("CO₂", 95.1), ("N₂", 2.59), ("Ar", 1.94), ("O₂", 0.16), ("CO", 0.06)), 0.00636, 11_100.0, 0.020,
    rayleigh=(0.06e-6, 0.13e-6, 0.30e-6), mie=1.2e-5, mie_height=11_100.0, mie_g=0.70,
    mie_color=(1.0, 0.62, 0.38), top_heights=9.0)
# Venus: drawn from the cloud tops (~70 km, the visible surface) up through the haze above them.
VENUS_AIR = Atmosphere(
    (("CO₂", 96.5), ("N₂", 3.5), ("SO₂", 0.015), ("Ar", 0.007)), 92.0, 15_900.0, 65.0,
    rayleigh=(2.2e-6, 5.1e-6, 12.5e-6), mie=1.6e-5, mie_height=4_000.0, mie_g=0.72,
    mie_color=(1.0, 0.93, 0.78), top_heights=6.0)
JUPITER_AIR = Atmosphere(
    (("H₂", 89.8), ("He", 10.2), ("CH₄", 0.3), ("NH₃", 0.026)), 1.0, 27_000.0, 0.16,
    rayleigh=(1.0e-6, 2.3e-6, 5.7e-6), mie=4.0e-6, mie_height=20_000.0, mie_g=0.6,
    mie_color=(1.0, 0.95, 0.88), top_heights=8.0)
SATURN_AIR = Atmosphere(
    (("H₂", 96.3), ("He", 3.25), ("CH₄", 0.45), ("NH₃", 0.0125)), 1.0, 59_500.0, 0.19,
    rayleigh=(0.8e-6, 1.9e-6, 4.6e-6), mie=3.0e-6, mie_height=40_000.0, mie_g=0.6,
    mie_color=(1.0, 0.94, 0.82), top_heights=7.0)
URANUS_AIR = Atmosphere(
    (("H₂", 82.5), ("He", 15.2), ("CH₄", 2.3)), 1.0, 27_700.0, 0.42,
    rayleigh=(1.2e-6, 2.8e-6, 6.9e-6), mie=1.0e-6, mie_height=20_000.0, mie_g=0.6,
    mie_color=(0.85, 0.97, 1.0), top_heights=8.0)
NEPTUNE_AIR = Atmosphere(
    (("H₂", 80.0), ("He", 19.0), ("CH₄", 1.5)), 1.0, 19_700.0, 0.45,
    rayleigh=(1.2e-6, 2.8e-6, 6.9e-6), mie=1.0e-6, mie_height=15_000.0, mie_g=0.6,
    mie_color=(0.8, 0.9, 1.0), top_heights=8.0)
PLUTO_AIR = Atmosphere(
    (("N₂", 99.0), ("CH₄", 0.5), ("CO", 0.05)), 1.1e-5, 50_000.0, 6.0e-6,
    rayleigh=(0.0, 0.0, 0.0), mie=4.0e-9, mie_height=50_000.0, mie_g=0.6,
    mie_color=(0.55, 0.75, 1.0), top_heights=4.0)

# Saturn's main rings (radii from Saturn's centre; optical depths and brightness after Cuzzi et al. 2009).
SATURN_RINGS = Rings(
    bands=(
        (66_900 * KM, 74_510 * KM, 0.002, 0.04),    # D ring
        (74_658 * KM, 91_975 * KM, 0.1, 0.25),      # C ring
        (91_975 * KM, 117_507 * KM, 1.8, 1.0),      # B ring
        (117_507 * KM, 122_340 * KM, 0.12, 0.25),   # Cassini Division
        (122_340 * KM, 133_423 * KM, 0.6, 0.75),    # A ring, inside the Encke Gap
        (133_423 * KM, 133_745 * KM, 0.0, 0.0),     # Encke Gap
        (133_745 * KM, 136_485 * KM, 0.5, 0.7),     # outer A ring
        (136_485 * KM, 136_527 * KM, 0.0, 0.0),     # Keeler Gap
        (136_527 * KM, 136_775 * KM, 0.45, 0.65),   # A ring edge
        (136_775 * KM, 140_180 * KM, 0.0, 0.0),     # Roche Division (nearly empty)
        (140_180 * KM, 140_230 * KM, 0.5, 0.8),     # F ring
    ),
    color=(0.84, 0.74, 0.60),
)
# Uranus's narrow rings are dark (albedo ~0.03): the epsilon ring dominates.
URANUS_RINGS = Rings(
    bands=(
        (41_837 * KM, 41_839 * KM, 0.3, 0.05),      # 6, 5, 4 (merged)
        (44_718 * KM, 44_720 * KM, 0.3, 0.05),      # alpha
        (45_661 * KM, 45_663 * KM, 0.3, 0.05),      # beta
        (47_175 * KM, 47_176 * KM, 0.4, 0.05),      # eta
        (47_627 * KM, 47_631 * KM, 0.5, 0.05),      # gamma, delta
        (51_149 * KM, 51_207 * KM, 1.0, 0.06),      # epsilon
    ),
    color=(0.32, 0.33, 0.34),
)

SUN = Body(
    "sun", "Sun", "star", GM_SUN, 1.988_4e30, SOLAR_RADIUS, SOLAR_RADIUS, 274.0, 25.38 * 24, 7.25,
    Rotation(286.13, 63.87, 84.176, 14.184_400_0), 0.0, -26.74,
    "Hydrogen and helium plasma; granulated photosphere at 5,772 K, sunspots, a 1-2 million K corona",
    parent="", temperature=SOLAR_TEFF, material="sun",
    facts=(("Luminosity", f"{SOLAR_LUMINOSITY:.3e} W"), ("Spectral type", "G2 V"), ("Age", "4.6 billion years")),
    luminosity=SOLAR_LUMINOSITY, star_class="G", abs_mag=4.83)

BODIES: tuple[Body, ...] = (
    SUN,
    Body("mercury", "Mercury", "terrestrial", 2.203_2e13, 3.301_1e23, 2_440.53 * KM, 2_438.26 * KM, 3.70,
         1_407.6, 0.034, Rotation(281.0103, 61.4155, 329.5988, 6.138_510_8, -0.0328, -0.0049), 0.142, -0.613,
         "Heavily cratered silicate crust; smooth volcanic plains, the Caloris basin, long thrust scarps",
         Atmosphere((("O", 42.0), ("Na", 29.0), ("H", 22.0), ("He", 6.0), ("K", 0.5)), 5e-15, 1.0, 0.0),
         Elements(0.387_099_27, 0.205_635_93, 7.004_979_02, 252.250_323_50, 77.457_796_28, 48.330_765_93,
                  0.000_000_37, 0.000_019_06, -0.005_947_49, 149_472.674_111_75, 0.160_476_89, -0.125_340_81),
         temperature=440.0, material="mercury"),
    Body("venus", "Venus", "terrestrial", 3.248_59e14, 4.867_3e24, 6_051.8 * KM, 6_051.8 * KM, 8.87,
         -5_832.6, 177.36, Rotation(272.76, 67.16, 160.20, -1.481_368_8), 0.689, -4.384,
         "Basalt plains and highlands under a global sulphuric-acid cloud deck; 737 K at the surface",
         VENUS_AIR,
         Elements(0.723_335_66, 0.006_776_72, 3.394_676_05, 181.979_099_50, 131.602_467_18, 76.679_842_55,
                  0.000_003_90, -0.000_041_07, -0.000_788_90, 58_517.815_387_29, 0.002_683_29, -0.277_694_18),
         temperature=737.0, material="venus"),
    Body("earth", "Earth", "terrestrial", 3.986_004_418e14, 5.972_2e24, 6_378.137 * KM, 6_356.752 * KM, 9.798,
         23.934_5, 23.44, Rotation(0.0, 90.0, 190.147, 360.985_623_5, -0.641, -0.557), 0.434, -3.99,
         "Liquid-water oceans over 71% of the surface, continents, polar ice sheets, a living biosphere",
         EARTH_AIR,
         Elements(1.000_002_61, 0.016_711_23, -0.000_015_31, 100.464_571_66, 102.937_681_93, 0.0,
                  0.000_005_62, -0.000_043_92, -0.012_946_68, 35_999.372_449_81, 0.323_273_64, 0.0),
         temperature=288.0, material="earth"),
    Body("moon", "Moon", "moon", 4.902_800_1e12, 7.346e22, 1_738.1 * KM, 1_736.0 * KM, 1.62, 655.728, 6.68,
         Rotation(269.9949, 66.5392, 38.3213, 13.176_358_15, 0.0031, 0.0130, model="moon"), 0.12, 0.21,
         "Regolith over anorthosite highlands and dark basaltic maria; craters at every scale",
         Atmosphere((("He", 33.0), ("Ar", 33.0), ("Ne", 33.0)), 3e-15, 1.0, 0.0),
         parent="earth", temperature=250.0, material="moon"),
    Body("mars", "Mars", "terrestrial", 4.282_837e13, 6.417_1e23, 3_396.2 * KM, 3_376.2 * KM, 3.71, 24.622_9,
         25.19, Rotation(317.681_43, 52.886_50, 176.630, 350.891_982_26, -0.1061, -0.0609), 0.170, -1.601,
         "Iron-oxide dust and basalt; Tharsis volcanoes, Valles Marineris, polar caps of water and CO₂ ice",
         MARS_AIR,
         Elements(1.523_710_34, 0.093_394_10, 1.849_691_42, -4.553_432_05, -23.943_629_59, 49.559_538_91,
                  0.000_018_47, 0.000_078_82, -0.008_131_31, 19_140.302_684_99, 0.444_410_88, -0.292_573_43),
         temperature=210.0, material="mars"),
    Body("jupiter", "Jupiter", "gas giant", 1.266_865_34e17, 1.898_13e27, 71_492 * KM, 66_854 * KM, 24.79,
         9.925_0, 3.13, Rotation(268.056_595, 64.495_303, 284.95, 870.536_000_0, -0.006_499, 0.002_413), 0.538,
         -9.40, "Zones and belts of ammonia cloud, the Great Red Spot; no solid surface", JUPITER_AIR,
         Elements(5.202_887_00, 0.048_386_24, 1.304_396_95, 34.396_440_51, 14.728_479_83, 100.473_909_09,
                  -0.000_116_07, -0.000_132_53, -0.001_837_14, 3_034.746_127_75, 0.212_526_68, 0.204_691_06),
         temperature=165.0, material="jupiter"),
    Body("saturn", "Saturn", "gas giant", 3.793_118_7e16, 5.683_2e26, 60_268 * KM, 54_364 * KM, 10.44, 10.656,
         26.73, Rotation(40.589, 83.537, 38.90, 810.793_902_4, -0.036, -0.004), 0.499, -8.88,
         "Muted ammonia-cloud bands, the north-polar hexagon, and the brightest ring system", SATURN_AIR,
         Elements(9.536_675_94, 0.053_861_79, 2.485_991_87, 49.954_244_23, 92.598_878_31, 113.662_424_48,
                  -0.001_250_60, -0.000_509_91, 0.001_936_09, 1_222.493_622_01, -0.418_972_16, -0.288_677_94),
         rings=SATURN_RINGS, temperature=134.0, material="saturn"),
    Body("uranus", "Uranus", "ice giant", 5.793_939e15, 8.681_1e25, 25_559 * KM, 24_973 * KM, 8.87, -17.24,
         97.77, Rotation(257.311, -15.175, 203.81, -501.160_092_8), 0.488, -7.19,
         "Methane-tinted haze over water-ammonia-methane ices; it rolls on its side", URANUS_AIR,
         Elements(19.189_164_64, 0.047_257_44, 0.772_637_83, 313.238_104_51, 170.954_276_30, 74.016_925_03,
                  -0.001_961_76, -0.000_043_97, -0.002_429_39, 428.482_027_85, 0.408_052_81, 0.042_405_89),
         rings=URANUS_RINGS, temperature=76.0, material="uranus"),
    Body("neptune", "Neptune", "ice giant", 6.836_529e15, 1.024_09e26, 24_764 * KM, 24_341 * KM, 11.15, 16.11,
         28.32, Rotation(299.36, 43.46, 249.978, 541.139_775_7, model="neptune"), 0.442, -6.87,
         "Deep blue methane atmosphere, bright high clouds and the fastest winds in the Solar System",
         NEPTUNE_AIR,
         Elements(30.069_922_76, 0.008_590_48, 1.770_043_47, -55.120_029_69, 44.964_762_27, 131.784_225_74,
                  0.000_262_91, 0.000_051_05, 0.000_353_72, 218.459_453_25, -0.322_414_64, -0.005_086_64),
         temperature=72.0, material="neptune"),
    Body("pluto", "Pluto", "dwarf planet", 8.696e11, 1.303e22, 1_188.3 * KM, 1_188.3 * KM, 0.62, -153.293_5,
         122.53, Rotation(132.993, -6.163, 302.695, 56.362_522_5), 0.52, -1.0,
         "Nitrogen-ice plains (Sputnik Planitia), water-ice mountains, dark tholin-stained terrain", PLUTO_AIR,
         Elements(39.482_116_75, 0.248_827_30, 17.140_012_06, 238.929_038_33, 224.068_916_29, 110.303_936_84,
                  -0.000_315_96, 0.000_051_70, 0.000_048_18, 145.207_805_15, -0.040_629_42, -0.011_834_82),
         temperature=44.0, material="pluto"),
)

# Trans-Neptunian objects (SHR-016): the dwarf planets and the most-visited Kuiper belt object. Orbits from
# rounded osculating elements (JPL Small-Body Database: a, e, i, node, argument of perihelion and the time of
# perihelion), turned into mean elements at J2000 with Kepler's mean motion: positions within a few degrees.
# Sizes, masses and albedos: Eris (Holler et al. 2021), Haumea (Ortiz et al. 2017, its ring included; the
# triaxial body drawn as a spheroid), Makemake (Brown 2013), Sedna (Pál et al. 2012; mass assumed from a
# density of 1.5 g/cm³), Gonggong (Kiss et al. 2019), Quaoar (Morgado et al. 2023, both rings), Orcus (Brown &
# Butler 2023), Arrokoth (Spencer et al. 2020; mass from its shape at 0.235 g/cm³). Poles are unmeasured unless
# stated and are drawn at the ecliptic pole.
_ECLIPTIC_POLE = (270.0, 66.560_7)


def _tno_elements(a: float, e: float, i: float, node: float, argp: float, year: float, mean_anomaly: float) -> Elements:
    period = a ** 1.5  # years
    m2000 = mean_anomaly - 360.0 * (year - 2000.0) / period
    peri = node + argp
    return Elements(a, e, i, (peri + m2000) % 360.0, peri % 360.0, node, 0.0, 0.0, 0.0, 36_000.0 / period, 0.0, 0.0)


def _tno(id_: str, name: str, kind: str, mass: float, radius_km: float, polar_km: float, hours: float, albedo: float,
         h: float, surface: str, el: Elements, temperature: float, discovered: str, rings: Rings | None = None) -> Body:
    gm = mass * 6.674_30e-11
    r, c = radius_km * KM, polar_km * KM
    rot = Rotation(_ECLIPTIC_POLE[0], _ECLIPTIC_POLE[1], 0.0, 360.0 / (abs(hours) / 24.0))
    period = el.a_au ** 1.5
    facts = (("Orbit", f"{el.a_au:.1f} AU, e {el.e:.2f}, {period:,.0f} years"),
             ("Perihelion", f"{el.a_au * (1 - el.e):.1f} AU"), ("Aphelion", f"{el.a_au * (1 + el.e):.1f} AU"),
             ("Discovered", discovered))
    return Body(id_, name, kind, gm, mass, r, c, gm / (r * r), hours, 0.0, rot, albedo, h, surface, None, el,
                rings=rings, temperature=temperature, material="pluto", facts=facts)


TNOS: tuple[Body, ...] = (
    _tno("eris", "Eris", "dwarf planet", 1.6466e22, 1163.0, 1163.0, 15.79 * 24, 0.96, -1.21,
         "Frozen methane over water ice: the most reflective large body known",
         _tno_elements(67.86, 0.4361, 44.04, 35.95, 151.64, 2026.0, 211.6), 42.0, "2005"),
    _tno("haumea", "Haumea", "dwarf planet", 4.006e21, 1050.0, 537.0, 3.9154, 0.66, 0.23,
         "Crystalline water ice on a stretched, fast-spinning ellipsoid; a dark red spot",
         _tno_elements(43.18, 0.195, 28.21, 121.79, 240.89, 2133.0, 0.0), 50.0, "2004",
         Rings(((2_252.0 * KM, 2_322.0 * KM, 0.5, 0.8),), (0.86, 0.86, 0.88))),
    _tno("makemake", "Makemake", "dwarf planet", 3.1e21, 715.0, 715.0, 22.83, 0.81, -0.2,
         "Reddish methane and ethane ice, almost no atmosphere",
         _tno_elements(45.51, 0.159, 29.03, 79.27, 297.08, 2186.0, 0.0), 40.0, "2005"),
    _tno("gonggong", "Gonggong", "dwarf planet", 1.75e21, 615.0, 615.0, 22.4, 0.14, 1.8,
         "One of the reddest bodies known: water ice with traces of methane",
         _tno_elements(67.5, 0.500, 30.9, 336.8, 207.7, 1857.0, 0.0), 30.0, "2007"),
    _tno("quaoar", "Quaoar", "dwarf planet", 1.2e21, 555.0, 555.0, 17.68, 0.11, 2.4,
         "Crystalline water ice; two rings, one far outside its Roche limit",
         _tno_elements(43.15, 0.042, 7.99, 188.9, 147.5, 2075.0, 0.0), 44.0, "2002",
         Rings(((2_510.0 * KM, 2_530.0 * KM, 0.004, 0.6), (4_040.0 * KM, 4_075.0 * KM, 0.1, 0.7)),
               (0.78, 0.72, 0.66))),
    _tno("orcus", "Orcus", "dwarf planet", 6.348e20, 455.0, 455.0, 9.54 * 24, 0.23, 2.3,
         "Grey water ice with ammonia; the 'anti-Pluto' in the same 3:2 resonance",
         _tno_elements(39.34, 0.22, 20.57, 268.4, 73.7, 2143.0, 0.0), 42.0, "2004"),
    _tno("sedna", "Sedna", "dwarf planet", 7.85e20, 500.0, 500.0, 10.3, 0.32, 1.83,
         "Deep red tholins on methane and nitrogen ices; never closer to the Sun than 76 AU",
         _tno_elements(506.0, 0.8496, 11.93, 144.25, 311.29, 2076.1, 0.0), 12.0, "2003"),
    _tno("arrokoth", "Arrokoth", "kuiper belt object", 7.5e14, 9.0, 9.0, 15.92, 0.21, 11.1,
         "A red contact binary of two flattened lobes, unchanged for 4.5 billion years (New Horizons, 2019)",
         _tno_elements(44.58, 0.0417, 2.45, 158.99, 174.4, 2019.0, 319.0), 40.0, "2014"),
)
BODIES = BODIES + TNOS

# The main belt's four largest bodies (SHR-020). Orbits: rounded osculating elements and times of perihelion
# (JPL Small-Body Database: Ceres 2022 Dec 7, Vesta 2021 Dec 26, Pallas 2023 Mar 7, Hygiea 2022 Jul 15),
# turned into J2000 mean elements as for the TNOs. Positions are good to a few degrees over the game's dates.
# Sizes and masses: Ceres (Park et al. 2019, Dawn), Vesta (Russell et al. 2012, Dawn), Pallas (Marsset et al.
# 2020), Hygiea (Vernazza et al. 2020); poles: the IAU 2015 report for Ceres and Vesta, the ecliptic pole
# (unmeasured here) for Pallas and Hygiea. Each is drawn as a spheroid and landed on as its ellipsoid.


def _asteroid(id_: str, name: str, kind: str, mass: float, radius_km: float, polar_km: float, hours: float,
              albedo: float, h: float, surface: str, el: Elements, temperature: float, discovered: str,
              pole: tuple[float, float, float, float] | None = None) -> Body:
    gm = mass * 6.674_30e-11
    r, c = radius_km * KM, polar_km * KM
    if pole is None:
        rot = Rotation(_ECLIPTIC_POLE[0], _ECLIPTIC_POLE[1], 0.0, 360.0 / (abs(hours) / 24.0))
    else:
        rot = Rotation(*pole)
    period = el.a_au ** 1.5
    facts = (("Orbit", f"{el.a_au:.2f} AU, e {el.e:.2f}, i {el.i_deg:.1f}°, {period:.2f} years"),
             ("Perihelion", f"{el.a_au * (1 - el.e):.2f} AU"), ("Aphelion", f"{el.a_au * (1 + el.e):.2f} AU"),
             ("Rotation", f"{abs(hours):.2f} hours"), ("Discovered", discovered))
    return Body(id_, name, kind, gm, mass, r, c, gm / (r * r), hours, 0.0, rot, albedo, h, surface, None, el,
                temperature=temperature, material="moon", facts=facts)


ASTEROIDS: tuple[Body, ...] = (
    _asteroid("ceres", "Ceres", "dwarf planet", 9.3835e20, 482.1, 445.9, 9.074_17, 0.09, 3.34,
              "Dark clay and carbonate crust over a briny, ice-rich interior; bright salt deposits in Occator crater",
              _tno_elements(2.7666, 0.0796, 10.588, 80.25, 73.30, 2022.93, 0.0), 168.0, "1801 (Piazzi)",
              (291.418, 66.764, 170.65, 952.153_2)),
    _asteroid("vesta", "Vesta", "asteroid", 2.5908e20, 282.4, 223.2, 5.342_13, 0.42, 3.20,
              "Basaltic crust over an iron core; the giant Rheasilvia basin at the south pole",
              _tno_elements(2.3615, 0.0889, 7.142, 103.80, 151.10, 2021.98, 0.0), 180.0, "1807 (Olbers)",
              (309.031, 42.235, 285.39, 1617.332_942_8)),
    _asteroid("pallas", "Pallas", "asteroid", 2.04e20, 273.5, 224.0, 7.813_2, 0.15, 4.13,
              "Heavily cratered, hydrated silicate surface on a steeply inclined orbit",
              _tno_elements(2.7696, 0.2301, 34.927, 172.89, 310.93, 2023.18, 0.0), 164.0, "1802 (Olbers)"),
    _asteroid("hygiea", "Hygiea", "asteroid", 8.74e19, 220.0, 212.0, 13.83, 0.073, 5.43,
              "A nearly round, very dark carbonaceous body: the largest of the C-type asteroids",
              _tno_elements(3.1393, 0.1112, 3.83, 283.20, 312.49, 2022.54, 0.0), 160.0, "1849 (de Gasparis)"),
)


# Asteroid fields (SHR-020): dense clumps of rock to fly into and mine, one on an orbit typical of each of the
# main belt's large collisional families (proper elements: Nesvorný et al. 2015). The families are real; the
# clumps are the game's (a real belt has a rock every few hundred thousand kilometres). A field is a place,
# not a body: no mass, no surface, drawn as its rocks (``sim.sol.belts``).
FIELD_RADIUS = 1.0  # m: the "body" is a point; the rocks spread ``belts.FIELD_EXTENT`` around it


def field_body(id_: str, name: str, family: str, el: Elements | None, parent: str = "sun", system: str = "sol",
               note: str = "") -> Body:
    """An asteroid field's centre, on ``el`` (heliocentric) or, around another star, on its system's orbit."""
    facts = (("Field", "dense debris clump (the game's)"), ("Family", family))
    if el is not None:
        facts += (("Orbit", f"{el.a_au:.2f} AU, e {el.e:.2f}, i {el.i_deg:.1f}°"),)
    if note:
        facts += (("Note", note),)
    return Body(id_, name, FIELD_KIND, 0.0, 0.0, FIELD_RADIUS, FIELD_RADIUS, 0.0, 0.0, 0.0,
                Rotation(_ECLIPTIC_POLE[0], _ECLIPTIC_POLE[1], 0.0, 0.0), 0.0, 99.0,
                f"Tumbling rocks from metres to a hundred metres across: {family.lower()}", None, el, parent=parent,
                temperature=0.0, material="rock", facts=facts, system=system)


def _family_elements(name: str, a: float, e: float, i: float) -> Elements:
    """A family member's orbit: the family's proper a, e, i; node, perihelion and phase from the name (the
    members are spread round the Sun)."""
    import zlib

    h = zlib.crc32(name.encode())
    node, argp, m = (h % 3600) / 10.0, (h // 3600 % 3600) / 10.0, (h // 12_960_000 % 360)
    return _tno_elements(a, e, i, node, argp, 2000.0, float(m))


#: (id, name, family, proper a (AU), e, i (deg)).
FAMILY_FIELDS = (
    ("field-flora", "Flora Field", "Flora family (S-type)", 2.20, 0.14, 5.5),
    ("field-vesta", "Vesta Field", "Vesta family (V-type basalt)", 2.36, 0.10, 6.4),
    ("field-nysa", "Nysa Field", "Nysa-Polana complex", 2.42, 0.17, 3.0),
    ("field-eunomia", "Eunomia Field", "Eunomia family (S-type)", 2.64, 0.15, 13.0),
    ("field-koronis", "Koronis Field", "Koronis family (S-type)", 2.87, 0.05, 2.1),
    ("field-eos", "Eos Field", "Eos family (K-type)", 3.02, 0.08, 10.0),
    ("field-themis", "Themis Field", "Themis family (C-type)", 3.13, 0.15, 1.1),
    ("field-hygiea", "Hygiea Field", "Hygiea family (C-type)", 3.14, 0.13, 5.2),
)
FIELDS: tuple[Body, ...] = tuple(field_body(i, n, f, _family_elements(n, a, e, inc)) for i, n, f, a, e, inc in FAMILY_FIELDS)
BODIES = BODIES + ASTEROIDS + FIELDS

BY_ID: dict[str, Body] = {b.id: b for b in BODIES}
PLANETS: tuple[Body, ...] = tuple(b for b in BODIES if b.elements is not None)

#: The Moon's mass as a share of the Earth-Moon system's (DE440: Earth/Moon mass ratio 81.300 568 9).
MOON_MASS_SHARE = 1.0 / (1.0 + 81.300_568_9)


def body(body_id: str) -> Body:
    try:
        return BY_ID[body_id]
    except KeyError:
        raise KeyError(f"no Solar System body {body_id!r}") from None
