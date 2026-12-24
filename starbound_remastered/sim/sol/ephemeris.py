"""Where the Solar System's bodies are, and how they are turned, at a given moment.

**Epoch and time scale.** Simulation time ``t`` is seconds of Terrestrial Time (TT) since J2000.0
(2000-01-01 12:00:00 TT, JD 2451545.0). TT and TDB differ by under 2 ms, which nothing here can resolve, so
``t`` serves both. Clock displays convert to UTC with a fixed ``DELTA_T_UTC`` (TT - UTC = 69.184 s since
the 2017 leap second; no leap second has been added since, and dates before 2017 show up to 5 s late).

**Frame.** Heliocentric, mean ecliptic and equinox of J2000 (``sim.astro``'s ecliptic frame), in metres
and metres per second.

* **Planets and Pluto:** Standish's mean Keplerian elements (``sim.sol.bodies``), each propagated as an
  ellipse with Kepler's equation solved by Newton's method. Standish quotes errors of tens of arcseconds to
  a few arcminutes between 1800 and 2050 (Earth-Moon barycentre: 15", Jupiter: 400"); the game clock is
  kept inside that span (``EPOCH_RANGE``).
* **Earth and Moon:** the Moon's geocentric position from the principal terms of ELP-2000/82 as given by
  Meeus (*Astronomical Algorithms*, 2nd ed., ch. 47: the largest 30 longitude, 23 distance and 16 latitude
  terms; about 10" and 20 km), precessed from the ecliptic of date to J2000. The Earth and the Moon sit
  about the barycentre in inverse proportion to their masses.
* **Orientation:** IAU 2015 rotation models (pole and prime meridian), with the Moon's physical
  libration terms and Neptune's pole nutation. :func:`orientation` returns the body-fixed axes in the
  ecliptic frame: x at the prime meridian on the equator, z to the north pole.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from starbound_remastered.core.units import AU, GM_SUN
from starbound_remastered.sim import astro
from starbound_remastered.sim.sol.bodies import BY_ID, MOON_MASS_SHARE, Body, Elements

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]  # rows

DAY = 86_400.0
CENTURY = 36_525.0 * DAY
JD_J2000 = 2_451_545.0
DELTA_T_UTC = 69.184  # TT - UTC, s (37 leap seconds + 32.184 s), the value since 2017
UNIX_J2000_NOON = 946_728_000.0  # 2000-01-01 12:00:00 UTC as a Unix time
#: Standish's elements are valid from 1800 to 2050: the clock is clamped inside (TT seconds from J2000).
EPOCH_RANGE = (-200.0 * 365.25 * DAY, 50.0 * 365.25 * DAY - 2 * DAY)

_DEG = math.pi / 180.0


def from_unix(unix_seconds: float) -> float:
    """Simulation time (TT seconds since J2000) for a Unix (UTC) time, with today's TT - UTC."""
    return unix_seconds - UNIX_J2000_NOON + DELTA_T_UTC


def to_unix(t: float) -> float:
    return t + UNIX_J2000_NOON - DELTA_T_UTC


def clamp_epoch(t: float) -> float:
    return max(EPOCH_RANGE[0], min(EPOCH_RANGE[1], t))


def julian_date(t: float) -> float:
    return JD_J2000 + t / DAY


def utc_parts(t: float) -> tuple[int, int, int, int, int, float]:
    """Calendar date and time (UTC) of simulation time ``t``: year, month, day, hour, minute, second."""
    jd = julian_date(t - DELTA_T_UTC) + 0.5
    z = math.floor(jd)
    f = jd - z
    alpha = math.floor((z - 1_867_216.25) / 36_524.25)
    a = z + 1 + alpha - math.floor(alpha / 4)
    b = a + 1524
    c = math.floor((b - 122.1) / 365.25)
    d = math.floor(365.25 * c)
    e = math.floor((b - d) / 30.6001)
    day = b - d - math.floor(30.6001 * e)
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    seconds = f * DAY
    hour = int(seconds // 3600)
    minute = int(seconds % 3600 // 60)
    return int(year), int(month), int(day), hour, minute, seconds % 60


def from_utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: float = 0.0) -> float:
    """Simulation time for a UTC calendar date (Gregorian)."""
    if month <= 2:
        year -= 1
        month += 12
    a = year // 100
    b = 2 - a + a // 4
    jd = math.floor(365.25 * (year + 4716)) + math.floor(30.6001 * (month + 1)) + day + b - 1524.5
    jd += (hour + minute / 60.0 + second / 3600.0) / 24.0
    return (jd - JD_J2000) * DAY + DELTA_T_UTC


def format_utc(t: float) -> str:
    y, mo, d, h, mi, s = utc_parts(t)
    return f"{y:04d}-{mo:02d}-{d:02d} {h:02d}:{mi:02d}:{int(s):02d} UTC"


# Kepler -------------------------------------------------------------------------------------------------
def solve_kepler(mean_anomaly: float, e: float) -> float:
    """The eccentric anomaly E with E - e sin E = M (radians), to 1e-13."""
    m = math.remainder(mean_anomaly, 2.0 * math.pi)
    ea = m + e * math.sin(m) if e < 0.8 else math.pi * (1 if m >= 0 else -1)
    for _ in range(30):
        f = ea - e * math.sin(ea) - m
        step = f / (1.0 - e * math.cos(ea))
        ea -= step
        if abs(step) < 1e-13:
            break
    return ea


@dataclass(frozen=True)
class Orbit:
    """Osculating elements at an instant (heliocentric ecliptic J2000): a in metres, angles in radians."""

    a: float
    e: float
    i: float
    node: float
    peri: float  # argument of perihelion
    mean_anomaly: float
    mu: float

    def state(self) -> tuple[Vec3, Vec3]:
        e, a = self.e, self.a
        ea = solve_kepler(self.mean_anomaly, e)
        cos_e, sin_e = math.cos(ea), math.sin(ea)
        b = a * math.sqrt(1.0 - e * e)
        x, y = a * (cos_e - e), b * sin_e
        n = math.sqrt(self.mu / a ** 3)
        rate = n / (1.0 - e * cos_e)
        vx, vy = -a * sin_e * rate, b * cos_e * rate
        return _rotate_orbit(x, y, self.node, self.i, self.peri), _rotate_orbit(vx, vy, self.node, self.i, self.peri)

    @property
    def period(self) -> float:
        return 2.0 * math.pi * math.sqrt(self.a ** 3 / self.mu)


def _rotate_orbit(x: float, y: float, node: float, inc: float, peri: float) -> Vec3:
    co, so = math.cos(node), math.sin(node)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(peri), math.sin(peri)
    return ((co * cw - so * sw * ci) * x + (-co * sw - so * cw * ci) * y,
            (so * cw + co * sw * ci) * x + (-so * sw + co * cw * ci) * y,
            (sw * si) * x + (cw * si) * y)


def mean_orbit(el: Elements, t: float, mu: float) -> Orbit:
    """Standish's mean elements at ``t`` (TT seconds from J2000)."""
    tc = t / CENTURY
    a = (el.a_au + el.a_rate * tc) * AU
    e = el.e + el.e_rate * tc
    i = (el.i_deg + el.i_rate * tc) * _DEG
    lon = (el.l_deg + el.l_rate * tc) * _DEG
    peri_lon = (el.peri_deg + el.peri_rate * tc) * _DEG
    node = (el.node_deg + el.node_rate * tc) * _DEG
    return Orbit(a, e, i, node, peri_lon - node, lon - peri_lon, mu)


def osculating(r: Sequence[float], v: Sequence[float], mu: float) -> dict[str, float]:
    """Two-body elements of a state relative to a body of ``mu``: semi-major axis (negative when
    hyperbolic), eccentricity, periapsis and apoapsis distances (apoapsis ``inf`` when unbound), period
    (``inf`` when unbound), inclination to the ecliptic (radians) and specific orbital energy."""
    rx, ry, rz = r
    vx, vy, vz = v
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    v2 = vx * vx + vy * vy + vz * vz
    energy = v2 / 2.0 - mu / rn
    hx, hy, hz = ry * vz - rz * vy, rz * vx - rx * vz, rx * vy - ry * vx
    h2 = hx * hx + hy * hy + hz * hz
    e = math.sqrt(max(0.0, 1.0 + 2.0 * energy * h2 / (mu * mu)))
    if abs(energy) < 1e-12:
        a = math.inf
    else:
        a = -mu / (2.0 * energy)
    peri = h2 / mu / (1.0 + e)
    if energy < 0:
        apo = a * (1.0 + e)
        period = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    else:
        apo = math.inf
        period = math.inf
    inc = math.acos(max(-1.0, min(1.0, hz / math.sqrt(h2)))) if h2 > 0 else 0.0
    return {"a": a, "e": e, "periapsis": peri, "apoapsis": apo, "period": period, "inclination": inc,
            "energy": energy}


# The Moon (Meeus ch. 47) -----------------------------------------------------------------------------------
# (D, M, M', F, longitude 1e-6 deg, distance 1e-3 km)
_MOON_LR = (
    (0, 0, 1, 0, 6_288_774, -20_905_355), (2, 0, -1, 0, 1_274_027, -3_699_111), (2, 0, 0, 0, 658_314, -2_955_968),
    (0, 0, 2, 0, 213_618, -569_925), (0, 1, 0, 0, -185_116, 48_888), (0, 0, 0, 2, -114_332, -3_149),
    (2, 0, -2, 0, 58_793, 246_158), (2, -1, -1, 0, 57_066, -152_138), (2, 0, 1, 0, 53_322, -170_733),
    (2, -1, 0, 0, 45_758, -204_586), (0, 1, -1, 0, -40_923, -129_620), (1, 0, 0, 0, -34_720, 108_743),
    (0, 1, 1, 0, -30_383, 104_755), (2, 0, 0, -2, 15_327, 10_321), (0, 0, 1, 2, -12_528, 0),
    (0, 0, 1, -2, 10_980, 79_661), (4, 0, -1, 0, 10_675, -34_782), (0, 0, 3, 0, 10_034, -23_210),
    (4, 0, -2, 0, 8_548, -21_636), (2, 1, -1, 0, -7_888, 24_208), (2, 1, 0, 0, -6_766, 30_824),
    (1, 0, -1, 0, -5_163, -8_379), (1, 1, 0, 0, 4_987, -16_675), (2, -1, 1, 0, 4_036, -12_831),
    (2, 0, 2, 0, 3_994, -10_445), (4, 0, 0, 0, 3_861, -11_650), (2, 0, -3, 0, 3_665, 14_403),
    (0, 1, -2, 0, -2_689, -7_003), (2, 0, -1, 2, -2_602, 0), (2, -1, -2, 0, 2_390, 10_056),
)
# (D, M, M', F, latitude 1e-6 deg)
_MOON_B = (
    (0, 0, 0, 1, 5_128_122), (0, 0, 1, 1, 280_602), (0, 0, 1, -1, 277_693), (2, 0, 0, -1, 173_237),
    (2, 0, -1, 1, 55_413), (2, 0, -1, -1, 46_271), (2, 0, 0, 1, 32_573), (0, 0, 2, 1, 17_198),
    (2, 0, 1, -1, 9_266), (0, 0, 2, -1, 8_822), (2, -1, 0, -1, 8_216), (2, 0, -2, -1, 4_324),
    (2, 0, 1, 1, 4_200), (2, 1, 0, -1, -3_359), (2, -1, -1, 1, 2_463), (2, -1, 0, 1, 2_211),
)


def moon_geocentric(t: float) -> Vec3:
    """The Moon's position relative to the Earth's centre (m, ecliptic J2000)."""
    tc = t / CENTURY
    lp = 218.316_447_7 + 481_267.881_234_21 * tc - 0.001_578_6 * tc * tc
    d = 297.850_192_1 + 445_267.111_403_4 * tc - 0.001_881_9 * tc * tc
    m = 357.529_109_2 + 35_999.050_290_9 * tc - 0.000_153_6 * tc * tc
    mp = 134.963_396_4 + 477_198.867_505_5 * tc + 0.008_741_4 * tc * tc
    f = 93.272_095_0 + 483_202.017_523_3 * tc - 0.003_653_9 * tc * tc
    a1 = (119.75 + 131.849 * tc) * _DEG
    a2 = (53.09 + 479_264.290 * tc) * _DEG
    a3 = (313.45 + 481_266.484 * tc) * _DEG
    ecc = 1.0 - 0.002_516 * tc - 0.000_007_4 * tc * tc
    dr, mr, mpr, fr = d * _DEG, m * _DEG, mp * _DEG, f * _DEG
    sl = sr = sb = 0.0
    for cd, cm, cmp, cf, lon, dist in _MOON_LR:
        arg = cd * dr + cm * mr + cmp * mpr + cf * fr
        k = ecc ** abs(cm)
        sl += lon * k * math.sin(arg)
        sr += dist * k * math.cos(arg)
    for cd, cm, cmp, cf, lat in _MOON_B:
        arg = cd * dr + cm * mr + cmp * mpr + cf * fr
        sb += lat * ecc ** abs(cm) * math.sin(arg)
    lpr = lp * _DEG
    sl += 3958 * math.sin(a1) + 1962 * math.sin(lpr - fr) + 318 * math.sin(a2)
    sb += (-2235 * math.sin(lpr) + 382 * math.sin(a3) + 175 * math.sin(a1 - fr) + 175 * math.sin(a1 + fr)
           + 127 * math.sin(lpr - mpr) - 115 * math.sin(lpr + mpr))
    lon_date = lp + sl * 1e-6
    lat = sb * 1e-6 * _DEG
    dist = (385_000.56 + sr * 1e-3) * 1000.0
    # Ecliptic of date to J2000: undo the general precession in longitude (Lieske 1977, 5029.0966"/cy).
    lon = (lon_date - (5_029.096_6 * tc + 1.111_13 * tc * tc) / 3600.0) * _DEG
    cb = math.cos(lat)
    return (dist * cb * math.cos(lon), dist * cb * math.sin(lon), dist * math.sin(lat))


# States --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class BodyState:
    body: Body
    pos: Vec3  # m, heliocentric ecliptic J2000
    vel: Vec3  # m/s


def _emb_orbit(t: float) -> Orbit:
    el = BY_ID["earth"].elements
    assert el is not None
    return mean_orbit(el, t, GM_SUN + BY_ID["earth"].gm + BY_ID["moon"].gm)


_ORBIT_DT = 60.0


def _orbit_state(orbit_at, t: float) -> tuple[Vec3, Vec3]:  # type: ignore[no-untyped-def]
    """Position from the mean elements at ``t`` and the velocity that position actually has: the central
    difference over two minutes. (The two-body velocity of the instantaneous ellipse leaves out the
    elements' own drift, a few tenths of a metre per second: enough to make a ship parked on the ground
    slide against it.)"""
    p = orbit_at(t).state()[0]
    a = orbit_at(t - _ORBIT_DT).state()[0]
    b = orbit_at(t + _ORBIT_DT).state()[0]
    return p, tuple((b[i] - a[i]) / (2 * _ORBIT_DT) for i in range(3))  # type: ignore[return-value]


def planet_state(b: Body, t: float) -> tuple[Vec3, Vec3]:
    el = b.elements
    assert el is not None
    return _orbit_state(lambda tt: mean_orbit(el, tt, GM_SUN + b.gm), t)


_MOON_DT = 60.0


def moon_geocentric_state(t: float) -> tuple[Vec3, Vec3]:
    """The Moon's geocentric position and velocity (central difference of the series over 2 minutes)."""
    p = moon_geocentric(t)
    a = moon_geocentric(t - _MOON_DT)
    b = moon_geocentric(t + _MOON_DT)
    return p, tuple((b[i] - a[i]) / (2 * _MOON_DT) for i in range(3))  # type: ignore[return-value]


def states(t: float) -> dict[str, BodyState]:
    """Every body's heliocentric state at ``t``."""
    out: dict[str, BodyState] = {"sun": BodyState(BY_ID["sun"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))}
    emb_p, emb_v = _orbit_state(_emb_orbit, t)
    mg, mv = moon_geocentric_state(t)
    k = MOON_MASS_SHARE
    out["earth"] = BodyState(BY_ID["earth"], tuple(emb_p[i] - k * mg[i] for i in range(3)),  # type: ignore[arg-type]
                             tuple(emb_v[i] - k * mv[i] for i in range(3)))
    out["moon"] = BodyState(BY_ID["moon"], tuple(emb_p[i] + (1 - k) * mg[i] for i in range(3)),  # type: ignore[arg-type]
                            tuple(emb_v[i] + (1 - k) * mv[i] for i in range(3)))
    for b in BY_ID.values():
        if b.elements is not None and b.id != "earth":
            p, v = planet_state(b, t)
            out[b.id] = BodyState(b, p, v)
    return out


# Orientation ----------------------------------------------------------------------------------------------
def _moon_rotation(d: float, tc: float) -> tuple[float, float, float]:
    e = [0.0] + [x * _DEG for x in (
        125.045 - 0.052_992_1 * d, 250.089 - 0.105_984_2 * d, 260.008 + 13.012_000_9 * d,
        176.625 + 13.340_715_4 * d, 357.529 + 0.985_600_3 * d, 311.589 + 26.405_708_4 * d,
        134.963 + 13.064_993_0 * d, 276.617 + 0.328_714_6 * d, 34.226 + 1.748_487_7 * d,
        15.134 - 0.158_976_3 * d, 119.743 + 0.003_609_6 * d, 239.961 + 0.164_357_3 * d,
        25.053 + 12.959_008_8 * d)]
    s, c = math.sin, math.cos
    ra = (269.9949 + 0.0031 * tc - 3.8787 * s(e[1]) - 0.1204 * s(e[2]) + 0.0700 * s(e[3]) - 0.0172 * s(e[4])
          + 0.0072 * s(e[6]) - 0.0052 * s(e[10]) + 0.0043 * s(e[13]))
    dec = (66.5392 + 0.0130 * tc + 1.5419 * c(e[1]) + 0.0239 * c(e[2]) - 0.0278 * c(e[3]) + 0.0068 * c(e[4])
           - 0.0029 * c(e[6]) + 0.0009 * c(e[7]) + 0.0008 * c(e[10]) - 0.0009 * c(e[13]))
    w = (38.3213 + 13.176_358_15 * d - 1.4e-12 * d * d + 3.5610 * s(e[1]) + 0.1208 * s(e[2]) - 0.0642 * s(e[3])
         + 0.0158 * s(e[4]) + 0.0252 * s(e[5]) - 0.0066 * s(e[6]) - 0.0047 * s(e[7]) - 0.0046 * s(e[8])
         + 0.0028 * s(e[9]) + 0.0052 * s(e[10]) + 0.0040 * s(e[11]) + 0.0019 * s(e[12]) - 0.0044 * s(e[13]))
    return ra, dec, w


def rotation_angles(b: Body, t: float) -> tuple[float, float, float]:
    """The IAU pole right ascension, declination and prime meridian angle W (degrees) at ``t``."""
    d = t / DAY
    tc = t / CENTURY
    rot = b.rotation
    if rot.model == "moon":
        return _moon_rotation(d, tc)
    ra = rot.ra0 + rot.ra_rate * tc
    dec = rot.dec0 + rot.dec_rate * tc
    w = rot.w0 + rot.w_rate * d
    if rot.model == "neptune":
        n = (357.85 + 52.316 * tc) * _DEG
        ra += 0.70 * math.sin(n)
        dec -= 0.51 * math.cos(n)
        w -= 0.48 * math.sin(n)
    return ra, dec, w


def orientation(b: Body, t: float) -> Mat3:
    """The body-fixed axes (x: prime meridian on the equator, y: 90° east, z: north pole) as rows, in the
    ecliptic J2000 frame. ``body_vector = M · ecliptic_vector``."""
    if b.rotation.model == "galaxy":  # a galaxy world turns as the galaxy draws it (``sim.planet.system``)
        from starbound_remastered.sim.planet.system import axes

        return axes(b, t)  # type: ignore[no-any-return]
    if b.rotation.model == "locked":  # a tidally locked planet of another system faces its star
        from starbound_remastered.sim.sol.systems import locked_axes

        return locked_axes(b, t)
    ra, dec, w = rotation_angles(b, t)
    ra, dec, w = ra * _DEG, dec * _DEG, w * _DEG
    # Equatorial axes: node of the body's equator on the ICRF equator at RA + 90°.
    pole = (math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec))
    node = (-math.sin(ra), math.cos(ra), 0.0)
    third = (pole[1] * node[2] - pole[2] * node[1], pole[2] * node[0] - pole[0] * node[2],
             pole[0] * node[1] - pole[1] * node[0])
    cw, sw = math.cos(w), math.sin(w)
    x_eq = tuple(cw * node[i] + sw * third[i] for i in range(3))
    y_eq = tuple(-sw * node[i] + cw * third[i] for i in range(3))
    rows = tuple(astro.equatorial_to_ecliptic(v) for v in (x_eq, y_eq, pole))
    return rows  # type: ignore[return-value]


def to_body(m: Mat3, v: Sequence[float]) -> Vec3:
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def from_body(m: Mat3, v: Sequence[float]) -> Vec3:
    return (m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
            m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
            m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2])


def planetographic(m: Mat3, rel: Sequence[float]) -> tuple[float, float, float]:
    """Latitude and east longitude (radians, longitude in [0, 2π)) and distance of a point ``rel`` (ecliptic,
    relative to the body's centre)."""
    x, y, z = to_body(m, rel)
    r = math.sqrt(x * x + y * y + z * z)
    return math.asin(max(-1.0, min(1.0, z / r))) if r > 0 else 0.0, math.atan2(y, x) % (2 * math.pi), r


def surface_velocity(b: Body, m: Mat3, rel: Sequence[float]) -> Vec3:
    """Velocity (ecliptic, m/s) of a point co-rotating with the body at ``rel`` from its centre."""
    w = b.rotation_rate
    pole = m[2]
    return (w * (pole[1] * rel[2] - pole[2] * rel[1]), w * (pole[2] * rel[0] - pole[0] * rel[2]),
            w * (pole[0] * rel[1] - pole[1] * rel[0]))
