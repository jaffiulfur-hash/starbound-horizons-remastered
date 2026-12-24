"""Astronomical reference frames and stellar photometry (SHR-002 to SHR-005).

Frames (all right-handed, unit vectors as ``(x, y, z)``):

* **Equatorial (ICRS/J2000):** x towards the March equinox (RA 0, Dec 0), z towards the north celestial
  pole. Catalogue positions (HYG) are in this frame.
* **Ecliptic (J2000):** the equatorial frame turned about x by the obliquity of the ecliptic, so z points
  to the north ecliptic pole. The Solar System's orbits lie near its xy plane.
* **Galactic (IAU 1958, J2000 realisation):** x towards the Galactic Centre (l = 0, b = 0), y towards
  l = 90 degrees (the direction of the Sun's orbit around the centre), z towards the north galactic pole.
  The rotation matrix is the one adopted for Hipparcos (ESA 1997, vol. 1, section 1.5.3).
* **Render:** the 3D engine's space (``gfx``): X and Z are the game plane, Y is up. In the Solar System
  the game plane is the ecliptic and up is the north ecliptic pole: render = (x_ecl, z_ecl, -y_ecl), a
  proper rotation, so the sky is not mirrored. (A game-plane position (x, y) is therefore ecliptic
  (x, -y).)

Photometry: magnitudes are Johnson V. A star of apparent magnitude 0 has flux 1 in the *sky flux unit*
the renderer uses (``flux``); surface brightness in magnitudes per square arcsecond converts to sky flux
units per steradian with ``surface_brightness_to_radiance``.
"""

from __future__ import annotations

import math
from typing import Sequence

Vec3 = tuple[float, float, float]

#: Obliquity of the ecliptic at J2000.0: 84,381.448 arcseconds (IAU 1976, as used with the J2000 frame).
OBLIQUITY_J2000 = math.radians(84381.448 / 3600.0)

#: Equatorial (ICRS) to galactic rotation (Hipparcos, ESA 1997): galactic = A @ equatorial.
EQUATORIAL_TO_GALACTIC: tuple[Vec3, Vec3, Vec3] = (
    (-0.0548755604162154, -0.8734370902348850, -0.4838350155487132),
    (0.4941094278755837, -0.4448296299600112, 0.7469822444972189),
    (-0.8676661490190047, -0.1980763734312015, 0.4559837761750669),
)

ARCSEC_PER_RADIAN = 180.0 / math.pi * 3600.0
#: Square arcseconds in a steradian.
ARCSEC2_PER_SR = ARCSEC_PER_RADIAN * ARCSEC_PER_RADIAN

#: The naked-eye limit under a dark sky: the bundled catalogue goes this faint.
NAKED_EYE_LIMIT = 6.5


# Vectors and matrices ---------------------------------------------------------------------------------------
def mat_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vec3:
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def transpose(m: Sequence[Sequence[float]]) -> tuple[Vec3, Vec3, Vec3]:
    return ((m[0][0], m[1][0], m[2][0]), (m[0][1], m[1][1], m[2][1]), (m[0][2], m[1][2], m[2][2]))


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> tuple[Vec3, Vec3, Vec3]:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))  # type: ignore[return-value]
                 for i in range(3))


def normalize(v: Sequence[float]) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n == 0.0:
        raise ValueError("cannot normalise a zero vector")
    return (v[0] / n, v[1] / n, v[2] / n)


# Spherical coordinates --------------------------------------------------------------------------------------
def radec_to_vector(ra: float, dec: float) -> Vec3:
    """Right ascension and declination (radians) to a unit vector in the equatorial frame."""
    cd = math.cos(dec)
    return (cd * math.cos(ra), cd * math.sin(ra), math.sin(dec))


def vector_to_radec(v: Sequence[float]) -> tuple[float, float]:
    """Unit vector (equatorial) to (RA in [0, 2 pi), Dec), radians."""
    x, y, z = normalize(v)
    return math.atan2(y, x) % (2 * math.pi), math.asin(max(-1.0, min(1.0, z)))


def lonlat_to_vector(lon: float, lat: float) -> Vec3:
    """Longitude and latitude (radians) in any of the frames to a unit vector in it."""
    return radec_to_vector(lon, lat)


def vector_to_lonlat(v: Sequence[float]) -> tuple[float, float]:
    return vector_to_radec(v)


# Frame changes ----------------------------------------------------------------------------------------------
def equatorial_to_galactic(v: Sequence[float]) -> Vec3:
    return mat_vec(EQUATORIAL_TO_GALACTIC, v)


def galactic_to_equatorial(v: Sequence[float]) -> Vec3:
    return mat_vec(transpose(EQUATORIAL_TO_GALACTIC), v)


def equatorial_to_ecliptic(v: Sequence[float], obliquity: float = OBLIQUITY_J2000) -> Vec3:
    c, s = math.cos(obliquity), math.sin(obliquity)
    return (v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2])


def ecliptic_to_equatorial(v: Sequence[float], obliquity: float = OBLIQUITY_J2000) -> Vec3:
    c, s = math.cos(obliquity), math.sin(obliquity)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])


def ecliptic_to_render(v: Sequence[float]) -> Vec3:
    """Ecliptic to the engine's render space (game plane = ecliptic, up = north ecliptic pole)."""
    return (v[0], v[2], -v[1])


def render_to_ecliptic(v: Sequence[float]) -> Vec3:
    return (v[0], -v[2], v[1])


def equatorial_to_render(v: Sequence[float]) -> Vec3:
    return ecliptic_to_render(equatorial_to_ecliptic(v))


def _columns(f) -> tuple[Vec3, Vec3, Vec3]:  # type: ignore[no-untyped-def]
    """The matrix of a linear map given as a function (its images of the basis are the columns)."""
    cols = [f(e) for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
    return ((cols[0][0], cols[1][0], cols[2][0]), (cols[0][1], cols[1][1], cols[2][1]),
            (cols[0][2], cols[1][2], cols[2][2]))


#: Render space to galactic (Solar System observer): render -> ecliptic -> equatorial -> galactic.
RENDER_TO_GALACTIC = _columns(lambda v: equatorial_to_galactic(ecliptic_to_equatorial(render_to_ecliptic(v))))
#: Equatorial to render, as a matrix (for converting a whole catalogue at once).
EQUATORIAL_TO_RENDER = _columns(equatorial_to_render)


def angular_separation(a: Sequence[float], b: Sequence[float]) -> float:
    """Angle between two unit vectors (radians), accurate at small and large angles."""
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    return math.atan2(math.sqrt(sum(c * c for c in cross)), sum(x * y for x, y in zip(a, b)))


# Photometry -------------------------------------------------------------------------------------------------
def flux(magnitude: float) -> float:
    """Flux in sky flux units (magnitude 0 = 1)."""
    return 10.0 ** (-0.4 * magnitude)


def magnitude(flux_value: float) -> float:
    return -2.5 * math.log10(flux_value)


def apparent_magnitude(absolute: float, distance_pc: float) -> float:
    """Apparent magnitude of a star of absolute magnitude ``absolute`` at ``distance_pc`` parsecs
    (no extinction)."""
    return absolute + 5.0 * math.log10(max(distance_pc, 1e-6) / 10.0)


def absolute_magnitude_from_luminosity(luminosity_lsun: float) -> float:
    """Absolute V magnitude from luminosity in solar units, treating the luminosity as visual (the
    bolometric correction is left out: within a few tenths of a magnitude for F to K stars, and the
    game's star classes carry no more precision than that)."""
    from starbound_remastered.core.units import SUN_ABSOLUTE_MAGNITUDE_V

    return SUN_ABSOLUTE_MAGNITUDE_V - 2.5 * math.log10(max(luminosity_lsun, 1e-9))


def bv_to_temperature(bv: float) -> float:
    """Effective temperature (K) from the B-V colour index (Ballesteros 2012, EPL 97, 34008); valid for
    about -0.4 < B-V < 2.0 (clamped to that)."""
    bv = max(-0.4, min(2.0, bv))
    return 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))


def surface_brightness_to_radiance(mag_per_arcsec2: float) -> float:
    """Surface brightness (mag/arcsec²) to sky flux units per steradian."""
    return flux(mag_per_arcsec2) * ARCSEC2_PER_SR


def radiance_to_surface_brightness(radiance: float) -> float:
    return magnitude(radiance / ARCSEC2_PER_SR)
