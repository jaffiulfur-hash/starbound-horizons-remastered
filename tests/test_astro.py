"""Reference frames and photometry (``sim.astro``) against published values."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.sim import astro


def close_deg(a: float, b: float, tol: float) -> bool:
    return abs((a - b + 180.0) % 360.0 - 180.0) <= tol


def test_galactic_centre_and_pole_in_equatorial_coordinates() -> None:
    # The IAU galactic centre (l = 0, b = 0) is at RA 266.405, Dec -28.936 (J2000); the north galactic pole
    # at RA 192.859, Dec +27.128.
    ra, dec = astro.vector_to_radec(astro.galactic_to_equatorial(astro.lonlat_to_vector(0.0, 0.0)))
    assert close_deg(math.degrees(ra), 266.405, 0.01) and abs(math.degrees(dec) + 28.936) < 0.01
    ra, dec = astro.vector_to_radec(astro.galactic_to_equatorial((0.0, 0.0, 1.0)))
    assert close_deg(math.degrees(ra), 192.859, 0.01) and abs(math.degrees(dec) - 27.128) < 0.01


def test_north_ecliptic_pole() -> None:
    # RA 18h (270 degrees), Dec 90 - obliquity (66.56 degrees).
    ra, dec = astro.vector_to_radec(astro.ecliptic_to_equatorial((0.0, 0.0, 1.0)))
    assert close_deg(math.degrees(ra), 270.0, 1e-6) and abs(math.degrees(dec) - 66.5607) < 1e-3


def test_round_trips_and_rotations_are_proper() -> None:
    v = astro.normalize((0.3, -0.5, 0.81))
    for there, back in ((astro.equatorial_to_galactic, astro.galactic_to_equatorial),
                        (astro.equatorial_to_ecliptic, astro.ecliptic_to_equatorial),
                        (astro.ecliptic_to_render, astro.render_to_ecliptic)):
        w = back(there(v))
        assert all(abs(a - b) < 1e-12 for a, b in zip(v, w))
    for m in (astro.EQUATORIAL_TO_GALACTIC, astro.RENDER_TO_GALACTIC, astro.EQUATORIAL_TO_RENDER):
        # Orthonormal with determinant +1: a rotation, so the sky is never mirrored.
        mt = astro.transpose(m)
        eye = astro.mat_mul(m, mt)
        assert all(abs(eye[i][j] - (i == j)) < 1e-9 for i in range(3) for j in range(3))
        det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
               + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        assert det == pytest.approx(1.0, abs=1e-9)


def test_render_space_up_is_the_north_ecliptic_pole() -> None:
    assert astro.ecliptic_to_render((0.0, 0.0, 1.0)) == (0.0, 1.0, 0.0)
    up = astro.equatorial_to_render(astro.ecliptic_to_equatorial((0.0, 0.0, 1.0)))
    assert up == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)


def test_spherical_coordinates() -> None:
    for ra, dec in ((0.0, 0.0), (1.0, 0.5), (5.9, -1.2)):
        r2, d2 = astro.vector_to_radec(astro.radec_to_vector(ra, dec))
        assert r2 == pytest.approx(ra) and d2 == pytest.approx(dec)
    a = astro.radec_to_vector(0.0, 0.0)
    b = astro.radec_to_vector(1e-7, 0.0)
    assert astro.angular_separation(a, b) == pytest.approx(1e-7, rel=1e-6)  # stable at tiny angles
    assert astro.angular_separation(a, (-1.0, 0.0, 0.0)) == pytest.approx(math.pi)


def test_photometry() -> None:
    assert astro.flux(0.0) == 1.0
    assert astro.flux(5.0) == pytest.approx(0.01)  # five magnitudes: a factor of 100
    assert astro.magnitude(astro.flux(3.7)) == pytest.approx(3.7)
    assert astro.apparent_magnitude(4.83, 10.0) == pytest.approx(4.83)
    # The Sun from 1 AU: -26.74.
    assert astro.apparent_magnitude(4.83, 1.0 / 206264.806) == pytest.approx(-26.74, abs=0.02)
    assert astro.absolute_magnitude_from_luminosity(1.0) == pytest.approx(4.83)
    assert astro.absolute_magnitude_from_luminosity(100.0) == pytest.approx(4.83 - 5.0)
    sb = 21.9
    assert astro.radiance_to_surface_brightness(astro.surface_brightness_to_radiance(sb)) == pytest.approx(sb)


def test_colour_temperature() -> None:
    assert 5600 < astro.bv_to_temperature(0.656) < 5950  # the Sun
    assert 9500 < astro.bv_to_temperature(0.0) < 10500  # Vega-like
    assert astro.bv_to_temperature(1.85) < 3700  # Betelgeuse-like
    assert astro.bv_to_temperature(-1.0) == astro.bv_to_temperature(-0.4)  # clamped to the fit's range
