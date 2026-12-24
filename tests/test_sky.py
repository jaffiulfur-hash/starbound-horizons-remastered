"""The physically based sky (``sim.sky``) and its off-frame builder (``gfx.astrosky.SkyBuilder``)."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from pygame.math import Vector2

from starbound_remastered.core.config import Config
from starbound_remastered.core.units import PARSEC, SOLAR_RADIUS, SOLAR_TEFF
from starbound_remastered.gfx.astrosky import SkyBuilder
from starbound_remastered.sim import astro, catalogue, scale, sky
from starbound_remastered.sim.universe.galaxy import Universe
from starbound_remastered.sim.universe.objects import Star, StarSystem


def gal(l_deg: float, b_deg: float) -> np.ndarray:
    v = astro.galactic_to_equatorial(astro.lonlat_to_vector(math.radians(l_deg), math.radians(b_deg)))
    return np.array([astro.equatorial_to_render(v)])


@pytest.fixture(scope="module")
def mw() -> sky.DiskModel:
    return sky.milky_way()


def sb(model: sky.DiskModel, l_deg: float, b_deg: float) -> float:
    return astro.radiance_to_surface_brightness(float(model.luminance(gal(l_deg, b_deg))[0]))


def test_milky_way_surface_brightness_matches_the_measured_sky(mw: sky.DiskModel) -> None:
    # Calibrated at l = 90 in the plane; the rest follows from the model (Leinert et al. 1998 for the targets).
    assert sb(mw, 90, 0) == pytest.approx(21.9, abs=0.02)
    assert 20.0 < sb(mw, 2, -4) < 21.0          # the Sagittarius star clouds: the brightest Milky Way
    assert 22.2 < sb(mw, 180, 0) < 23.0         # the anticentre: fainter
    for b in (90, -90):
        assert 23.0 < sb(mw, 0, b) < 24.0       # the galactic poles: faintest
    assert sb(mw, 0, 90) - sb(mw, 90, 0) > 1.0


def test_dark_clouds_and_satellites(mw: sky.DiskModel) -> None:
    assert sb(mw, 301, -1) - sb(mw, 305, -1) > 0.4    # the Coalsack against the band beside it
    assert sb(mw, 28, 3) - sb(mw, 28, -6) > 0.2       # the Aquila Rift
    assert sb(mw, 75, 1) - sb(mw, 80, -5) > 0.2       # the Cygnus Rift
    assert sb(mw, 280.5, -32.9) < sb(mw, 260, -33) - 0.8  # the Large Magellanic Cloud stands out
    assert 20.5 < sb(mw, 280.5, -32.9) < 22.5


def test_dust_reddens_the_light_towards_the_centre(mw: sky.DiskModel) -> None:
    centre = mw.radiance(gal(0, 0))[0]
    pole = mw.radiance(gal(0, 90))[0]
    assert centre[0] / centre[2] > 1.3 * pole[0] / pole[2]


def test_clump_light_integrates_to_the_satellites_magnitude() -> None:
    lmc = sky.milky_way().clumps[0]
    model = sky.DiskModel(observer=(0.0, 0.0, 0.0), to_model=astro.RENDER_TO_GALACTIC, unit_m=1.0, j0=0.0,
                          r_cut=1.0, z_h=1.0, clumps=(lmc,), s_max=1.0)
    centre = np.array(lmc[:3])
    axis = centre / np.linalg.norm(centre)
    # Integrate the radiance over a cap around the cloud: the total flux is the LMC's magnitude 0.9.
    n = 400
    half = 4.0 * lmc[3] / np.linalg.norm(centre)
    u = np.linspace(-half, half, n)
    ex = np.cross(axis, [0.0, 0.0, 1.0])
    ex /= np.linalg.norm(ex)
    ey = np.cross(axis, ex)
    gx, gy = np.meshgrid(u, u)
    dirs_model = axis + gx[..., None] * ex + gy[..., None] * ey
    dirs_model /= np.linalg.norm(dirs_model, axis=-1, keepdims=True)
    render = dirs_model.reshape(-1, 3) @ np.asarray(astro.RENDER_TO_GALACTIC)
    flux = model.luminance(render).sum() * (u[1] - u[0]) ** 2
    assert astro.magnitude(flux) == pytest.approx(0.9, abs=0.05)


def test_model_is_consistent_for_every_game_galaxy_kind() -> None:
    universe = Universe(99)
    kinds = {}
    for g in universe.galaxies():
        model = sky.game_galaxy(g, (g.radius * 0.4 * scale.SECTOR_SIZE, 0.0))
        rad = model.radiance(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]))
        assert np.all(np.isfinite(rad)) and np.all(rad >= 0)
        kinds[g.kind] = model
    assert "spiral" in kinds
    g = next(g for g in universe.galaxies() if g.kind == "spiral")
    model = sky.game_galaxy(g, (g.radius * 0.6 * scale.SECTOR_SIZE, 0.0))
    b5 = (-math.cos(math.radians(5)), math.sin(math.radians(5)), 0.0)
    band, lane, up = model.luminance(np.array([b5, [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert band > 2 * up  # the band lies along the game plane...
    assert lane < band    # ...split by the dust in its midplane


def test_too_many_clumps_are_refused() -> None:
    with pytest.raises(ValueError):
        sky.DiskModel(observer=(0, 0, 0), to_model=sky.GAME_TO_MODEL, unit_m=1.0, j0=1.0, r_cut=1.0, z_h=0.1,
                      clumps=((0, 0, 0, 1, 1),) * (sky.MAX_CLUMPS + 1))


def test_colours_have_unit_luminance_and_follow_temperature() -> None:
    temps = np.array([3000.0, 5772.0, 10000.0, 30000.0])
    rgb = sky.colours_of(temps)
    assert np.allclose(rgb @ np.array([0.2126, 0.7152, 0.0722]), 1.0, atol=0.01)
    assert rgb[0][0] > rgb[0][2] and rgb[3][2] > rgb[3][0]  # cool stars red, hot stars blue


def test_the_suns_sky_has_every_catalogue_star_and_fainter_ones() -> None:
    cat = catalogue.bundled()
    low = sky.sol_sky("low")
    assert len(low.stars) == len(cat)  # low quality: the naked-eye stars only
    high = sky.sol_sky("high")
    assert high.stars.count_brighter(astro.NAKED_EYE_LIMIT) == len(cat)
    faint = len(high.stars) - len(cat)
    # The star counts from 6.5 to 8.5: about 41,000 stars to 8.0 in the real sky, ~67,000 to 8.5.
    assert 50_000 < faint < 65_000
    assert np.all(np.diff(high.stars.flux) <= 0)
    assert high.stars.labels[0] == "Sirius"
    # The fainter stars crowd towards the Milky Way like the real ones.
    dirs = high.stars.dirs[len(cat):]
    gal_z = dirs @ np.asarray(astro.RENDER_TO_GALACTIC)[2]
    assert np.mean(np.abs(gal_z) < math.sin(math.radians(20))) > 0.45  # an even sky would give 0.34


def test_catalogue_directions_in_render_space() -> None:
    cat = catalogue.bundled()
    stars = sky.catalogue_stars(cat)
    i = stars.labels and next(k for k, v in stars.labels.items() if v == "Polaris")
    j = cat.find("Polaris")
    expected = astro.equatorial_to_render(astro.radec_to_vector(float(cat.records["ra"][j]), float(cat.records["dec"][j])))
    assert stars.dirs[i] == pytest.approx(expected, abs=1e-6)
    assert astro.magnitude(stars.flux[i]) == pytest.approx(1.97, abs=0.01)


def _system(name: str, x: float, y: float, temp: float = SOLAR_TEFF, radius: float = SOLAR_RADIUS) -> StarSystem:
    return StarSystem(id=name, name=name, pos=Vector2(x, y), star=Star("G", radius, int(temp)), seed=1)


def test_generated_systems_are_stars_at_their_true_magnitude() -> None:
    sun_like = _system("Near", 10 * PARSEC, 0.0, 5772)
    assert sky.luminosity_lsun(sun_like.star) == pytest.approx(1.0, rel=0.002)
    stars = sky.system_stars([sun_like, _system("Hidden", 0.0, 3 * PARSEC)], (0.0, 0.0), exclude={"Hidden"})
    assert len(stars) == 1 and stars.labels == {0: "Near"}
    assert astro.magnitude(stars.flux[0]) == pytest.approx(4.83, abs=0.02)
    assert stars.dirs[0] == pytest.approx((1.0, 0.0, 0.0))
    far = sky.system_stars([_system("Far", 1000 * PARSEC, 0.0)], (0.0, 0.0))
    assert len(far) == 0  # magnitude 14.8: past the limit


def test_galaxy_sky_is_deterministic_and_follows_the_ship() -> None:
    g = Universe(4242).galaxy(0)
    xy = (g.radius * 0.3 * scale.SECTOR_SIZE, 0.0)
    a = sky.galaxy_sky(g, xy, "medium")
    b = sky.galaxy_sky(g, xy, "medium")
    assert a.key == b.key and np.array_equal(a.stars.dirs, b.stars.dirs)
    near = (xy[0] + 0.5 * scale.SECTOR_SIZE, xy[1])
    far = (xy[0] + 3 * scale.SECTOR_SIZE, xy[1])
    keys = {sky.galaxy_sky_key(g, p, "medium") for p in (xy, near)}
    assert len(keys) <= 2 and sky.galaxy_sky_key(g, far, "medium") != a.key
    assert any(name for name in a.stars.labels.values())  # real systems are among the stars


def test_star_flux_scale_puts_the_naked_eye_limit_at_threshold() -> None:
    px = 2.6
    peak = sky.star_flux_scale(px) * astro.flux(6.5) / (sky.SPRITE_INTEGRAL * px * px)
    band = sky.SKY_GAIN * astro.surface_brightness_to_radiance(21.9)
    assert peak == pytest.approx(sky.STAR_THRESHOLD_CONTRAST * band)


def test_merge_keeps_labels_with_their_stars() -> None:
    a = sky.SkyStars(np.array([[1.0, 0, 0]]), np.array([0.1]), np.ones((1, 3)), {0: "dim"})
    b = sky.SkyStars(np.array([[0, 1.0, 0]]), np.array([5.0]), np.ones((1, 3)), {0: "bright"})
    m = sky.SkyStars.merge([a, b])
    assert m.labels == {0: "bright", 1: "dim"} and m.dirs[0].tolist() == [0, 1.0, 0]
    assert m.packed().shape == (2, 6)
    assert len(sky.SkyStars.merge([])) == 0


def test_visual_style_config() -> None:
    assert Config().display.visual_style == "cinematic"  # the default since the cinematic upgrade
    cfg = Config.from_dict({"display": {"visual_style": "painted", "exposure_ev": 9.0, "eye_adaptation": False}})
    assert cfg.display.visual_style == "cinematic"  # an unknown style is repaired to the default
    assert cfg.display.exposure_ev == 3.0 and cfg.display.eye_adaptation is False
    # A settings file keeps the style it was saved with.
    assert Config.from_dict({"display": {"visual_style": "astronomical"}}).display.visual_style == "astronomical"


def _spec(key: tuple) -> sky.SkySpec:
    empty = sky.SkyStars(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    return sky.SkySpec(key, sky.milky_way(), empty)


def test_sky_builder_builds_off_the_frame() -> None:
    builder = SkyBuilder()
    first = builder.want(("a",), lambda: _spec(("ignored",)))
    assert first is not None and first.key == ("a",)  # the first sky at once; the caller's key wins
    gate = threading.Event()

    def slow() -> sky.SkySpec:
        gate.wait(5.0)
        return _spec(("b",))

    assert builder.want(("b",), slow) is first  # the old sky stays while the new one builds
    gate.set()
    builder.wait()
    assert builder.want(("b",), slow).key == ("b",)


def test_sky_builder_survives_a_failed_build(caplog: pytest.LogCaptureFixture) -> None:
    builder = SkyBuilder()
    good = builder.want(("a",), lambda: _spec(("a",)))
    calls = []

    def broken() -> sky.SkySpec:
        calls.append(1)
        raise RuntimeError("no sky")

    builder.want(("b",), broken)
    builder.wait()
    assert builder.want(("b",), broken) is good and builder.want(("b",), broken) is good
    assert len(calls) == 1  # not retried every frame
    assert "Could not build the sky" in caplog.text
    fresh = SkyBuilder()
    assert fresh.want(("c",), broken) is None  # nothing to show: the caller falls back to the other sky


def test_flight_view_asks_for_the_galaxy_sky_where_the_ship_is() -> None:
    from starbound_remastered.gfx.space import SpaceView

    g = Universe(4242).galaxy(0)
    pos = Vector2(g.radius * 0.3 * scale.SECTOR_SIZE, 0.0)
    world = SimpleNamespace(ship=SimpleNamespace(pos=pos), galaxy=g, galactic=lambda p: p)
    view = SpaceView()
    spec = view.galaxy_sky(world, "low", [])
    assert spec is not None and spec.key == sky.galaxy_sky_key(g, (pos.x, pos.y), "low")
