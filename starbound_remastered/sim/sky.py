"""Physically based skies for the astronomical visual style (SHR-002 to SHR-005).

A sky is what an observer at one place in a galaxy sees:

* the **diffuse light of the galaxy** (the Milky Way band, a bulge, spiral arms, dust lanes and dark
  clouds, satellite galaxies), from integrating a 3D model of the galaxy along every line of sight
  (``DiskModel``: stellar emission, reddening dust);
* **resolved stars** with magnitudes and blackbody colours: the bundled HYG catalogue in the Milky Way
  near the Sun, the galaxy's real generated systems near the observer in a game galaxy, and a
  procedural population of fainter stars drawn from the same galaxy model (``SkySpec.stars``).

The GPU bakes the diffuse light into a cubemap with the same model (``gfx.shaders.ASTRO_SKY_FS``; the
two are kept equal, and a GL test compares them) and draws the stars as point sprites whose energy is
their flux (``gfx.astrosky``).

Units: radiance is in *sky flux units per steradian* (a magnitude-0 star has flux 1, ``astro.flux``);
lengths in the model are in disk scale lengths (``DiskModel.unit_m`` metres). ``SKY_GAIN`` turns sky
radiance into the renderer's scene units. Every ratio inside the sky (star to star, star to Milky Way)
is physical; the one compression is between the sky and sunlit surfaces: the eye's adaptation range and
half-float render targets cannot hold the real 10^8, so the dark-adapted sky is placed ``ADAPT_MAX``
times (four stops) below a sunlit scene, which the eye adaptation in ``gfx.window`` spans.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

import numpy as np

from starbound_remastered.core.units import PARSEC, SOLAR_LUMINOSITY, SOLAR_RADIUS, SIGMA_SB
from starbound_remastered.sim import astro, scale, stellar

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

#: The eye adaptation's range in space: exposure 1 (sunlit) to this (dark-adapted).
ADAPT_MAX = 16.0
#: Scene radiance per sky radiance unit: the brightest Milky Way (20 mag/arcsec²) shows at 0.25 (linear,
#: before tone mapping) to a fully dark-adapted eye.
SKY_GAIN = 0.25 / (ADAPT_MAX * astro.surface_brightness_to_radiance(20.0))

#: Colour kept in the diffuse light as drawn: the dark-adapted eye sees the Milky Way with its rods, which
#: have no colour, so it looks nearly grey (the bright stars, seen by the cones, keep theirs). Luminance is
#: unchanged.
DIFFUSE_SATURATION = 0.4
#: Point stars: a naked-eye-limit star (magnitude 6.5) peaks at this multiple of a dark sky of 21.9
#: mag/arcsec² (the Milky Way at l = 90): both sit at the eye's threshold, which is what makes 6.5 the limit.
#: (Pixel solid angles alone would not do: a 1080p pixel spans about 15 times what the eye resolves, which
#: would make every faint star stand far above the band.) Star-to-star ratios stay exact.
STAR_THRESHOLD_CONTRAST = 1.5
#: Point stars brighter than this magnitude are drawn as bright as it: past Venus's brightness a point is
#: a saturated glare point on any display, and more energy would only overflow the half-float buffers into
#: a bloom the size of a moon. (The 3D scene draws near stars as bodies; this caps the sky's points.)
BRIGHTEST_DRAWN = -4.0
#: The point-sprite profile exp(-4 r²) over its disc integrates to this many times size² pixels.
SPRITE_INTEGRAL = 0.1926


def star_flux_scale(sprite_px: float) -> float:
    """Scene energy (radiance x pixels) per unit of V flux, for faint-star sprites ``sprite_px`` wide."""
    peak = STAR_THRESHOLD_CONTRAST * SKY_GAIN * astro.surface_brightness_to_radiance(21.9)
    return peak * SPRITE_INTEGRAL * sprite_px * sprite_px / astro.flux(astro.NAKED_EYE_LIMIT)


#: Ray-march samples per line of sight (shared with the GPU bake).
MARCH_STEPS = 96
MARCH_NEAR = 0.004  # scale lengths: the march starts here (closer dust is in ``clouds``)
MAX_CLUMPS = 6
MAX_CLOUDS = 8

#: Relative extinction per channel (610, 550, 465 nm) to V, after Cardelli, Clayton & Mathis (1989), R_V 3.1.
EXTINCTION_RGB = (0.83, 1.0, 1.22)
_LUMA = np.array([0.2126, 0.7152, 0.0722])


def colour_of(temp: float) -> Vec3:
    """Linear rgb of a blackbody of ``temp`` K scaled to unit luminance (V flux = luminance)."""
    rgb = np.array(stellar.blackbody_rgb(temp))
    rgb /= float(rgb @ _LUMA)
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))


def colours_of(temps: np.ndarray) -> np.ndarray:
    """``colour_of`` for many temperatures (n,) -> (n, 3), through a fine lookup table."""
    grid = np.geomspace(1800.0, 50000.0, 256)
    table = np.array([colour_of(t) for t in grid])
    t = np.clip(np.asarray(temps, dtype=np.float64), grid[0], grid[-1])
    pos = np.interp(np.log(t), np.log(grid), np.arange(len(grid)))
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(grid) - 1)
    f = (pos - lo)[:, None]
    return table[lo] * (1.0 - f) + table[hi] * f


DISK_COLOUR = colour_of(4700.0)   # old disk stars
ARM_COLOUR = colour_of(9000.0)    # young stars along the arms
BULGE_COLOUR = colour_of(4100.0)  # old, metal-rich bulge


# The galaxy model ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DiskModel:
    """A galaxy for the sky: lengths in disk scale lengths, the galaxy's centre at the origin, its plane z = 0.

    Emission (sky radiance per scale length): ``j0`` times an exponential disk (scale height ``z_h``, cut off
    at ``r_cut``) brightened along ``arms`` logarithmic spiral arms (the formula of
    ``Galaxy.density``, so the bright arms are where the game's systems crowd), an optional local
    ``spur``, a flattened bulge and analytic ``clumps`` (satellite galaxies, star-forming knots). Dust
    (optical depth in V per scale length): an exponential layer (``dust_hz``, ``dust_hr``) thicker along the
    arms, and Gaussian ``clouds`` (centre, radius, optical depth through the centre).
    """

    observer: Vec3
    to_model: Mat3           # render direction -> model direction
    unit_m: float            # metres per scale length
    j0: float
    r_cut: float
    z_h: float
    arms: int = 0
    twist: float = 0.0
    rotation: float = 0.0
    arm_amp: float = 0.0
    spur: tuple[float, float, float, float, float] = (0.0, 0.0, 1.0, 1.0, 0.0)  # R, theta, width, half-angle, amp
    bulge_r: float = 0.3
    bulge_amp: float = 0.0
    bulge_flat: float = 0.6
    dust_amp: float = 0.0
    dust_hz: float = 0.04
    dust_hr: float = 1.3
    #: x, y, z, radius, peak emission (sky radiance per scale length: absolute, not in units of ``j0``)
    clumps: tuple[tuple[float, float, float, float, float], ...] = ()
    clouds: tuple[tuple[float, float, float, float, float], ...] = ()  # x, y, z, radius, tau through centre
    s_max: float = 12.0

    def __post_init__(self) -> None:
        if len(self.clumps) > MAX_CLUMPS or len(self.clouds) > MAX_CLOUDS:
            raise ValueError("too many clumps or clouds for the GPU bake")

    # Point functions (numpy, broadcasting over the leading axes of p) -------------------------------------
    def emission(self, p: np.ndarray) -> np.ndarray:
        """Emission (..., 3) at model points p (..., 3)."""
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        rr = np.sqrt(x * x + y * y)
        taper = 1.0 / (1.0 + np.exp((rr - self.r_cut) / 0.15))
        disk = np.exp(-rr - np.abs(z) / self.z_h) * taper
        arm = self._arm(x, y, rr)
        theta = np.arctan2(y, x)
        sr, st, sw, sa, samp = self.spur
        dth = np.angle(np.exp(1j * (theta - st)))
        spur = samp * np.exp(-((rr - sr) / sw) ** 2 - (dth / sa) ** 2)
        rb = np.sqrt(rr * rr + (z / self.bulge_flat) ** 2)
        bulge = self.bulge_amp * np.exp(-(rb / self.bulge_r) ** 2)
        young = disk * (self.arm_amp * arm + spur)
        out = (disk[..., None] * np.array(DISK_COLOUR) + young[..., None] * np.array(ARM_COLOUR)
               + bulge[..., None] * np.array(BULGE_COLOUR))
        return self.j0 * out

    def dust(self, p: np.ndarray) -> np.ndarray:
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        rr = np.sqrt(x * x + y * y)
        taper = 1.0 / (1.0 + np.exp((rr - self.r_cut) / 0.15))
        k = self.dust_amp * np.exp(-rr / self.dust_hr - np.abs(z) / self.dust_hz) * (1.0 + 1.5 * self._arm(x, y, rr))
        k = k * taper
        for cx, cy, cz, r, tau in self.clouds:
            d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
            k = k + tau / (r * math.sqrt(math.pi)) * np.exp(-d2 / (r * r))
        return k

    def _arm(self, x: np.ndarray, y: np.ndarray, rr: np.ndarray) -> np.ndarray:
        if self.arms <= 0:
            return np.zeros_like(rr)
        theta = np.arctan2(y, x) - self.rotation
        phase = self.arms * (theta - self.twist * np.log(rr / self.r_cut + 0.05))
        return ((np.cos(phase) + 1.0) / 2.0) ** 3

    # Lines of sight ------------------------------------------------------------------------------------------
    def model_dirs(self, render_dirs: np.ndarray) -> np.ndarray:
        m = np.asarray(self.to_model, dtype=np.float64)
        return np.asarray(render_dirs, dtype=np.float64) @ m.T

    def radiance(self, render_dirs: np.ndarray) -> np.ndarray:
        """Sky radiance (n, 3) towards unit render-space directions (n, 3)."""
        d = self.model_dirs(render_dirs)
        o = np.asarray(self.observer, dtype=np.float64)
        ratio = math.log(self.s_max / MARCH_NEAR)
        acc = np.zeros((len(d), 3))
        tau = np.zeros(len(d))
        ext = np.array(EXTINCTION_RGB)
        for i in range(MARCH_STEPS):
            s = MARCH_NEAR * math.exp(ratio * (i + 0.5) / MARCH_STEPS)
            ds = s * ratio / MARCH_STEPS
            p = o + d * s
            k = self.dust(p) * ds
            mid = tau + 0.5 * k
            acc += self.emission(p) * ds * np.exp(-mid[:, None] * ext)
            tau += k
        acc += self._clump_light(o, d) * np.exp(-tau[:, None] * ext)
        return acc

    def _clump_light(self, o: np.ndarray, d: np.ndarray) -> np.ndarray:
        out = np.zeros((len(d), 3))
        for cx, cy, cz, r, amp in self.clumps:
            rel = np.array([cx, cy, cz]) - o
            t = d @ rel
            perp2 = np.maximum(0.0, rel @ rel - t * t)
            # The Gaussian blob's line integral, for the part of the line in front of the observer.
            column = amp * r * math.sqrt(math.pi) * np.exp(-perp2 / (r * r)) * 0.5 * (1.0 + _erf(t / r))
            out += column[:, None] * np.array(DISK_COLOUR)
        return out

    def luminance(self, render_dirs: np.ndarray) -> np.ndarray:
        return self.radiance(render_dirs) @ _LUMA


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz and Stegun 7.1.26 (|error| < 1.5e-7): the same formula as the GPU bake."""
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-a * a)
    return s * y


# Calibration: an emission constant per scale length, shared by every galaxy so that the same structure
# gives the same surface brightness wherever it is. Set so that the Milky Way's plane at l = 90 shows about
# 21.9 mag/arcsec² in unresolved light (Leinert et al. 1998, A&AS 127, 1: integrated starlight of roughly
# 250-300 S10 there, less the stars bright enough to be drawn as points); with it the model gives about
# 20.5 in the Sagittarius star clouds, 22.6 at the anticentre and 23.4 at the galactic poles.
J0 = 0.0  # filled below


# The Milky Way, seen from near the Sun --------------------------------------------------------------------------
MW_SCALE_LENGTH_PC = 2600.0
SUN_R_PC = 8200.0
SUN_Z_PC = 20.0


def _galactic_point(l_deg: float, b_deg: float, dist_pc: float, sun: Vec3) -> Vec3:
    v = astro.lonlat_to_vector(math.radians(l_deg), math.radians(b_deg))
    k = dist_pc / MW_SCALE_LENGTH_PC
    return (sun[0] + v[0] * k, sun[1] + v[1] * k, sun[2] + v[2] * k)


#: Nearby dark clouds that shape the naked-eye Milky Way: (l, b, distance pc, radius pc, A_V through the centre).
LOCAL_CLOUDS = (
    (28.0, 3.0, 260.0, 70.0, 2.6),    # Aquila Rift (the Great Rift's southern half)
    (75.0, 1.0, 700.0, 110.0, 3.0),   # Cygnus Rift
    (50.0, 2.0, 420.0, 90.0, 2.0),    # the Rift through Vulpecula and Sagitta
    (357.0, 12.0, 140.0, 25.0, 2.6),  # Ophiuchus (rho Oph and the Pipe)
    (301.0, -1.0, 180.0, 11.0, 1.8),  # Coalsack
    (172.0, -15.0, 140.0, 30.0, 2.0),  # Taurus
    (340.0, 15.0, 150.0, 25.0, 1.5),  # Lupus
    (300.0, -16.0, 180.0, 20.0, 1.5),  # Chamaeleon and Musca
)

#: Satellite galaxies: (l, b, distance pc, radius pc, integrated V magnitude).
SATELLITES = (
    (280.5, -32.9, 50_000.0, 2200.0, 0.9),   # Large Magellanic Cloud
    (302.8, -44.3, 62_000.0, 1400.0, 2.7),   # Small Magellanic Cloud
)


def milky_way(observer_pc: Sequence[float] = (0.0, 0.0, 0.0), j0: float | None = None) -> DiskModel:
    """The Milky Way for an observer ``observer_pc`` parsecs from the Sun (galactic frame), render space as
    in the Solar System (``astro.RENDER_TO_GALACTIC``)."""
    sun = (-SUN_R_PC / MW_SCALE_LENGTH_PC, 0.0, SUN_Z_PC / MW_SCALE_LENGTH_PC)
    obs = (sun[0] + observer_pc[0] / MW_SCALE_LENGTH_PC, sun[1] + observer_pc[1] / MW_SCALE_LENGTH_PC,
           sun[2] + observer_pc[2] / MW_SCALE_LENGTH_PC)
    r_cut = 15000.0 / MW_SCALE_LENGTH_PC
    arms, twist = 4, 1.0 / math.tan(math.radians(12.0))  # four arms, 12 degree pitch, trailing the rotation
    r_sun = math.hypot(sun[0], sun[1])
    theta_sun = math.atan2(sun[1], sun[0])
    # The Sun lies between the Sagittarius-Carina and Perseus arms, on the Orion Spur.
    rotation = theta_sun - twist * math.log(r_sun / r_cut + 0.05) - math.pi / arms
    clouds = tuple((*_galactic_point(l, b, d, sun), r / MW_SCALE_LENGTH_PC, av / 1.086)
                   for l, b, d, r, av in LOCAL_CLOUDS)
    clumps = []
    for l, b, d, r, mag in SATELLITES:
        c = _galactic_point(l, b, d, sun)
        rm = r / MW_SCALE_LENGTH_PC
        dm = d / MW_SCALE_LENGTH_PC
        # Total flux = emission integrated over the blob's volume / distance².
        amp = astro.flux(mag) * dm * dm / (math.pi ** 1.5 * rm ** 3)
        clumps.append((*c, rm, amp))
    return DiskModel(
        observer=obs, to_model=astro.RENDER_TO_GALACTIC, unit_m=MW_SCALE_LENGTH_PC * PARSEC,
        j0=J0 if j0 is None else j0, r_cut=r_cut, z_h=300.0 / MW_SCALE_LENGTH_PC,
        arms=arms, twist=twist, rotation=rotation, arm_amp=1.2,
        spur=(r_sun + 30.0 / MW_SCALE_LENGTH_PC, theta_sun, 250.0 / MW_SCALE_LENGTH_PC, 0.35, 0.9),
        bulge_r=1000.0 / MW_SCALE_LENGTH_PC, bulge_amp=17.0, bulge_flat=0.55,
        dust_amp=25.0, dust_hz=100.0 / MW_SCALE_LENGTH_PC, dust_hr=3400.0 / MW_SCALE_LENGTH_PC,
        clumps=tuple(clumps), clouds=clouds,
        s_max=max(25.0, math.hypot(*obs) + 2 * r_cut),
    )


def _calibrate() -> float:
    model = milky_way(j0=1.0)
    target = astro.surface_brightness_to_radiance(21.9)
    d = astro.galactic_to_equatorial(astro.lonlat_to_vector(math.radians(90.0), 0.0))
    d = astro.equatorial_to_render(d)
    return target / float(model.luminance(np.array([d]))[0])


J0 = _calibrate()


# Game galaxies ------------------------------------------------------------------------------------------------
#: Render (x, up, z) -> a game galaxy's model frame (x, y in the game plane, z up).
GAME_TO_MODEL: Mat3 = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))


def game_galaxy(galaxy: Any, galactic_xy: tuple[float, float]) -> DiskModel:
    """The sky model of a game galaxy (``sim.universe.galaxy.Galaxy``) for an observer at ``galactic_xy``
    (absolute metres in its plane)."""
    h_sectors = galaxy.radius / 3.5
    unit_m = h_sectors * scale.SECTOR_SIZE
    obs = (galactic_xy[0] / unit_m, galactic_xy[1] / unit_m, 0.0)
    rng = np.random.default_rng(galaxy.seed & 0xFFFFFFFF)
    common: dict[str, Any] = dict(observer=obs, to_model=GAME_TO_MODEL, unit_m=unit_m,
                                  j0=J0 * galaxy.richness, r_cut=3.5)
    if galaxy.kind == "spiral":
        return DiskModel(**common, z_h=0.115, arms=galaxy.arms, twist=galaxy.twist, rotation=galaxy.rotation,
                         arm_amp=1.4, bulge_r=0.4, bulge_amp=9.0, dust_amp=25.0, dust_hz=0.04, dust_hr=1.3,
                         s_max=max(12.0, math.hypot(*obs) + 7.5))
    if galaxy.kind == "elliptical":
        return DiskModel(**common, z_h=0.7, bulge_r=1.3, bulge_amp=2.5, bulge_flat=0.8,
                         s_max=max(12.0, math.hypot(*obs) + 7.5))
    # Irregular: a thick, dusty disk with bright star-forming knots.
    clumps = []
    for _ in range(MAX_CLUMPS):
        a, r = rng.uniform(0, 2 * math.pi), 3.0 * math.sqrt(rng.uniform(0.0, 1.0))
        clumps.append((r * math.cos(a), r * math.sin(a), rng.uniform(-0.1, 0.1), rng.uniform(0.25, 0.6),
                       rng.uniform(0.8, 2.0) * J0 * galaxy.richness * math.exp(-r)))
    return DiskModel(**common, z_h=0.25, dust_amp=25.0, dust_hz=0.08, dust_hr=1.5, clumps=tuple(clumps),
                     s_max=max(12.0, math.hypot(*obs) + 7.5))


# Resolved stars ------------------------------------------------------------------------------------------------
@dataclass
class SkyStars:
    """Point stars, brightest first: render-space unit directions (n, 3) and V flux (n,), colour (n, 3) of
    unit luminance. ``labels`` maps an index to a name for the brighter named ones."""

    dirs: np.ndarray
    flux: np.ndarray
    colour: np.ndarray
    labels: dict[int, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.flux)

    def count_brighter(self, limit_mag: float) -> int:
        return int(np.searchsorted(-self.flux, -astro.flux(limit_mag), side="right"))

    def packed(self) -> np.ndarray:
        """Vertex data: direction xyz, colour * flux (float32, n x 6)."""
        return np.concatenate([self.dirs, self.colour * self.flux[:, None]], axis=1).astype(np.float32)

    @staticmethod
    def merge(parts: Iterable["SkyStars"]) -> "SkyStars":
        parts = [p for p in parts if len(p)]
        if not parts:
            return SkyStars(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
        dirs = np.concatenate([p.dirs for p in parts])
        flux = np.concatenate([p.flux for p in parts])
        colour = np.concatenate([p.colour for p in parts])
        labels: dict[int, str] = {}
        base = 0
        for p in parts:
            labels.update({base + i: name for i, name in p.labels.items()})
            base += len(p)
        order = np.argsort(-flux, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return SkyStars(dirs[order], flux[order], colour[order], {int(rank[i]): n for i, n in labels.items()})


def catalogue_stars(cat: Any, observer_pc: Sequence[float] = (0.0, 0.0, 0.0),
                    exclude_hips: Iterable[int] = ()) -> SkyStars:
    """The bundled catalogue (``sim.catalogue``) seen from ``observer_pc`` (equatorial frame, parsecs from
    the Sun), in Solar System render space, minus the ``exclude_hips`` stars (drawn as bodies instead)."""
    dirs_eq, mags = cat.seen_from(observer_pc)
    dirs = dirs_eq @ np.asarray(astro.EQUATORIAL_TO_RENDER).T
    ci = cat.records["ci"].astype(np.float64)
    temps = np.array([astro.bv_to_temperature(c) if math.isfinite(c) else 5800.0 for c in ci])
    names = dict(cat.names)
    skip = set(exclude_hips)
    if skip:
        keep = ~np.isin(cat.records["hip"], np.fromiter(skip, dtype=np.uint32))
        index = np.flatnonzero(keep)
        remap = {int(old): new for new, old in enumerate(index)}
        names = {remap[i]: n for i, n in names.items() if i in remap}
        dirs, mags, temps = dirs[index], mags[index], temps[index]
    stars = SkyStars(dirs, 10.0 ** (-0.4 * mags), colours_of(temps), names)
    return SkyStars.merge([stars])


def system_sky_stars(observer_pc: Sequence[float], here: str, limit_mag: float = 14.0) -> SkyStars:
    """The stars of ``sim.sol.systems`` that the catalogue lacks (the Sun seen from elsewhere, and those too
    faint for it: Proxima, Barnard's star, TRAPPIST-1 and the rest), from ``observer_pc``. The system the ship
    is in (``here``) draws its own."""
    from starbound_remastered.sim.sol import systems

    o = np.asarray(observer_pc, dtype=np.float64)
    dirs, flux, temps, labels = [], [], [], {}
    for sys in systems.SYSTEMS.values():
        if sys.id == here or sys.kind == "galaxy":  # a galaxy system (``sim.planet.system``) isn't in the Milky Way
            continue
        rel = np.asarray(sys.position_pc, dtype=np.float64) - o
        dist = float(np.linalg.norm(rel))
        if dist <= 1e-9:
            continue
        catalogued = len(sys.hips)
        for k, b in enumerate(systems.bodies_of(sys.id)):
            if not b.luminous or b.abs_mag >= 30.0:
                continue
            if catalogued and k < catalogued and sys.id != "sol":
                continue  # in the catalogue already (its first bodies are its catalogued stars)
            # The dust towards it, along the share of the line between the Sun and it this view crosses.
            share = min(1.0, dist / sys.dist_pc) if sys.dist_pc > 0 else 0.0
            mag = b.abs_mag + 5.0 * math.log10(dist / 10.0) + sys.extinction_v * share
            if mag > limit_mag:
                continue
            u = rel / dist
            labels[len(flux)] = b.name
            dirs.append(tuple(float(x) for x in np.asarray(astro.EQUATORIAL_TO_RENDER) @ u))
            flux.append(astro.flux(mag))
            temps.append(b.temperature)
    if not flux:
        return SkyStars(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    return SkyStars.merge([SkyStars(np.array(dirs), np.array(flux), colours_of(np.array(temps)), labels)])


def luminosity_lsun(star: Any) -> float:
    """A generated star's luminosity in solar units, from its radius and temperature."""
    lum = 4.0 * math.pi * star.radius ** 2 * SIGMA_SB * float(star.temperature) ** 4
    return lum / SOLAR_LUMINOSITY


def system_stars(systems: Iterable[Any], observer_m: tuple[float, float], exclude: set[str] = frozenset(),
                 limit_mag: float = 8.5) -> SkyStars:
    """Generated star systems (``StarSystem``) as point stars for an observer at ``observer_m`` (absolute
    galaxy metres): their true directions in the game plane and apparent magnitudes (no extinction)."""
    dirs, flux, temps, labels = [], [], [], {}
    for system in systems:
        if system.id in exclude:
            continue
        g = system.galactic
        dx, dy = g.x - observer_m[0], g.y - observer_m[1]
        dist = math.hypot(dx, dy)
        if dist <= 0.0:
            continue
        mag = astro.apparent_magnitude(astro.absolute_magnitude_from_luminosity(luminosity_lsun(system.star)),
                                       dist / PARSEC)
        if mag > limit_mag:
            continue
        labels[len(flux)] = system.name
        dirs.append((dx / dist, 0.0, dy / dist))
        flux.append(astro.flux(mag))
        temps.append(float(system.star.temperature))
    if not flux:
        return SkyStars(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    return SkyStars.merge([SkyStars(np.array(dirs), np.array(flux), colours_of(np.array(temps)), labels)])


#: Slope of the star counts, log10 N(<m) per magnitude, between magnitude 6 and 9 (from the bundled
#: catalogue to the Hipparcos-Tycho counts: about 8,900 stars to 6.5, 41,000 to 8.0).
COUNT_SLOPE = 0.44
#: Stars brighter than 6.5 over the whole sky near the Sun.
SOLAR_NEIGHBOURHOOD_COUNT = 8920


@dataclass
class DirectionWeights:
    """The model's diffuse light on an equal-area grid: where its field stars are drawn from."""

    grid: tuple[int, int]
    to_render: np.ndarray
    weight: np.ndarray  # per cell, summing to 1


def direction_weights(model: DiskModel, grid: tuple[int, int] = (96, 48)) -> DirectionWeights:
    nl, nb = grid
    lon = (np.arange(nl) + 0.5) / nl * 2 * math.pi
    sin_lat = (np.arange(nb) + 0.5) / nb * 2.0 - 1.0  # equal-area cells
    lat = np.arcsin(sin_lat)
    lo, la = np.meshgrid(lon, lat, indexing="ij")
    model_dirs = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
    to_render = np.asarray(model.to_model, dtype=np.float64)  # orthonormal: its transpose inverts it
    weight = np.maximum(model.luminance(model_dirs @ to_render), 0.0) + 1e-12
    return DirectionWeights(grid, to_render, weight / weight.sum())


def field_stars(model: DiskModel, count: int, mag_range: tuple[float, float], seed: int,
                weights: DirectionWeights | None = None) -> SkyStars:
    """``count`` procedural stars between ``mag_range`` (bright, faint): directions drawn in proportion to
    the model's diffuse light (stars crowd where the galaxy glows and thin out behind dust), magnitudes from
    the star-count slope, temperatures from a field-star mix."""
    if count <= 0:
        return SkyStars(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3)))
    if weights is None:
        weights = direction_weights(model)
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    nl, nb = weights.grid
    cells = rng.choice(len(weights.weight), size=count, p=weights.weight)
    ci, cj = np.divmod(cells, nb)
    lon_s = (ci + rng.random(count)) / nl * 2 * math.pi
    lat_s = np.arcsin((cj + rng.random(count)) / nb * 2.0 - 1.0)
    md = np.stack([np.cos(lat_s) * np.cos(lon_s), np.cos(lat_s) * np.sin(lon_s), np.sin(lat_s)], axis=1)
    dirs = md @ weights.to_render
    m0, m1 = mag_range
    u = rng.random(count)
    a = COUNT_SLOPE * math.log(10.0)
    mags = np.log(np.exp(a * m0) + u * (np.exp(a * m1) - np.exp(a * m0))) / a
    # Field stars to the naked eye are mostly F to K; a few hot B and A stars and red giants.
    kind = rng.random(count)
    temps = np.where(kind < 0.08, rng.uniform(9500, 22000, count),
                     np.where(kind < 0.25, rng.uniform(6500, 9500, count),
                              np.where(kind < 0.85, rng.uniform(4400, 6500, count), rng.uniform(3300, 4400, count))))
    return SkyStars.merge([SkyStars(dirs, 10.0 ** (-0.4 * mags), colours_of(temps))])


# A whole sky --------------------------------------------------------------------------------------------------
#: The faintest magnitude drawn, by graphics quality (level of detail by magnitude).
STAR_LIMIT = {"low": 6.5, "medium": 7.5, "high": 8.5, "ultra": 8.5}


@dataclass
class SkySpec:
    """Everything the renderer needs for one sky. ``key`` identifies it (a new key -> a new bake)."""

    key: tuple
    model: DiskModel
    stars: SkyStars


def sol_sky(quality: str, observer_pc: Sequence[float] = (0.0, 0.0, 0.0), system_id: str = "sol") -> SkySpec:
    """The real sky from the Solar System, or from another star system of the Milky Way (``system_id``,
    the ship ``observer_pc`` parsecs from the Sun): HYG catalogue stars, the stars it lacks, fainter
    procedural stars, the Milky Way."""
    from starbound_remastered.sim import catalogue
    from starbound_remastered.sim.sol import systems

    limit = STAR_LIMIT.get(quality, 8.5)
    cat = catalogue.bundled()
    obs_gal = astro.equatorial_to_galactic(observer_pc)
    model = milky_way(obs_gal)
    parts = [catalogue_stars(cat, observer_pc, systems.SYSTEMS[system_id].hips),
             system_sky_stars(observer_pc, system_id, limit)]
    if limit > astro.NAKED_EYE_LIMIT:
        faint = int(SOLAR_NEIGHBOURHOOD_COUNT * (10 ** (COUNT_SLOPE * (limit - astro.NAKED_EYE_LIMIT)) - 1.0))
        parts.append(field_stars(model, faint, (astro.NAKED_EYE_LIMIT, limit), seed=0x501))
    key = ("sol", system_id, tuple(round(float(c), 3) for c in observer_pc), limit)
    return SkySpec(key, model, SkyStars.merge(parts))


#: How far (in sectors) a game galaxy's real systems are drawn as sky stars.
SYSTEM_STAR_REACH = 8


def galaxy_sky_key(galaxy: Any, galactic_xy: tuple[float, float], quality: str) -> tuple:
    """Identifies a game galaxy's sky: it is rebuilt every two sectors (20 light years) of travel."""
    sx, sy = galactic_xy[0] / scale.SECTOR_SIZE, galactic_xy[1] / scale.SECTOR_SIZE
    return ("galaxy", galaxy.universe_seed, galaxy.index, math.floor(sx / 2), math.floor(sy / 2),
            STAR_LIMIT.get(quality, 8.5))


def systems_near(galaxy: Any, galactic_xy: tuple[float, float], reach: int = SYSTEM_STAR_REACH) -> list[Any]:
    """The generated systems of the sectors within ``reach`` of ``galactic_xy`` (generated, not streamed)."""
    from starbound_remastered.sim.universe.generator import generate_sector

    sx = math.floor(galactic_xy[0] / scale.SECTOR_SIZE)
    sy = math.floor(galactic_xy[1] / scale.SECTOR_SIZE)
    return [s for dx in range(-reach, reach + 1) for dy in range(-reach, reach + 1)
            for s in generate_sector(galaxy, sx + dx, sy + dy).systems]


def galaxy_sky(galaxy: Any, galactic_xy: tuple[float, float], quality: str, systems: Iterable[Any] | None = None,
               exclude: set[str] = frozenset()) -> SkySpec:
    """The sky inside a game galaxy: its real generated systems near ``galactic_xy`` (``systems``, by default
    those within ``SYSTEM_STAR_REACH`` sectors, minus ``exclude``, which the 3D scene draws itself), and a
    procedural population following the galaxy's own structure, as many as its star density there gives."""
    limit = STAR_LIMIT.get(quality, 8.5)
    model = game_galaxy(galaxy, galactic_xy)
    if systems is None:
        systems = systems_near(galaxy, galactic_xy)
    sx, sy = galactic_xy[0] / scale.SECTOR_SIZE, galactic_xy[1] / scale.SECTOR_SIZE
    local = galaxy.density(math.floor(sx), math.floor(sy))
    # The Sun's neighbourhood is a middling disk region: density about 0.35 on the game's maps.
    crowd = max(0.15, min(2.0, local / 0.35)) * galaxy.richness
    bright = int(SOLAR_NEIGHBOURHOOD_COUNT * crowd)
    faint = int(bright * (10 ** (COUNT_SLOPE * (limit - astro.NAKED_EYE_LIMIT)) - 1.0))
    key = galaxy_sky_key(galaxy, galactic_xy, quality)
    seed = zlib.crc32(repr(key[1:5]).encode())
    weights = direction_weights(model)
    parts = [
        system_stars(systems, galactic_xy, exclude, limit),
        field_stars(model, bright, (-1.0, astro.NAKED_EYE_LIMIT), seed, weights),
        field_stars(model, faint, (astro.NAKED_EYE_LIMIT, limit), seed + 1, weights),
    ]
    return SkySpec(key, model, SkyStars.merge(parts))


def with_observer(model: DiskModel, observer: Vec3) -> DiskModel:
    return replace(model, observer=observer)
