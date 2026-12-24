"""Sound design: every effect and ambient loop of the game, synthesised from physical-ish models.

The stance is the one most space games and films take: vacuum carries no sound, so what the pilot hears
is what reaches the cockpit. Impacts arrive through the hull as low, ringing thuds; weapons and engines
are heard as vibration and electrical noise; the interface is a quiet, glassy console. On planets the air
is back, with wind, open-air reverb and footsteps.

The building blocks, each a few lines of DSP (``audio/dsp.py``):

* **impact:** a pitched thump that falls in pitch, plus a noise click for the transient;
* **metal:** the inharmonic modes of a steel plate, each ringing for its own time;
* **debris:** dozens of tiny filtered noise grains scattered over time and space (rock, gravel, sparks);
* **whoosh:** pink noise through a band-pass whose centre moves (air, thrust, jumps);
* **servo / hydraulics / hiss:** machinery for docking, hatches and repairs;
* **glass / bell:** stretched partials for interface and reward sounds.

Each design returns stereo float32 at ``dsp.SR``. Loops are built circularly (noise shaped in one FFT,
modulation with whole cycles per loop), so they repeat without a seam.
"""

from __future__ import annotations

import math

import numpy as np

from starbound_remastered.audio import dsp
from starbound_remastered.audio.dsp import F32, SR

SFX_VERSION = 1  # bump when any design changes, to invalidate cached renders

# Plate and bar modes (ratios to the fundamental): what makes "metal" sound like metal.
PLATE = (1.0, 1.594, 2.136, 2.296, 2.653, 2.918, 3.156, 3.501, 3.600, 4.060, 4.192, 4.600)
BELL = (0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011, 4.166, 5.433)
GLASS = (1.0, 2.32, 4.25, 6.63, 9.38)


# Building blocks ----------------------------------------------------------------------------------------
def impact(f0: float, f1: float, length: float, t60: float, click: float = 0.3, seed: int = 0,
           body: float = 1.0) -> np.ndarray:
    """A thump: a sine falling from ``f0`` to ``f1``, a little second harmonic, and a click transient."""
    n = dsp.samples(length)
    f = dsp.sweep(f0, f1, n, shape=3.0)
    tone = dsp.sine(f, n) + 0.25 * dsp.sine(f * 2.01, n)
    out = tone * dsp.decay(n, t60, 0.001) * body
    k = dsp.samples(0.012)
    c = dsp.filt(dsp.noise(k, seed), dsp.chain(dsp.highpass(900), dsp.lowpass(7000)))
    out[:k] += click * c * dsp.decay(k, 0.012, 0.0002)
    return out.astype(F32)


def metal(f: float, length: float, t60: float, seed: int = 0, brightness: float = 1.0,
          modes: tuple[float, ...] = PLATE) -> np.ndarray:
    r = dsp.rng(seed)
    n = dsp.samples(length)
    freqs = [f * m * (1 + r.uniform(-0.012, 0.012)) for m in modes]
    amps = [r.uniform(0.4, 1.0) / (1 + i * (1.2 - brightness * 0.8)) for i in range(len(modes))]
    t60s = [t60 / (1 + 0.35 * i) for i in range(len(modes))]
    return dsp.partials(freqs, amps, t60s, n, seed)


def debris(count: int, span: float, length: float, seed: int, lo: float = 600, hi: float = 4000,
           grain: float = 0.02, spread: float = 0.9, density_curve: float = 2.0, ring: float = 0.0) -> np.ndarray:
    """Scattered grains: rocks, gravel, sparks or splinters. Earlier grains are louder and denser."""
    r = dsp.rng(seed)
    n = dsp.samples(length)
    out = np.zeros((2, n), dtype=F32)
    for i in range(count):
        t = span * r.random() ** density_curve
        g = dsp.samples(grain * r.uniform(0.4, 1.6))
        fc = math.exp(r.uniform(math.log(lo), math.log(hi)))
        s = dsp.filt(dsp.noise(g, seed * 1000 + i), dsp.bandpass(fc, 1.2)) * dsp.decay(g, grain * 0.8, 0.0005)
        if ring:
            s = s + ring * dsp.sine(fc * 0.7, g) * dsp.decay(g, grain * 2, 0.0005)
        level = (1 - t / max(span, 1e-3)) ** 1.5 * r.uniform(0.3, 1.0)
        dsp.place(out, dsp.pan(s * level, r.uniform(-spread, spread)), dsp.samples(t), wrap=False)
    return out


def whoosh(length: float, f_start: float, f_end: float, octaves: float = 1.6, seed: int = 0,
           env: np.ndarray | None = None, color: str = "pink") -> np.ndarray:
    n = dsp.samples(length)
    x = dsp.noise(n, seed, color)
    k = math.log(f_end / f_start)
    y = dsp.stft_filter(x, dsp.moving_band(lambda t: f_start * np.exp(k * np.clip(t / length, 0, 1)), octaves))
    return y * (env if env is not None else dsp.adsr(n, length * 0.4, 0.0, 1.0, length * 0.6))


def hiss(length: float, seed: int, lo: float = 2500, hi: float = 12000, attack: float = 0.01,
         t60: float | None = None) -> np.ndarray:
    n = dsp.samples(length)
    x = dsp.filt(dsp.noise(n, seed), dsp.chain(dsp.highpass(lo, 2), dsp.lowpass(hi, 1.5)))
    env = dsp.decay(n, t60, attack) if t60 else dsp.adsr(n, attack, 0, 1, length * 0.5)
    return x * env


def servo(length: float, f0: float, f1: float, seed: int = 0) -> np.ndarray:
    """An electric motor: a gear-whine harmonic series gliding in pitch, with brush noise."""
    n = dsp.samples(length)
    f = dsp.sweep(f0, f1, n, 1.0)
    amps = np.array([1.0, 0.5, 0.6, 0.2, 0.35, 0.1, 0.2, 0.08])
    tone = dsp.osc(amps, f, n) * 0.5
    brush = dsp.filt(dsp.noise(n, seed), dsp.bandpass(3500, 1.5)) * 0.15
    wobble = 1 - 0.25 * dsp.lfo(n, 23)
    return (tone + brush) * wobble * dsp.adsr(n, 0.03, 0, 1, 0.06)


def glass(f: float, length: float, t60: float, seed: int = 0, bright: float = 1.0) -> np.ndarray:
    n = dsp.samples(length)
    amps = [1.0, 0.45 * bright, 0.25 * bright, 0.12 * bright, 0.06 * bright]
    return dsp.partials([f * m for m in GLASS], amps, [t60, t60 * 0.6, t60 * 0.4, t60 * 0.25, t60 * 0.15], n, seed)


def bell(f: float, length: float, t60: float, seed: int = 0) -> np.ndarray:
    n = dsp.samples(length)
    amps = [0.5, 1.0, 0.6, 0.5, 0.4, 0.3, 0.25, 0.15, 0.1, 0.06]
    return dsp.partials([f * m for m in BELL], amps, [t60 * (1.3 - i * 0.1) for i in range(len(BELL))], n, seed)


def beep(f: float, length: float, harmonics: float = 0.2, attack: float = 0.004, release: float = 0.03
         ) -> np.ndarray:
    n = dsp.samples(length)
    tone = dsp.sine(f, n) + harmonics * dsp.sine(2 * f, n) + harmonics * 0.4 * dsp.sine(3 * f, n)
    return tone * dsp.adsr(n, attack, 0.0, 1.0, release)


def mix(*parts: np.ndarray) -> np.ndarray:
    """Sum mono or stereo parts of any lengths (shorter ones are padded with silence)."""
    n = max(p.shape[-1] for p in parts)
    if all(p.ndim == 1 for p in parts):
        out = np.zeros(n, dtype=F32)
        for p in parts:
            out[:len(p)] += p
        return out
    out2 = np.zeros((2, n), dtype=F32)
    for p in parts:
        out2[:, :p.shape[-1]] += dsp.stereo(p)
    return out2


def seq(length: float, *parts: tuple[float, np.ndarray], wrap: bool = False) -> np.ndarray:
    """Lay mono or stereo parts at their start times on a stereo track ``length`` seconds long."""
    out = np.zeros((2, dsp.samples(length)), dtype=F32)
    for start, part in parts:
        dsp.place(out, part, dsp.samples(start), wrap=wrap)
    return out


def finish(x: np.ndarray, room: str | None = None, wet: float = 0.2, peak_db: float = -1.0,
           hull: bool = False) -> np.ndarray:
    """Reverb, an optional hull filter (heard through the ship: muffled, with a resonant body), normalise."""
    x = dsp.stereo(x).astype(F32)
    if hull:
        x = dsp.filt(x, dsp.chain(dsp.lowpass(2600, 1.5), dsp.peak(140, 4, 1.2), dsp.peak(420, 3, 0.8),
                                  dsp.highpass(28, 2)))
    if room:
        x = dsp.reverb(x, room, wet)
    else:
        x = dsp.trim(x)
    x = dsp.fade(x, 0.0005, 0.0)
    return dsp.normalize(x, peak_db)


# Interface ----------------------------------------------------------------------------------------------
def ui_move() -> np.ndarray:
    n = dsp.samples(0.05)
    tick = dsp.sine(2600, n) * dsp.decay(n, 0.025, 0.0005) + 0.3 * dsp.sine(5200, n) * dsp.decay(n, 0.01, 0.0005)
    click = dsp.filt(dsp.noise(n, 1), dsp.highpass(5000)) * dsp.decay(n, 0.004, 0.0002) * 0.4
    return finish(dsp.pan(tick + click, 0.0), "plate", 0.08, -9)


def ui_select() -> np.ndarray:
    a = glass(1318.5, 0.5, 0.35, 2)
    b = glass(1975.5, 0.7, 0.5, 3)
    click = dsp.filt(dsp.noise(400, 4), dsp.highpass(4000)) * dsp.decay(400, 0.004, 0.0002)
    return finish(seq(0.8, (0, dsp.pan(a + np.pad(click, (0, len(a) - 400)), -0.15)), (0.055, dsp.pan(b, 0.15))),
                  "plate", 0.18, -6)


def ui_back() -> np.ndarray:
    a = glass(1568, 0.4, 0.25, 5)
    b = glass(1046.5, 0.5, 0.3, 6)
    return finish(seq(0.6, (0, dsp.pan(a, 0.15)), (0.06, dsp.pan(b, -0.15))), "plate", 0.15, -8)


def ui_error() -> np.ndarray:
    n = dsp.samples(0.11)
    amps = np.array([1, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15])
    buzz = dsp.osc(amps, 155.0, n) * dsp.adsr(n, 0.004, 0.02, 0.7, 0.03)
    buzz = dsp.filt(buzz, dsp.chain(dsp.lowpass(1800), dsp.highpass(120)))
    return finish(seq(0.3, (0, buzz), (0.14, buzz * 0.85)), "plate", 0.08, -6)


def coin() -> np.ndarray:
    a = glass(2093, 0.4, 0.3, 7)
    b = glass(3136, 0.9, 0.6, 8)
    sparkle = debris(10, 0.25, 0.5, 9, 5000, 11000, 0.01, 0.7)
    return finish(seq(1.0, (0, dsp.pan(a, -0.2)), (0.07, dsp.pan(b, 0.2)), (0.07, sparkle * 0.25)),
                  "plate", 0.22, -6)


def blip() -> np.ndarray:
    n = dsp.samples(0.045)
    f = dsp.sweep(1700, 2300, n)
    tone = dsp.sine(f, n) * dsp.adsr(n, 0.002, 0.0, 1.0, 0.02)
    tone = dsp.filt(tone, dsp.bandpass(2000, 2.0))  # through the comms speaker
    return finish(tone, None, 0, -12)


# Flight -------------------------------------------------------------------------------------------------
def bump() -> np.ndarray:
    thud = impact(110, 42, 0.5, 0.25, 0.5, 11)
    ring = metal(190, 0.7, 0.4, 12, 0.6) * 0.18
    grit = debris(12, 0.12, 0.3, 13, 400, 2500, 0.015)
    return finish(mix(thud, ring, grit * 0.3), "cockpit", 0.25, -2, hull=True)


def ore() -> np.ndarray:
    clinks = seq(0.6, (0, dsp.pan(glass(2400, 0.3, 0.12, 14, 0.7), -0.2)),
                 (0.045, dsp.pan(glass(3150, 0.35, 0.16, 15, 0.6), 0.25)),
                 (0.09, dsp.pan(glass(2780, 0.3, 0.1, 16, 0.5) * 0.6, 0.0)))
    thunk = impact(320, 160, 0.12, 0.05, 0.4, 17) * 0.5
    return finish(clinks + dsp.stereo(np.pad(thunk, (0, clinks.shape[1] - len(thunk)))), "cockpit", 0.3, -5)


def crumble() -> np.ndarray:
    rocks = debris(90, 0.7, 1.0, 18, 300, 3500, 0.03, 0.8, 1.4)
    rumble = dsp.filt(dsp.noise(dsp.samples(1.0), 19, "brown"), dsp.lowpass(180, 2))
    rumble = dsp.stereo(rumble * dsp.decay(len(rumble), 0.7, 0.01) * 0.6)
    return finish(rocks + rumble, "cockpit", 0.2, -3, hull=True)


def shoot() -> np.ndarray:
    n = dsp.samples(0.35)
    f = dsp.sweep(2400, 380, n, shape=4.0)
    mod = dsp.sine(f * 1.5, n) * 1.8 * dsp.decay(n, 0.15)
    zap = np.sin(2 * math.pi * dsp.phase(f, n) + mod).astype(F32) * dsp.decay(n, 0.22, 0.001)
    crack = dsp.filt(dsp.noise(n, 21), dsp.highpass(3000)) * dsp.decay(n, 0.03, 0.0005) * 0.6
    body = impact(160, 60, 0.25, 0.12, 0.0, 22) * 0.7
    sig = dsp.filt(zap * 0.6 + crack + np.pad(body, (0, n - len(body))), dsp.lowpass(9000))
    return finish(dsp.widen(sig, 9), "cockpit", 0.22, -3)


def enemy_shoot() -> np.ndarray:
    n = dsp.samples(0.45)
    f = dsp.sweep(900, 170, n, shape=2.5)
    buzz = dsp.osc(dsp.saw_amps(40), f, n) * dsp.decay(n, 0.3, 0.002)
    buzz = dsp.stft_filter(buzz, dsp.moving_band(lambda t: 2600 * np.exp(-t * 7) + 300, 1.4, 0.15))
    crack = dsp.filt(dsp.noise(n, 23), dsp.bandpass(5000, 2)) * dsp.decay(n, 0.05, 0.0005) * 0.7
    return finish(dsp.widen(dsp.saturate(buzz * 1.4 + crack, 1.8), 14), "space", 0.18, -4)


def bolt_hit() -> np.ndarray:
    sizzle = debris(40, 0.12, 0.3, 24, 2500, 9000, 0.008, 0.6)
    pop = impact(420, 120, 0.15, 0.06, 0.8, 25)
    return finish(sizzle * 0.7 + dsp.stereo(np.pad(pop, (0, sizzle.shape[1] - len(pop)))), "cockpit", 0.2, -4)


def shatter() -> np.ndarray:
    boom = impact(85, 30, 1.6, 0.8, 0.9, 26, 1.2)
    rocks = debris(160, 1.0, 1.8, 27, 250, 5000, 0.035, 1.0, 1.8)
    crack = dsp.filt(dsp.noise(dsp.samples(0.2), 28), dsp.bandpass(1800, 2.5)) * dsp.decay(dsp.samples(0.2), 0.08)
    x = dsp.stereo(boom) * 0.9
    dsp.place(x, rocks * 0.8, 0, wrap=False)
    dsp.place(x, dsp.widen(crack * 0.8), 0, wrap=False)
    return finish(x, "space", 0.25, -1, hull=True)


def shield_hit() -> np.ndarray:
    n = dsp.samples(0.7)
    # A resonant energy field: detuned partials shimmering against each other, swept by a ripple.
    tones = sum(dsp.sine(f, n) for f in (620, 627, 1243, 1871)) * dsp.decay(n, 0.5, 0.002)
    ripple = 0.6 + 0.4 * np.sin(2 * math.pi * np.cumsum(dsp.sweep(40, 9, n)) / SR)
    zap = dsp.filt(dsp.noise(n, 29), dsp.bandpass(4500, 1.5)) * dsp.decay(n, 0.12, 0.001) * 1.5
    sig = dsp.stft_filter(tones * ripple * 0.35 + zap,
                          dsp.moving_band(lambda t: 3800 * np.exp(-t * 3.5) + 600, 2.2, 0.2))
    return finish(dsp.widen(sig, 17), "plate", 0.3, -3)


def hull_hit() -> np.ndarray:
    thud = impact(95, 35, 1.0, 0.45, 0.8, 30, 1.2)
    plate = metal(115, 1.6, 1.2, 31, 0.9) * 0.45
    creak = dsp.stft_filter(dsp.noise(dsp.samples(0.6), 32, "brown"),
                            dsp.moving_band(lambda t: 260 + 140 * np.sin(t * 9), 0.4)) * 0.6
    creak *= dsp.adsr(len(creak), 0.1, 0, 1, 0.3)
    sparks = debris(25, 0.4, 0.8, 33, 3000, 9000, 0.01, 0.8)
    x = dsp.stereo(thud + np.pad(plate[:len(thud)], (0, max(0, len(thud) - len(plate)))))
    dsp.place(x, dsp.widen(creak), dsp.samples(0.08), wrap=False)
    dsp.place(x, sparks * 0.5, 0, wrap=False)
    return finish(x, "cockpit", 0.3, -1, hull=True)


def explosion() -> np.ndarray:
    length = 3.5
    n = dsp.samples(length)
    sub = impact(70, 22, length, 2.0, 0.0, 34, 1.3)
    body = dsp.noise(n, 35, "pink")
    body = dsp.stft_filter(body, dsp.moving_lowpass(lambda t: 4500 * np.exp(-t * 2.2) + 120, 1.5))
    body *= dsp.decay(n, 2.6, 0.004)
    crackle = debris(260, 2.2, length, 36, 500, 7000, 0.02, 1.0, 2.5)
    rumble = dsp.filt(dsp.noise(n, 37, "brown"), dsp.lowpass(90, 2)) * dsp.adsr(n, 0.15, 0.6, 0.5, 2.5)
    x = dsp.widen(sub * 1.1 + body * 0.9 + rumble * 0.8, 21)
    x += crackle * 0.55
    return finish(x, "space", 0.35, -0.5, hull=True)


def pickup() -> np.ndarray:
    rise = whoosh(0.5, 1200, 5000, 1.0, 38) * 0.35
    chime = seq(0.9, (0.12, dsp.pan(glass(1568, 0.6, 0.4, 39), -0.25)), (0.2, dsp.pan(glass(2349, 0.7, 0.5, 40),
                                                                                       0.25)))
    dsp.place(chime, dsp.widen(rise), 0, wrap=False)
    return finish(chime, "plate", 0.25, -4)


def evade() -> np.ndarray:
    n = dsp.samples(0.6)
    env = dsp.env_points(n, [(0, 0), (0.04, 1), (0.25, 0.6), (0.6, 0)], 1.5)
    gust = whoosh(0.6, 3500, 500, 1.4, 41, env)
    thrust = dsp.filt(dsp.noise(n, 42, "brown"), dsp.lowpass(250)) * env * 0.8
    left, right = gust * 0.9 + thrust, np.roll(gust, dsp.samples(0.012)) * 0.9 + thrust
    return finish(np.stack([left, right]), "cockpit", 0.15, -3)


def jump_charge() -> np.ndarray:
    """Three seconds of hyperdrive spooling up: a rising harmonic whine, a pulsing field and a building roar."""
    length = 3.2
    n = dsp.samples(length)
    t = dsp.times(n)
    f = dsp.sweep(55, 420, n, 0.7)
    amps = np.array([1, 0.6, 0.45, 0.3, 0.25, 0.2, 0.12, 0.1, 0.08, 0.06])
    bright = np.clip(t / length, 0, 1).astype(F32) ** 1.5
    whine = dsp.morph(amps * np.exp(-np.arange(10) * 0.5), amps, f, n, bright)
    rate = 3 + 22 * (t / length) ** 2
    pulse = (0.55 + 0.45 * np.sin(2 * math.pi * np.cumsum(rate) / SR)).astype(F32)
    roar = dsp.stft_filter(dsp.noise(n, 43, "pink"), dsp.moving_band(lambda tt: 200 * np.exp(tt * 1.0), 2.0))
    sub = dsp.sine(dsp.sweep(30, 55, n), n)
    env = dsp.env_points(n, [(0, 0), (0.6, 0.45), (2.9, 1.0), (length, 0.9)])
    x = dsp.widen((whine * 0.5 * pulse + roar * 0.35 + sub * 0.4) * env, 15)
    x = dsp.fade(dsp.reverb(x, "cockpit", 0.2, tail=False), 0.0, 0.06)
    return dsp.normalize(x, -2)


def jump() -> np.ndarray:
    length = 3.0
    n = dsp.samples(length)
    boom = impact(60, 20, length, 1.5, 0.6, 44, 1.4)
    tear = whoosh(1.4, 9000, 140, 2.0, 45, dsp.env_points(dsp.samples(1.4), [(0, 1), (0.05, 1), (1.4, 0)], 2.0))
    drop = dsp.sine(dsp.sweep(1400, 45, dsp.samples(1.2), 2.5), dsp.samples(1.2)) * dsp.decay(dsp.samples(1.2), 1.0)
    shimmer = sum(dsp.pan(glass(f, 2.5, 2.0, 46 + i, 0.6) * 0.15, p)
                  for i, (f, p) in enumerate(((880, -0.6), (1320, 0.5), (1760, -0.2), (2640, 0.7))))
    x = dsp.stereo(boom)
    dsp.place(x, dsp.widen(tear * 1.1, 11), 0, wrap=False)
    dsp.place(x, dsp.widen(drop * 0.5, 7), 0, wrap=False)
    dsp.place(x, shimmer, dsp.samples(0.25), wrap=False)
    return finish(x[:, :n], "space", 0.4, -0.5)


def warning() -> np.ndarray:
    a = beep(880, 0.12, 0.3)
    b = beep(660, 0.16, 0.3)
    return finish(dsp.filt(seq(0.35, (0, a), (0.15, b)), dsp.bandpass(1100, 3.0)), "cockpit", 0.15, -5)


def repair() -> np.ndarray:
    clicks = np.zeros((2, dsp.samples(1.0)), dtype=F32)
    for i in range(7):  # a ratchet
        c = metal(2100 + 90 * (i % 2), 0.08, 0.03, 50 + i, 1.0) * 0.7
        dsp.place(clicks, dsp.pan(c, 0.2), dsp.samples(0.06 + i * 0.065), wrap=False)
    whir = servo(0.5, 300, 520, 51) * 0.45
    sp = hiss(0.35, 52, 3000, 10000, 0.02, 0.25) * 0.4
    done = glass(1760, 0.6, 0.4, 53, 0.8) * 0.6
    x = clicks
    dsp.place(x, dsp.pan(whir, -0.2), 0, wrap=False)
    dsp.place(x, dsp.widen(sp), dsp.samples(0.45), wrap=False)
    x = np.concatenate([x, np.zeros((2, dsp.samples(0.6)), F32)], axis=1)
    dsp.place(x, dsp.pan(done, 0), dsp.samples(0.58), wrap=False)
    return finish(x, "cockpit", 0.2, -4)


def refine() -> np.ndarray:
    whir = servo(0.55, 180, 640, 54) * 0.6
    grind = debris(40, 0.45, 0.6, 55, 800, 3000, 0.012, 0.4) * 0.5
    clunk = mix(impact(140, 70, 0.3, 0.12, 0.6, 56), metal(300, 0.4, 0.25, 57, 0.6) * 0.3)
    x = mix(whir, grind)
    x = np.concatenate([x, np.zeros((2, dsp.samples(0.45)), F32)], axis=1)
    dsp.place(x, dsp.stereo(clunk), dsp.samples(0.52), wrap=False)
    return finish(x, "cockpit", 0.2, -4)


def lost() -> np.ndarray:
    """The ship dies: its power hum winds down, the hull groans and the lights crackle out."""
    length = 4.0
    n = dsp.samples(length)
    f = dsp.sweep(180, 22, n, 1.4)
    amps = np.array([1, 0.7, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1])
    wind_down = dsp.osc(amps, f, n) * dsp.env_points(n, [(0, 0), (0.05, 1), (2.5, 0.6), (length, 0)])
    groan = dsp.stft_filter(dsp.noise(n, 58, "brown"), dsp.moving_band(lambda t: 200 * np.exp(-t * 0.4) + 50 +
                                                                       30 * np.sin(t * 5), 0.5))
    groan *= dsp.env_points(n, [(0, 0), (0.6, 1), (3.0, 0.6), (length, 0)])
    sparks = debris(80, 2.5, length, 59, 2500, 9000, 0.012, 1.0, 1.5)
    boom = impact(55, 20, 2.5, 1.6, 0.6, 60, 1.0)
    x = dsp.widen(dsp.saturate(wind_down * 0.6, 2.0) + groan * 0.8, 18) + sparks * 0.35
    dsp.place(x, dsp.stereo(boom), 0, wrap=False)
    return finish(x, "space", 0.3, -1, hull=True)


# Places, progress and people ----------------------------------------------------------------------------
def chime() -> np.ndarray:
    return finish(seq(1.4, (0, dsp.pan(bell(1046.5, 1.2, 0.9, 61), -0.2)),
                      (0.11, dsp.pan(bell(1568, 1.3, 1.0, 62), 0.2))), "hall", 0.25, -6)


def discovery() -> np.ndarray:
    notes = (783.99, 987.77, 1174.66, 1567.98, 1975.53)  # G major add9 rising
    parts = [(i * 0.09, dsp.pan(glass(f, 2.2, 1.6, 63 + i, 0.9), -0.6 + 0.3 * i)) for i, f in enumerate(notes)]
    pad_n = dsp.samples(2.4)
    pad = sum(dsp.osc(dsp.saw_amps(12) * np.exp(-np.arange(12) * 0.35), f, pad_n) for f in (196, 293.66, 392))
    pad = pad * dsp.adsr(pad_n, 0.25, 0.3, 0.6, 1.5) * 0.12
    x = seq(2.6, *parts, (0, dsp.widen(pad, 13)))
    return finish(x, "space", 0.35, -3)


def fanfare() -> np.ndarray:
    """An achievement: a short brass swell in fifths, a timpani roll and a ringing bell."""
    n = dsp.samples(2.0)
    x = np.zeros((2, n), dtype=F32)
    for i, (midi, p) in enumerate(((48, 0), (55, -0.3), (60, 0.3), (64, -0.15), (67, 0.15))):
        f = dsp.midi_hz(midi)
        env = dsp.env_points(n, [(0, 0), (0.08, 0.7), (0.35, 1.0), (1.2, 0.8), (2.0, 0)])
        tone = dsp.morph(dsp.saw_amps(24) * np.exp(-np.arange(24) * 0.45), dsp.saw_amps(24),
                         dsp.vibrato(f, n, 5.2, 8, 0.4, i), n, env ** 2)
        x += dsp.pan(tone * env * 0.18, p)
    for i in range(10):  # timpani roll into a hit
        hit = impact(98, 92, 0.5, 0.4, 0.1, 70 + i, 1.0) * (0.15 + 0.06 * i)
        dsp.place(x, dsp.pan(hit, (-1) ** i * 0.2), dsp.samples(i * 0.03), wrap=False)
    dsp.place(x, dsp.pan(bell(1046.5, 1.6, 1.4, 80) * 0.3, 0.1), dsp.samples(0.3), wrap=False)
    return finish(x, "hall", 0.3, -2)


def dock() -> np.ndarray:
    """Docking: clamps slam shut (heavy metal), latches lock, the seal pressurises."""
    slam = mix(impact(120, 50, 1.0, 0.5, 0.9, 81, 1.1), metal(95, 1.2, 0.9, 82, 0.7) * 0.4)
    latch1 = metal(800, 0.2, 0.08, 83, 1.0) * 0.5
    latch2 = metal(760, 0.2, 0.08, 84, 1.0) * 0.5
    seal = hiss(1.0, 85, 1500, 9000, 0.05, 0.6) * 0.35
    x = seq(2.0, (0, dsp.stereo(slam)), (0.32, dsp.pan(latch1, -0.5)), (0.41, dsp.pan(latch2, 0.5)),
            (0.55, dsp.widen(seal)))
    return finish(x, "hangar", 0.25, -1, hull=True)


def undock() -> np.ndarray:
    release = hiss(0.5, 86, 1200, 8000, 0.01, 0.35) * 0.6
    clamps = mix(impact(180, 90, 0.4, 0.15, 0.6, 87), metal(420, 0.4, 0.2, 88, 0.8) * 0.4)
    puff = whoosh(0.6, 300, 900, 2.0, 89) * 0.6
    x = seq(1.3, (0, dsp.widen(release)), (0.15, dsp.stereo(clamps)), (0.4, dsp.widen(puff, 10)))
    return finish(x, "hangar", 0.2, -2, hull=True)


def touchdown() -> np.ndarray:
    """Landing gear meeting ground: a heavy thud, struts compressing, dust and gravel."""
    thud = impact(80, 30, 1.0, 0.45, 0.8, 90, 1.3)
    strut = dsp.stft_filter(dsp.noise(dsp.samples(0.5), 91, "brown"), dsp.moving_band(lambda t: 500 - 600 * t, 0.6))
    strut *= dsp.adsr(len(strut), 0.03, 0, 1, 0.3)
    gravel = debris(70, 0.5, 1.0, 92, 500, 4000, 0.02, 1.0, 2.0)
    dust = hiss(1.0, 93, 800, 5000, 0.05, 0.8) * 0.3
    x = seq(1.5, (0, dsp.stereo(thud)), (0.03, dsp.widen(strut * 0.4)), (0, gravel * 0.6), (0.02, dsp.widen(dust)))
    return finish(x, "outdoor", 0.2, -1)


def hatch() -> np.ndarray:
    """Hatch cycle: seal pops, pressure hisses out, the motor runs, the door thunks home."""
    pop = impact(240, 110, 0.1, 0.04, 1.0, 94)
    vent = hiss(0.55, 95, 1500, 10000, 0.02, 0.5) * 0.5
    motor = servo(0.5, 160, 210, 96) * 0.4
    thunk = mix(impact(150, 70, 0.3, 0.1, 0.6, 97), metal(330, 0.3, 0.15, 98, 0.5) * 0.3)
    x = seq(1.1, (0, dsp.stereo(pop)), (0.02, dsp.widen(vent)), (0.15, dsp.pan(motor, 0.1)), (0.66, dsp.stereo(thunk)))
    return finish(x, "outdoor", 0.15, -2)


def land() -> np.ndarray:
    """Atmospheric descent: the roar of entry builds and settles into the retro-thrusters."""
    length = 1.6
    n = dsp.samples(length)
    env = dsp.env_points(n, [(0, 0), (0.45, 1), (1.0, 0.8), (length, 0)])
    roar = dsp.stft_filter(dsp.noise(n, 99, "pink"), dsp.moving_band(lambda t: 900 * np.exp(-t * 1.1) + 150, 2.2))
    rumble = dsp.filt(dsp.noise(n, 100, "brown"), dsp.lowpass(140)) * 0.9
    buffet = 1 - 0.35 * dsp.smooth_random(n, 14, 101)
    return finish(dsp.widen((roar + rumble) * env * buffet, 19), "outdoor", 0.2, -2)


def takeoff() -> np.ndarray:
    length = 1.8
    n = dsp.samples(length)
    env = dsp.env_points(n, [(0, 0), (0.25, 0.7), (1.2, 1.0), (length, 0)])
    roar = dsp.stft_filter(dsp.noise(n, 102, "pink"), dsp.moving_band(lambda t: 140 * np.exp(t * 1.4), 2.4))
    rumble = dsp.filt(dsp.noise(n, 103, "brown"), dsp.lowpass(110)) * 1.1
    whine = dsp.osc(np.array([1, 0.3, 0.2]), dsp.sweep(300, 1100, n), n) * 0.08
    crackle = debris(60, 1.4, length, 104, 1000, 6000, 0.01, 1.0, 1.0) * 0.35
    x = dsp.widen((roar + rumble + whine) * env, 19) + crackle
    return finish(x, "outdoor", 0.25, -1)


def hail() -> np.ndarray:
    """Incoming transmission: a two-tone call through a narrow comms band, with static."""
    a = beep(1046.5, 0.13, 0.15)
    b = beep(1396.9, 0.22, 0.15)
    static = dsp.filt(dsp.noise(dsp.samples(0.5), 105), dsp.bandpass(2200, 2.0)) * 0.08
    static *= dsp.adsr(len(static), 0.02, 0, 1, 0.2)
    x = seq(0.6, (0, a), (0.17, b), (0, static))
    x = dsp.filt(x, dsp.chain(dsp.highpass(400, 2), dsp.lowpass(4000, 2)))
    return finish(dsp.saturate(x * 2.0, 1.3), "cockpit", 0.2, -4)


def step() -> np.ndarray:
    """A boot on regolith: a soft heel thump, then a crunch of grit."""
    thump = impact(95, 60, 0.12, 0.05, 0.2, 106, 0.7)
    crunch = debris(28, 0.07, 0.15, 107, 900, 6000, 0.008, 0.3, 1.2)
    x = dsp.stereo(np.pad(thump, (0, crunch.shape[1] - len(thump)))) + crunch * 0.8
    return finish(x, "outdoor", 0.08, -5)


def sample() -> np.ndarray:
    """A sample collected: the scanner sweeps, then confirms."""
    scan = dsp.sine(dsp.sweep(1300, 2600, dsp.samples(0.18)), dsp.samples(0.18)) * \
        dsp.adsr(dsp.samples(0.18), 0.01, 0, 1, 0.05) * 0.3
    ok = glass(2637, 0.5, 0.3, 108, 0.8) * 0.6
    return finish(seq(0.8, (0, dsp.widen(scan, 6)), (0.17, dsp.pan(ok, 0.15))), "plate", 0.18, -5)


# Inside the suit and the cockpit (SHR-019) -----------------------------------------------------------------
# In vacuum nothing outside is heard: what reaches the ear comes through the suit or the hull, so footsteps
# are a bone-conducted thud with no crunch, and the cockpit sonifies what its sensors see.
def suit_step() -> np.ndarray:
    """A boot on airless ground, heard through the suit: a dull low thud and the suit's own creak, no grit."""
    thud = impact(70, 45, 0.18, 0.07, 0.05, 140, 0.9)
    thud = dsp.filt(thud, dsp.chain(dsp.lowpass(420, 1.5), dsp.peak(90, 4, 1.0)))
    creak = dsp.filt(dsp.noise(dsp.samples(0.09), 141, "pink"), dsp.bandpass(950, 3.0)) * \
        dsp.adsr(dsp.samples(0.09), 0.02, 0, 1, 0.05) * 0.12
    return finish(seq(0.3, (0, dsp.stereo(thud)), (0.03, dsp.widen(creak, 3))), "helmet", 0.3, -6)


def suit_move() -> np.ndarray:
    """The suit flexing: fabric layers rubbing and a joint bearing turning, close to the ear."""
    n = dsp.samples(0.45)
    rub = dsp.stft_filter(dsp.noise(n, 142, "pink"), dsp.moving_band(lambda t: 1400 - 900 * t, 1.2))
    rub *= dsp.env_points(n, [(0, 0), (0.12, 1), (0.3, 0.6), (0.45, 0)])
    bearing = metal(1250, 0.3, 0.12, 143, 0.4) * 0.08
    return finish(mix(dsp.widen(rub * 0.6, 4), dsp.stereo(bearing)), "helmet", 0.3, -14)


def suit_alarm() -> np.ndarray:
    """The suit's caution tone: three short high beeps inside the helmet."""
    beeps = [(0.0, beep(1568, 0.07, 0.1)), (0.11, beep(1568, 0.07, 0.1)), (0.22, beep(1568, 0.07, 0.1))]
    x = dsp.filt(seq(0.45, *beeps), dsp.bandpass(1600, 2.0))
    return finish(x, "helmet", 0.2, -6)


def radio() -> np.ndarray:
    """A radio channel opening or closing: the squelch tail, a burst of band-limited static and a click."""
    n = dsp.samples(0.22)
    static = dsp.filt(dsp.noise(n, 144), dsp.chain(dsp.highpass(500, 2), dsp.lowpass(3400, 2)))
    static *= dsp.env_points(n, [(0, 0), (0.005, 1), (0.12, 0.35), (0.22, 0)])
    click = impact(1800, 1200, 0.02, 0.008, 0.6, 145, 0.3)
    return finish(mix(dsp.stereo(static * 0.45), dsp.stereo(click)), None, 0, -12)


def sensor() -> np.ndarray:
    """The cockpit's sonification of a contact's weapon or hit outside: a short soft tick in the console."""
    tick = glass(2349, 0.12, 0.06, 146, 0.5) * 0.7
    return finish(dsp.filt(tick, dsp.bandpass(2300, 2.0)), "cockpit", 0.12, -16)


def sensor_big() -> np.ndarray:
    """The cockpit's sonification of a breakup or destruction outside: a low two-tone console alert."""
    a = beep(523.3, 0.14, 0.25)
    b = beep(392.0, 0.22, 0.25)
    return finish(dsp.filt(seq(0.42, (0, a), (0.15, b)), dsp.bandpass(700, 1.5)), "cockpit", 0.2, -10)


# Ambient loops ------------------------------------------------------------------------------------------
def _loop_freq(f: float, n: int) -> float:
    """The nearest frequency with a whole number of cycles in ``n`` samples (so a loop's tone joins up)."""
    cycles = max(1, round(f * n / SR))
    return cycles * SR / n


def _loop_lfo(n: int, rate: float, phase0: float = 0.0) -> np.ndarray:
    return dsp.lfo(n, _loop_freq(rate, n), "sine", phase0)


def loop_engine() -> np.ndarray:
    """Main thrusters through the hull: deep rumble, a mid roar of combustion and a turbine whine."""
    n = dsp.samples(4.0)
    rumble = dsp.filt(dsp.noise(n, 120, "brown"), dsp.chain(dsp.lowpass(160, 2), dsp.highpass(25)), True)
    roar = dsp.filt(dsp.noise(n, 121, "pink"), dsp.chain(dsp.bandpass(600, 2.5)), True) * 0.45
    roar *= 0.8 + 0.2 * dsp.smooth_random(n, 9, 122, circular=True)
    fw = _loop_freq(1180, n)
    whine = (dsp.sine(dsp.vibrato(fw, n, _loop_freq(0.5, n), 10), n) * 0.06
             + dsp.sine(_loop_freq(2365, n), n) * 0.02)
    hum = dsp.osc(np.array([1, 0.5, 0.3, 0.15]), _loop_freq(41, n), n) * 0.35
    left = rumble + roar + whine + hum
    right = np.roll(rumble, 400) + np.roll(roar, 777) + whine + hum
    x = np.stack([left, right]).astype(F32)
    return dsp.normalize(dsp.reverb(x, "cockpit", 0.3, circular=True), -3)


def loop_laser() -> np.ndarray:
    """The mining beam: a buzzing power hum, a sizzle and a crackle of ionised rock."""
    n = dsp.samples(3.0)
    f = _loop_freq(110, n)
    buzz = dsp.osc(dsp.saw_amps(60) * (1 + 0.5 * np.sin(np.arange(60) * 0.7)), dsp.vibrato(f, n, _loop_freq(6, n),
                                                                                             12), n)
    buzz = dsp.filt(buzz, dsp.chain(dsp.bandpass(1300, 3.0), dsp.peak(3300, 6, 0.5)), True) * 0.5
    sizzle = dsp.filt(dsp.noise(n, 123), dsp.chain(dsp.highpass(5000, 2), dsp.lowpass(14000)), True) * 0.25
    sizzle *= 0.6 + 0.4 * dsp.smooth_random(n, 30, 124, circular=True)
    r = dsp.rng(125)
    crackle = np.zeros(n, dtype=F32)
    for _ in range(140):
        k = dsp.samples(r.uniform(0.002, 0.01))
        s = dsp.filt(dsp.noise(k, int(r.integers(1 << 30))), dsp.bandpass(r.uniform(1500, 7000), 1.0))
        start = int(r.integers(n))
        idx = (start + np.arange(k)) % n
        crackle[idx] += s * dsp.decay(k, k / SR) * r.uniform(0.2, 1.0)
    x = dsp.widen(buzz + sizzle, 8, True) + dsp.widen(crackle * 0.5, 3, True)
    return dsp.normalize(dsp.reverb(x, "cockpit", 0.2, circular=True), -4)


def loop_hum() -> np.ndarray:
    """The ship's interior: mains hum, air handlers and distant machinery."""
    n = dsp.samples(8.0)
    f = _loop_freq(60, n)
    mains = dsp.osc(np.array([1, 0.25, 0.4, 0.1, 0.15]), f, n) * 0.5
    air = dsp.filt(dsp.noise(n, 126, "pink"), dsp.chain(dsp.lowpass(1800, 1.5), dsp.highpass(120)), True) * 0.35
    air *= 0.9 + 0.1 * _loop_lfo(n, 0.25)
    fans = dsp.filt(dsp.noise(n, 127), dsp.bandpass(_loop_freq(240, n), 0.15), True) * 0.25
    beat = _loop_lfo(n, 0.5)
    machinery = dsp.osc(np.array([1, 0.6, 0.3]), _loop_freq(37, n), n) * 0.15 * beat
    x = np.stack([mains + air + fans + machinery, mains + np.roll(air, 1000) + fans * 0.8 + machinery])
    return dsp.normalize(dsp.reverb(x.astype(F32), "cockpit", 0.4, circular=True), -6)


def loop_alarm() -> np.ndarray:
    """A modern ship alert: a rising-falling two-tone whoop, cut short (period 1.2 s)."""
    n = dsp.samples(1.2)
    half = dsp.samples(0.4)
    f = np.concatenate([dsp.sweep(620, 940, half), dsp.sweep(940, 940, n - half)])
    tone = dsp.osc(np.array([1, 0.35, 0.25, 0.1, 0.08]), f, n)
    env = dsp.env_points(n, [(0, 0), (0.01, 1), (0.62, 1), (0.66, 0), (1.2, 0)])
    sig = dsp.filt(tone * env, dsp.bandpass(1300, 2.5)) * 0.8
    return dsp.normalize(dsp.reverb(sig, "cockpit", 0.35, circular=True), -6)


def loop_wind() -> np.ndarray:
    """Planetary wind: broad noise gusting slowly, a whistle that rises with the gusts, and a low moan."""
    n = dsp.samples(12.0)
    gust = dsp.smooth_random(n, 0.6, 128, circular=True) ** 1.5
    gust_t = lambda t: np.interp(t * SR, np.arange(n), gust)  # noqa: E731
    base = dsp.noise(n, 129, "pink")
    body = dsp.stft_filter(base, dsp.moving_lowpass(lambda t: 300 + 1800 * gust_t(t), 1.5), circular=True)
    whistle = dsp.stft_filter(dsp.noise(n, 130), dsp.moving_band(lambda t: 700 + 900 * gust_t(t), 0.12),
                              circular=True) * 0.6
    moan = dsp.filt(dsp.noise(n, 131, "brown"), dsp.bandpass(110, 0.6), True) * 0.7
    level = (0.45 + 0.55 * gust).astype(F32)
    left = (body + whistle) * level + moan
    right = (np.roll(body, 3000) + np.roll(whistle, 9000)) * np.roll(level, 2000) + moan
    return dsp.normalize(np.stack([left, right]).astype(F32), -3)


def loop_scoop() -> np.ndarray:
    """Fuel scooping in a star's corona: turbulent roar, low pressure rumble, plasma crackle."""
    n = dsp.samples(4.0)
    roar = dsp.stft_filter(dsp.noise(n, 132, "pink"),
                           dsp.moving_band(lambda t: 450 + 250 * np.sin(2 * math.pi * _loop_freq(0.75, n) * t), 2.5),
                           circular=True)
    rumble = dsp.filt(dsp.noise(n, 133, "brown"), dsp.lowpass(80, 2), True) * 1.2
    r = dsp.rng(134)
    crackle = np.zeros(n, dtype=F32)
    for _ in range(60):
        k = dsp.samples(r.uniform(0.004, 0.02))
        s = dsp.filt(dsp.noise(k, int(r.integers(1 << 30))), dsp.bandpass(r.uniform(800, 4000), 1.5))
        idx = (int(r.integers(n)) + np.arange(k)) % n
        crackle[idx] += s * dsp.decay(k, k / SR) * r.uniform(0.2, 0.8)
    x = dsp.widen(roar + rumble, 23, True) + dsp.widen(crackle * 0.4, 5, True)
    return dsp.normalize(dsp.reverb(x, "cockpit", 0.25, circular=True), -3)


def loop_rcs() -> np.ndarray:
    """Reaction-control thrusters heard through the hull: valve pops, short gas bursts and a structural tick
    (irregular, so held thrusting doesn't sound like a machine gun)."""
    n = dsp.samples(2.0)
    out = np.zeros((2, n), dtype=F32)
    r = dsp.rng(147)
    t = 0.0
    k = 0
    while t < 1.95:
        length = r.uniform(0.05, 0.12)
        m = dsp.samples(length)
        burst = dsp.filt(dsp.noise(m, 148 + k, "pink"), dsp.chain(dsp.bandpass(r.uniform(350, 700), 1.4)))
        burst *= dsp.env_points(m, [(0, 0), (0.004, 1), (length * 0.6, 0.5), (length, 0)])
        pop = impact(r.uniform(160, 240), 90, 0.06, 0.02, 0.4, 200 + k, 0.6)
        part = mix(burst * 0.7, pop)
        dsp.place(out, dsp.pan(part, r.uniform(-0.6, 0.6)), dsp.samples(t), wrap=True)
        t += r.uniform(0.09, 0.2)
        k += 1
    out = dsp.filt(out, dsp.chain(dsp.lowpass(2200, 1.5), dsp.peak(160, 4, 1.0), dsp.highpass(40)))
    return dsp.normalize(dsp.reverb(out.astype(F32), "cockpit", 0.3, circular=True), -6)


def loop_creak() -> np.ndarray:
    """Structural resonance: the hull's low inharmonic modes, excited by thrust and turning, with slow creaks
    as panels shift."""
    n = dsp.samples(6.0)
    modes = (47.0, 74.5, 103.0, 151.0, 212.0)
    body = np.zeros(n, dtype=F32)
    for i, f in enumerate(modes):
        env = 0.45 + 0.55 * dsp.smooth_random(n, 0.6 + 0.2 * i, 150 + i, circular=True)
        body += dsp.sine(_loop_freq(f, n), n) * env * (0.6 / (1 + i * 0.5))
    excite = dsp.filt(dsp.noise(n, 156, "brown"), dsp.chain(dsp.lowpass(260, 1.5), dsp.highpass(30)), True) * 0.5
    creaks = np.zeros(n, dtype=F32)
    r = dsp.rng(157)
    for j in range(5):
        m = dsp.samples(r.uniform(0.25, 0.6))
        f = dsp.sweep(r.uniform(140, 260), r.uniform(90, 150), m)
        c = dsp.osc(np.array([1, 0.6, 0.4, 0.3, 0.2]), f, m) * dsp.env_points(m, [(0, 0), (0.05, 1), (m / SR, 0)])
        idx = (int(r.integers(n)) + np.arange(m)) % n
        creaks[idx] += dsp.filt(c, dsp.bandpass(400, 1.0)) * 0.25
    x = np.stack([body + excite + creaks, np.roll(body, 300) + np.roll(excite, 900) + creaks * 0.7]).astype(F32)
    return dsp.normalize(dsp.reverb(x, "cockpit", 0.35, circular=True), -6)


def loop_lifesupport() -> np.ndarray:
    """Life support: the CO2 scrubber's pump cycling every few seconds and the cabin's air moving."""
    n = dsp.samples(6.0)
    cycle = _loop_lfo(n, 1.0 / 3.0) ** 3
    pump = dsp.osc(np.array([1, 0.5, 0.35, 0.2]), _loop_freq(98, n), n) * (0.2 + 0.8 * cycle) * 0.25
    flow = dsp.filt(dsp.noise(n, 158, "pink"), dsp.chain(dsp.bandpass(700, 1.0)), True) * (0.3 + 0.4 * cycle)
    valve = dsp.filt(dsp.noise(n, 159), dsp.chain(dsp.highpass(3000), dsp.lowpass(8000)), True) * 0.04 * cycle
    x = np.stack([pump + flow + valve, pump + np.roll(flow, 2000) + valve]).astype(F32)
    return dsp.normalize(dsp.reverb(x, "cockpit", 0.3, circular=True), -6)


def _breaths(period: float, seed: int, depth: float) -> np.ndarray:
    """Breathing inside a helmet, one breath per ``period`` seconds: inhale through the teeth, a pause,
    a longer exhale, all close and dull."""
    n = dsp.samples(period)
    inhale_end, exhale_start = 0.36 * period, 0.45 * period
    t = dsp.times(n)
    env_in = np.clip(np.sin(np.pi * np.clip(t / inhale_end, 0, 1)), 0, 1) ** 1.5
    env_out = np.clip(np.sin(np.pi * np.clip((t - exhale_start) / (period * 0.5), 0, 1)), 0, 1) ** 1.2
    inhale = dsp.filt(dsp.noise(n, seed, "pink"), dsp.chain(dsp.bandpass(1700, 1.4)), True) * env_in * 0.6
    exhale = dsp.filt(dsp.noise(n, seed + 1, "pink"), dsp.chain(dsp.bandpass(900, 1.2)), True) * env_out
    body = dsp.filt(dsp.noise(n, seed + 2, "brown"), dsp.lowpass(300, 1.0), True) * env_out * 0.4 * depth
    x = inhale + exhale + body
    return dsp.normalize(dsp.reverb(np.stack([x, x * 0.96]).astype(F32), "helmet", 0.35, circular=True), -6)


def loop_breath() -> np.ndarray:
    """Calm breathing in the suit (a breath every 4 s)."""
    return _breaths(4.0, 160, 0.6)


def loop_breath_hard() -> np.ndarray:
    """Hard breathing after exertion (a breath every 2.2 s, deeper)."""
    return _breaths(2.2, 164, 1.0)


def loop_suit_fan() -> np.ndarray:
    """The suit's ventilation: a small fan's whine and the oxygen flow past the ears."""
    n = dsp.samples(4.0)
    whine = dsp.osc(np.array([1, 0.3, 0.15]), _loop_freq(410, n), n) * 0.05
    flow = dsp.filt(dsp.noise(n, 168, "pink"), dsp.chain(dsp.highpass(600, 1.2), dsp.lowpass(5000, 1.2)), True) * 0.4
    flow *= 0.92 + 0.08 * _loop_lfo(n, 0.5)
    x = np.stack([whine + flow, whine + np.roll(flow, 700)]).astype(F32)
    return dsp.normalize(dsp.reverb(x, "helmet", 0.3, circular=True), -9)
