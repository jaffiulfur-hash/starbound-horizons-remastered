"""The instruments of the music: each renders one note as float32 audio at ``dsp.SR``.

Tonal instruments are additive or wavetable models whose spectra imitate the real thing:

* **pad:** three detuned band-limited saws, darkened, slow to swell (analogue-style synth pad);
* **strings:** a saw ensemble through a violin-body resonance curve, with delayed vibrato and bow noise;
* **choir:** harmonics weighted by vowel formants, so the voices really say "ah" or "oo", plus breath;
* **bells, glass, mallets:** inharmonic partials with per-partial decay;
* **pluck / harp:** harmonics that decay faster the higher they are (a plucked string's darkening);
* **electric piano:** two-operator FM with a decaying index and a tine transient;
* **flute:** a near-sine with breath noise and slow vibrato;
* **brass:** a saw spectrum that brightens with loudness, as real brass does;
* **basses:** a pure sub, and a darkening saw for ostinatos.

Percussion: kick, snare, hats, shaker, toms, taiko, cinematic impacts and risers.

``vel`` (0-1) is how hard a note is played; most instruments get brighter as well as louder.
"""

from __future__ import annotations

import math

import numpy as np

from starbound_remastered.audio import dsp
from starbound_remastered.audio.dsp import F32, SR
from starbound_remastered.audio.sfx import impact, metal

# Formant centres (Hz) and relative levels for sung vowels.
VOWELS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "ah": ((800, 1.0, 80), (1150, 0.5, 90), (2900, 0.25, 120), (3900, 0.1, 130)),
    "oo": ((350, 1.0, 60), (600, 0.3, 80), (2400, 0.05, 100), (3300, 0.03, 120)),
    "oh": ((450, 1.0, 70), (800, 0.45, 80), (2830, 0.1, 100), (3800, 0.05, 120)),
}


def _harmonic_freqs(f: float, k: int) -> np.ndarray:
    return f * np.arange(1, k + 1)


def _formant_weights(f: float, k: int, vowel: str) -> np.ndarray:
    hf = _harmonic_freqs(f, k)
    w = np.zeros(k)
    for centre, level, width in VOWELS[vowel]:
        w += level * np.exp(-0.5 * ((hf - centre) / (width * 1.6)) ** 2)
    return w * (1.0 / np.arange(1, k + 1)) ** 0.3 + 0.002


def _body(f: float, k: int) -> np.ndarray:
    """Violin-family body resonances, as a gain per harmonic."""
    hf = _harmonic_freqs(f, k)
    lf = np.log2(np.maximum(hf, 20.0))
    g = 0.25 + np.exp(-0.5 * ((lf - math.log2(280)) / 0.35) ** 2) + 0.8 * np.exp(-0.5 * ((lf - math.log2(2800)) / 0.5) ** 2)
    g *= 1.0 / (1.0 + (hf / 6000.0) ** 3)
    return g


def _length(dur: float, release: float) -> int:
    return dsp.samples(dur + release)


# Sustained ---------------------------------------------------------------------------------------------
def pad(f: float, dur: float, vel: float, seed: int, bright: float = 0.4, attack: float = 1.5,
        release: float = 2.5) -> np.ndarray:
    n = _length(dur, release)
    r = dsp.rng(seed)
    k = 64
    amps = dsp.saw_amps(k) * np.exp(-np.arange(k) * (0.55 - 0.45 * bright))
    voices = []
    for cents in (-9.0, 0.0, 8.0):
        freq = dsp.vibrato(f * 2 ** (cents / 1200), n, 0.3 + r.uniform(0, 0.3), 3, seed=int(r.integers(1 << 30)),
                           drift_cents=3)
        voices.append(dsp.osc(amps, freq, n, r.uniform(0, 1)))
    env = dsp.adsr(n, min(attack, dur * 0.6), 0.5, 0.85, release) * (0.5 + 0.5 * vel)
    left = (voices[0] + 0.6 * voices[1]) * env
    right = (voices[2] + 0.6 * voices[1]) * env
    return np.stack([left, right]).astype(F32) * 0.18


def strings(f: float, dur: float, vel: float, seed: int, attack: float = 0.35, release: float = 0.9,
            players: int = 4) -> np.ndarray:
    n = _length(dur, release)
    r = dsp.rng(seed)
    k = 48
    out = np.zeros((2, n), dtype=F32)
    dark = dsp.saw_amps(k) * _body(f, k) * np.exp(-np.arange(k) * 0.12)
    bright = dsp.saw_amps(k) * _body(f, k)
    env = dsp.adsr(n, attack, 0.3, 0.8, release)
    for p in range(players):
        freq = dsp.vibrato(f * 2 ** (r.uniform(-7, 7) / 1200), n, r.uniform(4.6, 5.8), r.uniform(8, 14),
                           delay_s=0.25, seed=int(r.integers(1 << 30)), drift_cents=4)
        tone = dsp.morph(dark, bright, freq, n, np.clip(env * (0.4 + 0.6 * vel), 0, 1), r.uniform(0, 1))
        out += dsp.pan(tone * env, -0.7 + 1.4 * p / max(1, players - 1))
    bow = dsp.filt(dsp.noise(n, seed + 1), dsp.chain(dsp.bandpass(f * 6, 2.0), dsp.highpass(400)))
    out += dsp.widen(bow * env * 0.015 * vel, 7)
    return out * (0.10 * (0.4 + 0.6 * vel) / math.sqrt(players))


def spiccato(f: float, vel: float, seed: int) -> np.ndarray:
    """Short bouncing bow strokes: the ostinato of action music."""
    n = dsp.samples(0.32)
    k = 40
    r = dsp.rng(seed)
    out = np.zeros((2, n), dtype=F32)
    for p in range(3):
        amps = dsp.saw_amps(k) * _body(f, k) * np.exp(-np.arange(k) * (0.18 - 0.1 * vel))
        tone = dsp.osc(amps, f * 2 ** (r.uniform(-8, 8) / 1200), n, r.uniform(0, 1))
        out += dsp.pan(tone * dsp.decay(n, 0.22, 0.006), -0.5 + 0.5 * p)
    scrape = dsp.filt(dsp.noise(n, seed), dsp.bandpass(2500, 2)) * dsp.decay(n, 0.03, 0.002) * 0.3
    out += dsp.stereo(scrape)
    return out * 0.13 * (0.35 + 0.65 * vel)


def choir(f: float, dur: float, vel: float, seed: int, vowel: str = "ah", attack: float = 0.8,
          release: float = 1.6, singers: int = 4) -> np.ndarray:
    n = _length(dur, release)
    r = dsp.rng(seed)
    k = int(min(60, 9000 / f))
    amps = _formant_weights(f, k, vowel)
    out = np.zeros((2, n), dtype=F32)
    env = dsp.adsr(n, attack, 0.4, 0.85, release)
    for s in range(singers):
        freq = dsp.vibrato(f * 2 ** (r.uniform(-10, 10) / 1200), n, r.uniform(4.8, 5.6), r.uniform(12, 20),
                           delay_s=0.4, seed=int(r.integers(1 << 30)), drift_cents=6)
        out += dsp.pan(dsp.osc(amps, freq, n, r.uniform(0, 1)) * env, -0.8 + 1.6 * s / max(1, singers - 1))
    breath = dsp.noise(n, seed + 7)
    breath = dsp.filt(breath, lambda fr: sum(level * np.exp(-0.5 * ((fr - c) / (w * 2.5)) ** 2)
                                             for c, level, w in VOWELS[vowel]))
    out += dsp.widen(breath * env * 0.08, 11)
    return out * (0.09 * (0.4 + 0.6 * vel) / math.sqrt(singers))


def brass(f: float, dur: float, vel: float, seed: int, attack: float = 0.12, release: float = 0.35,
          players: int = 3) -> np.ndarray:
    n = _length(dur, release)
    r = dsp.rng(seed)
    k = 40
    out = np.zeros((2, n), dtype=F32)
    env = dsp.adsr(n, attack, 0.25, 0.75, release) * (0.3 + 0.7 * vel)
    dark = dsp.saw_amps(k) * np.exp(-np.arange(k) * 0.6)
    bright = dsp.saw_amps(k) * np.exp(-np.arange(k) * 0.06)
    for p in range(players):
        freq = dsp.vibrato(f * 2 ** (r.uniform(-6, 6) / 1200), n, 5.0, 9, delay_s=0.35, seed=int(r.integers(1 << 30)))
        tone = dsp.morph(dark, bright, freq, n, np.clip(env, 0, 1) ** 1.6, r.uniform(0, 1))
        out += dsp.pan(tone * env, -0.5 + 1.0 * p / max(1, players - 1))
    return out * (0.12 / math.sqrt(players))


def flute(f: float, dur: float, vel: float, seed: int, release: float = 0.4) -> np.ndarray:
    n = _length(dur, release)
    freq = dsp.vibrato(f, n, 4.8, 14, delay_s=0.3, seed=seed, drift_cents=3)
    tone = dsp.osc(np.array([1.0, 0.18, 0.08, 0.03]), freq, n)
    env = dsp.adsr(n, 0.12, 0.2, 0.85, release) * (0.4 + 0.6 * vel)
    breath = dsp.filt(dsp.noise(n, seed), dsp.chain(dsp.bandpass(f * 2, 2.5), dsp.highpass(500))) * 0.12
    chiff = dsp.filt(dsp.noise(n, seed + 1), dsp.bandpass(f * 3, 1.5)) * dsp.decay(n, 0.06, 0.004) * 0.25
    return ((tone + breath) * env + chiff * vel).astype(F32) * 0.22


def drone(f: float, dur: float, seed: int) -> np.ndarray:
    """A slowly beating low drone: root, fifth and octave, with an airy noise band around the octave."""
    n = dsp.samples(dur)
    r = dsp.rng(seed)
    tones = (dsp.sine(dsp.vibrato(f, n, 0.07, 4, seed=seed), n)
             + 0.45 * dsp.sine(f * 1.4983, n, r.uniform(0, 1))
             + 0.35 * dsp.sine(f * 2.003, n, r.uniform(0, 1))
             + 0.12 * dsp.sine(f * 3.01, n, r.uniform(0, 1)))
    air = dsp.filt(dsp.noise(n, seed + 3, "pink"), dsp.bandpass(f * 4, 1.0)) * 0.25
    swell = 0.7 + 0.3 * dsp.smooth_random(n, 0.15, seed + 5)
    return dsp.widen((tones * 0.22 + air) * swell, 19)


def sub(f: float, dur: float, vel: float, release: float = 0.4) -> np.ndarray:
    n = _length(dur, release)
    tone = dsp.sine(f, n) + 0.12 * dsp.sine(2 * f, n)
    return (tone * dsp.adsr(n, 0.04, 0.1, 0.9, release) * (0.5 + 0.5 * vel) * 0.45).astype(F32)


def saw_bass(f: float, dur: float, vel: float, seed: int) -> np.ndarray:
    """An ostinato bass: a saw that darkens as it sounds, over a clean sub."""
    n = _length(dur, 0.08)
    k = 48
    t = dsp.times(n)
    bright = (np.exp(-t / (0.06 + 0.1 * vel)) * (0.5 + 0.5 * vel)).astype(F32)
    tone = dsp.morph(dsp.saw_amps(k) * np.exp(-np.arange(k) * 0.9), dsp.saw_amps(k) * np.exp(-np.arange(k) * 0.08),
                     f, n, bright)
    env = dsp.adsr(n, 0.004, 0.05, 0.8, 0.06)
    return dsp.saturate((tone * 0.6 + dsp.sine(f, n) * 0.7) * env, 1.5) * (0.28 * (0.6 + 0.4 * vel))


# Struck and plucked ----------------------------------------------------------------------------------------
def pluck(f: float, vel: float, seed: int, t60: float = 1.2, bright: float = 0.6) -> np.ndarray:
    """A plucked string (harp, synth pluck): harmonic k rings for t60 / (1 + k / brightness), so the tone
    darkens as it fades. Rendered as evolving wavetable snapshots."""
    k = int(min(40, 0.45 * SR / f))
    ks = np.arange(1, k + 1)
    pos = 0.13  # pluck position along the string sets the comb in the spectrum
    amps = np.abs(np.sin(math.pi * ks * pos)) / ks ** (1.1 - 0.3 * vel)
    t60s = t60 / (1 + ks / (3 + 8 * bright))
    at = [0.0, 0.03, 0.1, 0.25, 0.5, 1.0, t60 * 1.1]
    spectra = [amps * np.exp(-6.9078 * a / t60s) for a in at]
    n = dsp.samples(t60 * 1.1)
    x = dsp.evolve(spectra, at, f, n, dsp.rng(seed).uniform(0, 1))
    x[:dsp.samples(0.002)] *= np.linspace(0, 1, dsp.samples(0.002), dtype=F32)
    x *= dsp.fade(np.ones(n, F32), 0, 0.05)
    return x * (0.2 * (0.4 + 0.6 * vel))


def epiano(f: float, dur: float, vel: float, seed: int) -> np.ndarray:
    """Two-operator FM electric piano: the bell-like attack fades into a warm sine."""
    t60 = 3.5 * (220 / f) ** 0.35
    n = dsp.samples(min(dur, t60) + 0.4)
    t = dsp.times(n)
    index = (0.6 + 2.2 * vel) * np.exp(-t / 0.35) + 0.25
    mod = np.sin(2 * math.pi * f * t) * index
    carrier = np.sin(2 * math.pi * f * t + mod)
    tine = np.sin(2 * math.pi * f * 7.03 * t) * np.exp(-t / 0.02) * 0.15 * vel
    env = dsp.decay(n, t60, 0.002) * dsp.adsr(n, 0.001, 0, 1, 0.3)
    return dsp.pan(((carrier + tine) * env).astype(F32) * 0.2 * (0.4 + 0.6 * vel), 0)


def bells(f: float, vel: float, seed: int, t60: float = 3.0) -> np.ndarray:
    """Celesta / glockenspiel: stretched partials, the upper ones short."""
    ratios = (1.0, 2.76, 5.40, 8.93)
    amps = (1.0, 0.35 * vel + 0.1, 0.18 * vel, 0.08 * vel)
    n = dsp.samples(t60 * 1.1)
    x = dsp.partials([f * m for m in ratios], amps, [t60, t60 * 0.3, t60 * 0.12, t60 * 0.06], n, seed, 0.001)
    return x * 0.18 * (0.4 + 0.6 * vel)


def glass_pad(f: float, dur: float, vel: float, seed: int) -> np.ndarray:
    """A bowed-glass lead: sines with a soft bloom and slow shimmer."""
    n = _length(dur, 1.5)
    env = dsp.adsr(n, 0.25, 0.3, 0.8, 1.5) * (0.4 + 0.6 * vel)
    tone = (dsp.sine(dsp.vibrato(f, n, 0.6, 5, seed=seed), n) + 0.3 * dsp.sine(f * 2.0, n)
            + 0.12 * dsp.sine(f * 3.0, n) + 0.06 * dsp.sine(f * 4.17, n))
    return dsp.widen(tone * env * 0.16, 9)


def mallet(f: float, vel: float, seed: int, kind: str = "marimba") -> np.ndarray:
    ratios, t60 = ((1.0, 3.93, 9.24), 0.9) if kind == "marimba" else ((1.0, 5.4, 11.3), 1.6)  # else: kalimba
    amps = (1.0, 0.25 * vel + 0.05, 0.08 * vel)
    n = dsp.samples(t60 * 1.1)
    x = dsp.partials([f * m for m in ratios], amps, [t60 * (220 / f) ** 0.3, t60 * 0.15, t60 * 0.05], n, seed)
    knock = dsp.filt(dsp.noise(dsp.samples(0.01), seed), dsp.bandpass(f * 2, 2)) * dsp.decay(dsp.samples(0.01), 0.008)
    x[:len(knock)] += knock * 0.3 * vel
    return x * 0.22 * (0.4 + 0.6 * vel)


# Percussion ---------------------------------------------------------------------------------------------
def kick(vel: float, seed: int, tight: bool = False) -> np.ndarray:
    x = impact(140 if tight else 120, 42, 0.45, 0.18 if tight else 0.3, 0.4, seed, 1.0)
    return dsp.saturate(x * (0.6 + 0.4 * vel), 1.4) * 0.55


def snare(vel: float, seed: int) -> np.ndarray:
    n = dsp.samples(0.35)
    body = impact(210, 160, 0.35, 0.08, 0.0, seed) * 0.5
    wires = dsp.filt(dsp.noise(n, seed + 1), dsp.chain(dsp.highpass(1500), dsp.lowpass(9000))) * dsp.decay(n, 0.2)
    return dsp.widen((body + wires * 0.6) * (0.4 + 0.6 * vel), 5) * 0.32


def clap(vel: float, seed: int) -> np.ndarray:
    n = dsp.samples(0.3)
    burst = np.zeros(n, dtype=F32)
    for i, d in enumerate((0.0, 0.009, 0.018, 0.03)):
        k = dsp.samples(0.02 if i < 3 else 0.25)
        s = dsp.filt(dsp.noise(k, seed + i), dsp.bandpass(1400, 1.6)) * dsp.decay(k, 0.012 if i < 3 else 0.15)
        burst[dsp.samples(d):dsp.samples(d) + k] += s[:n - dsp.samples(d)]
    return dsp.widen(burst * (0.4 + 0.6 * vel) * 0.28, 9)


def hat(vel: float, seed: int, open_: bool = False) -> np.ndarray:
    n = dsp.samples(0.45 if open_ else 0.08)
    metal = sum(np.sign(dsp.sine(f, n)) for f in (317, 421, 563, 797, 1011, 1327))
    x = dsp.filt(metal * 0.15 + dsp.noise(n, seed) * 0.6, dsp.chain(dsp.highpass(7000, 2), dsp.lowpass(15000)))
    return (x * dsp.decay(n, 0.35 if open_ else 0.045, 0.0005) * (0.3 + 0.7 * vel) * 0.16).astype(F32)


def shaker(vel: float, seed: int) -> np.ndarray:
    n = dsp.samples(0.09)
    x = dsp.filt(dsp.noise(n, seed), dsp.bandpass(6500, 1.2))
    env = dsp.env_points(n, [(0, 0), (0.025, 1), (0.09, 0)], 1.8)
    return (x * env * (0.3 + 0.7 * vel) * 0.07).astype(F32)


def tom(f: float, vel: float, seed: int) -> np.ndarray:
    x = impact(f * 1.5, f, 0.7, 0.45, 0.3, seed, 1.0)
    skin = dsp.filt(dsp.noise(len(x), seed + 1), dsp.bandpass(f * 4, 2)) * dsp.decay(len(x), 0.08)
    return (x + skin * 0.3) * (0.4 + 0.6 * vel) * 0.4


def taiko(vel: float, seed: int, f: float = 62.0) -> np.ndarray:
    x = impact(f * 1.6, f, 1.4, 0.9, 0.5, seed, 1.2)
    skin = dsp.filt(dsp.noise(len(x), seed + 1), dsp.chain(dsp.bandpass(500, 2.5))) * dsp.decay(len(x), 0.12)
    return dsp.widen(dsp.saturate((x + skin * 0.4) * (0.4 + 0.6 * vel), 1.3) * 0.6, 4)


def boom(seed: int) -> np.ndarray:
    """A cinematic impact: sub drop, a body of noise and a metallic ring."""
    n = dsp.samples(4.0)
    low = impact(65, 24, 4.0, 2.6, 0.7, seed, 1.0)
    body = dsp.filt(dsp.noise(n, seed + 1, "pink"), dsp.lowpass(900)) * dsp.decay(n, 0.7, 0.002) * 0.5
    ring = metal(82, 4.0, 2.5, seed + 2, 0.5) * 0.12
    return dsp.widen(dsp.saturate(low + body + ring, 1.5) * 0.7, 13)


def riser(dur: float, seed: int) -> np.ndarray:
    """Noise sweeping up into the next section, with a rising tone underneath."""
    n = dsp.samples(dur)
    x = dsp.stft_filter(dsp.noise(n, seed, "pink"), dsp.moving_band(lambda t: 250 * np.exp(t / dur * 3.6), 1.4))
    tone = dsp.sine(dsp.sweep(110, 880, n, 0.6), n) * 0.15
    env = dsp.env_points(n, [(0, 0), (dur * 0.85, 1), (dur, 0.6)], 2.0)
    return dsp.widen((x * 0.35 + tone) * env, 15)


def shimmer(dur: float, seed: int, base: float, scale: list[int], density: float = 3.0) -> np.ndarray:
    """Tiny high sine grains on the scale tones, scattered in time and space: starlight."""
    n = dsp.samples(dur)
    r = dsp.rng(seed)
    out = np.zeros((2, n), dtype=F32)
    for _ in range(int(dur * density)):
        midi = base + scale[int(r.integers(len(scale)))] + 12 * int(r.integers(0, 2))
        f = dsp.midi_hz(midi)
        k = dsp.samples(r.uniform(0.3, 1.2))
        g = dsp.sine(f, k) * dsp.env_points(k, [(0, 0), (k / SR * 0.3, 1), (k / SR, 0)], 2.0)
        dsp.place(out, dsp.pan(g * r.uniform(0.02, 0.06), r.uniform(-0.9, 0.9)), int(r.integers(n)), wrap=True)
    return out


def wash(dur: float, seed: int, centre: float = 900.0) -> np.ndarray:
    """A slowly moving band of filtered noise: solar wind, distant gas."""
    n = dsp.samples(dur)
    move = dsp.smooth_random(n, 0.08, seed, circular=True)
    level = dsp.smooth_random(n, 0.12, seed + 1, circular=True)
    x = dsp.stft_filter(dsp.noise(n, seed + 2, "pink"),
                        dsp.moving_band(lambda t: centre * 2 ** (np.interp(t * SR, np.arange(n), move) * 2 - 1), 1.2),
                        circular=True)
    return dsp.widen(x * (0.3 + 0.7 * level) * 0.06, 23, circular=True)
