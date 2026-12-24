"""Signal processing for the procedural audio (numpy, 44.1 kHz stereo, float32).

Everything the sound designs (``audio/sfx.py``) and the composer (``audio/composer.py``) are built from:

* **Oscillators:** band-limited wavetables built per note from a harmonic spectrum (so a saw at 3 kHz
  has no aliasing), sines with sweeps and vibrato, and white, pink and brown noise.
* **Filters:** zero-phase spectral filters (one FFT over the whole sound) with smooth Butterworth-like,
  band-pass, peak and shelf responses, and a time-varying filter on a short-time Fourier transform for
  sweeps, gusts and roars.
* **Space:** a synthetic stereo reverb impulse (decorrelated noise whose decay time falls with frequency,
  plus early reflections) applied by FFT convolution, ping-pong delays, equal-power panning.
* **Loops:** every operation has a circular form, so ambient loops and music tracks are rendered as
  exact cycles: a note or reverb tail that runs past the end continues at the start, and nothing clicks.

Rendering is deterministic: all randomness comes from seeded generators.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR = 44100
F32 = np.float32
TABLE = 8192  # wavetable length (a power of two: lookups mask the index)

Response = Callable[[np.ndarray], np.ndarray]


# Basics -------------------------------------------------------------------------------------------------
def samples(seconds: float) -> int:
    return max(1, int(round(seconds * SR)))


def times(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.float64) / SR


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed & 0xFFFFFFFF)


def midi_hz(midi: float) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def db(gain_db: float) -> float:
    return 10.0 ** (gain_db / 20.0)


@functools.lru_cache(maxsize=256)
def fast_len(n: int) -> int:
    """The smallest 2^a 3^b 5^c at least ``n`` (a fast FFT size)."""
    best = 1 << max(0, (n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            p = p35
            while p < n:
                p *= 2
            best = min(best, p)
            p35 *= 3
        p5 *= 5
    return best


def stereo(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 2 else np.stack([x, x])


def pan(x: np.ndarray, position: float) -> np.ndarray:
    """Equal-power pan of a mono signal: -1 left, 0 centre, +1 right."""
    angle = (max(-1.0, min(1.0, position)) + 1.0) * math.pi / 4.0
    return np.stack([x * math.cos(angle), x * math.sin(angle)]).astype(F32)


def place(bus: np.ndarray, signal: np.ndarray, start: int, wrap: bool = True) -> None:
    """Mix ``signal`` (mono or stereo) into the stereo ``bus`` at sample ``start``; with ``wrap`` whatever
    runs past the end continues at the start (loops), otherwise it is dropped."""
    signal = stereo(signal)
    size = bus.shape[1]
    n = signal.shape[1]
    pos = start % size if wrap else start
    i = 0
    while i < n and 0 <= pos < size:
        take = min(size - pos, n - i)
        bus[:, pos:pos + take] += signal[:, i:i + take]
        i += take
        if not wrap:
            break
        pos = 0


# Envelopes ----------------------------------------------------------------------------------------------
def env_points(n: int, points: Sequence[tuple[float, float]], curve: float = 1.0) -> np.ndarray:
    """Piecewise-linear envelope through (seconds, level) points; ``curve`` > 1 bends it exponentially."""
    xs = [p[0] * SR for p in points]
    ys = [p[1] for p in points]
    e = np.interp(np.arange(n), xs, ys).astype(F32)
    return e ** curve if curve != 1.0 else e


def adsr(n: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    """Attack, decay to ``sustain``, hold, then release to zero at the end of the ``n`` samples."""
    total = n / SR
    release = min(release, total * 0.9)
    hold_end = max(attack + decay, total - release)
    return env_points(n, [(0, 0), (attack, 1), (attack + decay, sustain), (hold_end, sustain), (total, 0)])


def decay(n: int, t60: float, attack: float = 0.002) -> np.ndarray:
    """Exponential decay reaching -60 dB after ``t60`` seconds, after a short linear attack."""
    t = times(n)
    e = np.exp(-6.9078 * t / max(t60, 1e-4))
    a = max(1, int(attack * SR))
    e[:a] *= np.linspace(0.0, 1.0, a, endpoint=False)
    return e.astype(F32)


def fade(x: np.ndarray, fade_in: float = 0.0, fade_out: float = 0.0) -> np.ndarray:
    n = x.shape[-1]
    x = x.copy()
    if fade_in > 0:
        k = min(n, samples(fade_in))
        x[..., :k] *= np.linspace(0, 1, k, dtype=F32)
    if fade_out > 0:
        k = min(n, samples(fade_out))
        x[..., n - k:] *= np.linspace(1, 0, k, dtype=F32)
    return x


# Oscillators --------------------------------------------------------------------------------------------
def phase(freq: float | np.ndarray, n: int, phase0: float = 0.0) -> np.ndarray:
    """Phase in cycles for a fixed or per-sample frequency (Hz)."""
    if np.isscalar(freq):
        return phase0 + np.arange(n, dtype=np.float64) * (float(freq) / SR)
    f = np.asarray(freq, dtype=np.float64)
    ph = np.empty(n, dtype=np.float64)
    ph[0] = 0.0
    np.cumsum(f[:-1] / SR, out=ph[1:])
    return ph + phase0


def sweep(f0: float, f1: float, n: int, shape: float = 1.0) -> np.ndarray:
    """Exponential frequency glide from ``f0`` to ``f1`` (``shape`` > 1: faster at the start)."""
    u = np.linspace(0.0, 1.0, n) ** (1.0 / shape)
    return f0 * (f1 / f0) ** u


def vibrato(f0: float | np.ndarray, n: int, rate: float, depth_cents: float, delay_s: float = 0.0,
            seed: int = 0, drift_cents: float = 0.0) -> np.ndarray:
    """Per-sample frequency with vibrato (fading in after ``delay_s``) and slow random drift."""
    t = times(n)
    r = rng(seed)
    depth = depth_cents / 1200.0 * math.log(2)
    v = np.sin(2 * math.pi * rate * t + r.uniform(0, 6.283)) * depth
    if delay_s > 0:
        v *= np.clip((t - delay_s) / max(delay_s, 0.05), 0, 1)
    if drift_cents:
        knots = max(4, int(n / SR * 2) + 2)
        v += np.interp(t, np.linspace(0, n / SR, knots), r.uniform(-1, 1, knots)) * drift_cents / 1200 * math.log(2)
    return np.asarray(f0) * (1.0 + v)  # linear around f0: whole LFO cycles keep the mean pitch exact


def sine(freq: float | np.ndarray, n: int, phase0: float = 0.0) -> np.ndarray:
    return np.sin(2 * math.pi * phase(freq, n, phase0)).astype(F32)


def saw_amps(k: int) -> np.ndarray:
    return 1.0 / np.arange(1, k + 1)


def square_amps(k: int) -> np.ndarray:
    a = 1.0 / np.arange(1, k + 1)
    a[1::2] = 0.0
    return a


def triangle_amps(k: int) -> np.ndarray:
    idx = np.arange(1, k + 1)
    a = 1.0 / idx ** 2
    a[1::2] = 0.0
    a[2::4] *= -1
    return a


def table(amps: np.ndarray, fmax: float, ceiling: float = 0.45 * SR) -> np.ndarray:
    """One band-limited cycle: harmonics above ``ceiling`` (at the highest frequency played) are left out."""
    k = int(min(len(amps), ceiling / max(fmax, 1.0), TABLE // 2 - 1))
    spec = np.zeros(TABLE // 2 + 1, dtype=np.complex128)
    if k >= 1:
        spec[1:k + 1] = -1j * np.asarray(amps[:k]) * (TABLE / 2)
    return np.fft.irfft(spec, TABLE).astype(F32)


def lookup(tab: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """Nearest-sample table lookup (the table is long enough that the error is below -70 dB)."""
    idx = (ph * TABLE).astype(np.int64)
    idx &= TABLE - 1
    return tab[idx]


def osc(amps: np.ndarray, freq: float | np.ndarray, n: int, phase0: float = 0.0,
        ceiling: float = 0.45 * SR) -> np.ndarray:
    """A band-limited oscillator with the harmonic amplitudes ``amps`` (index 0 = fundamental)."""
    fmax = float(np.max(freq))
    return lookup(table(amps, fmax, ceiling), phase(freq, n, phase0))


def morph(dark: np.ndarray, bright: np.ndarray, freq: float | np.ndarray, n: int, brightness: np.ndarray,
          phase0: float = 0.0) -> np.ndarray:
    """Crossfade between two harmonic spectra by a per-sample ``brightness`` (0-1): a filter sweep without
    a filter, so it has no cost and no resonance artefacts."""
    fmax = float(np.max(freq))
    ph = phase(freq, n, phase0)
    a = lookup(table(dark, fmax), ph)
    b = lookup(table(bright, fmax), ph)
    return a + (b - a) * brightness


def evolve(spectra: Sequence[np.ndarray], at: Sequence[float], freq: float, n: int, phase0: float = 0.0
           ) -> np.ndarray:
    """A sound whose harmonic spectrum changes over time: ``spectra[i]`` (harmonic amplitudes) is reached at
    ``at[i]`` seconds, with linear crossfades between snapshots. Cheap per-harmonic envelopes."""
    ph = phase(freq, n, phase0)
    out = np.zeros(n, dtype=F32)
    t = np.arange(n, dtype=F32) / SR
    for i, amps in enumerate(spectra):
        left = at[i - 1] if i > 0 else -1.0
        right = at[i + 1] if i + 1 < len(at) else 1e9
        w = np.interp(t, [left, at[i], right], [0.0 if i > 0 else 1.0, 1.0, 0.0 if i + 1 < len(at) else 1.0])
        lo, hi = int(max(0, left) * SR), min(n, int(right * SR) + 1)
        if lo >= hi:
            continue
        out[lo:hi] += lookup(table(amps, freq), ph[lo:hi]) * w[lo:hi].astype(F32)
    return out


def partials(freqs: Sequence[float], amps: Sequence[float], t60s: Sequence[float], n: int,
             seed: int = 0, attack: float = 0.001) -> np.ndarray:
    """A sum of sine partials, each with its own decay: bells, glass, metal, plucked strings."""
    r = rng(seed)
    out = np.zeros(n, dtype=F32)
    for f, a, t60 in zip(freqs, amps, t60s):
        if f >= 0.45 * SR or a == 0:
            continue
        k = min(n, samples(t60 * 1.2))
        out[:k] += a * sine(f, k, r.uniform(0, 1)) * decay(k, t60, attack)
    return out


def noise(n: int, seed: int = 0, color: str = "white") -> np.ndarray:
    """Unit-RMS noise. Coloured noise is shaped in one FFT, so it is also seamless when looped."""
    r = rng(seed)
    w = r.standard_normal(n).astype(F32)
    if color == "white":
        return w
    spec = np.fft.rfft(w)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1] if n > 1 else 1.0
    spec *= (1.0 / np.sqrt(f)) if color == "pink" else (1.0 / f)
    x = np.fft.irfft(spec, n).astype(F32)
    return x / (np.sqrt(np.mean(x * x)) + 1e-12)


def lfo(n: int, rate: float, shape: str = "sine", phase0: float = 0.0) -> np.ndarray:
    ph = (times(n) * rate + phase0) % 1.0
    if shape == "sine":
        return (0.5 + 0.5 * np.sin(2 * math.pi * ph)).astype(F32)
    if shape == "tri":
        return (1 - np.abs(2 * ph - 1)).astype(F32)
    return (ph < 0.5).astype(F32)


def smooth_random(n: int, rate: float, seed: int, circular: bool = False) -> np.ndarray:
    """A random curve in [0, 1] with about ``rate`` changes per second (cosine-smoothed)."""
    r = rng(seed)
    knots = max(2, int(n / SR * rate) + 1)
    vals = r.uniform(0, 1, knots + 1)
    if circular:
        vals[-1] = vals[0]
    pos = np.linspace(0, knots, n, endpoint=circular is False)
    i = np.minimum(pos.astype(np.int64), knots - 1)
    u = pos - i
    u = 0.5 - 0.5 * np.cos(math.pi * u)
    return (vals[i] * (1 - u) + vals[i + 1] * u).astype(F32)


# Filters ------------------------------------------------------------------------------------------------
def lowpass(fc: float, order: float = 2.0) -> Response:
    return lambda f: 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order))


def highpass(fc: float, order: float = 2.0) -> Response:
    return lambda f: 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-3)) ** (2 * order))


def bandpass(fc: float, octaves: float = 1.0) -> Response:
    """A smooth band around ``fc``, ``octaves`` wide at about -9 dB."""
    sigma = octaves / 2.0
    return lambda f: np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / fc) / sigma) ** 2)


def peak(fc: float, gain_db: float, octaves: float = 1.0) -> Response:
    band = bandpass(fc, octaves)
    g = db(gain_db) - 1.0
    return lambda f: 1.0 + g * band(f)


def shelf(fc: float, gain_db: float, high: bool = True) -> Response:
    g = db(gain_db)
    return lambda f: 1.0 + (g - 1.0) / (1.0 + (fc / np.maximum(f, 1e-3)) ** (2 if high else -2))


def chain(*responses: Response) -> Response:
    def combined(f: np.ndarray) -> np.ndarray:
        out = np.ones_like(f)
        for r in responses:
            out = out * r(f)
        return out
    return combined


def filt(x: np.ndarray, response: Response, circular: bool = False, guard: int = 32768) -> np.ndarray:
    """Zero-phase filter of a mono or stereo signal by a magnitude response (one FFT). ``circular`` treats
    the signal as a loop: it is wrapped by ``guard`` samples on each side (longer than any of our filters'
    impulse responses) so the FFT can use a fast size."""
    n = x.shape[-1]
    x = x.astype(F32, copy=False)
    if circular:
        if fast_len(n) == n:
            src, offset, size = x, 0, n
        else:
            g = min(guard, n)
            reps = int(math.ceil(guard / n)) if n < guard else 1
            wrapped = np.concatenate([x] * (2 * reps + 1), axis=-1) if reps > 1 else \
                np.concatenate([x[..., n - g:], x, x[..., :g]], axis=-1)
            offset = reps * n if reps > 1 else g
            src, size = wrapped, fast_len(wrapped.shape[-1])
    else:
        src, offset, size = x, 0, fast_len(n + 8192)
    spec = np.fft.rfft(src, size, axis=-1)
    spec *= response(np.fft.rfftfreq(size, 1 / SR)).astype(F32)
    return np.fft.irfft(spec, size, axis=-1)[..., offset:offset + n].astype(F32)


def stft_filter(x: np.ndarray, gains: Callable[[np.ndarray, np.ndarray], np.ndarray], circular: bool = False,
                nfft: int = 2048, hop: int = 512) -> np.ndarray:
    """Time-varying filter of a mono signal: ``gains(t, f)`` gives a (frames x bins) magnitude for frame
    times ``t`` (seconds) and bin frequencies ``f`` (Hz). Square-root Hann windows, 75 % overlap."""
    n = len(x)
    x = x.astype(F32)
    if circular:
        reps = int(math.ceil(nfft / n))
        ext = np.tile(x, 2 * reps + 1)
        pad = reps * n
    else:
        ext = np.concatenate([np.zeros(nfft, F32), x, np.zeros(nfft, F32)])
        pad = nfft
    win = np.sqrt(0.5 - 0.5 * np.cos(2 * math.pi * np.arange(nfft) / nfft)).astype(F32)
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    first = max(0, (pad - nfft) // hop * hop)
    last = pad + n
    starts = np.arange(first, min(last, len(ext) - nfft + 1), hop)
    out = np.zeros(len(ext), dtype=F32)
    view = sliding_window_view(ext, nfft)
    per = nfft // hop
    chunk = per * 64
    for a in range(0, len(starts), chunk):
        idx = starts[a:a + chunk]
        frames = view[idx] * win
        spec = np.fft.rfft(frames, axis=1)
        t = ((idx + nfft / 2 - pad) % n if circular else (idx + nfft / 2 - pad)) / SR
        spec *= gains(np.maximum(t, 0.0), freqs).astype(F32)
        y = np.fft.irfft(spec, nfft, axis=1).astype(F32) * win
        for r in range(min(per, len(idx))):
            flat = y[r::per].reshape(-1)
            s = idx[r]
            out[s:s + flat.size] += flat[:len(out) - s]
    return (out[pad:pad + n] * (2.0 * hop / nfft)).astype(F32)


def moving_band(center: Callable[[np.ndarray], np.ndarray], octaves: float = 1.0, floor: float = 0.0
                ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """STFT gains for a band-pass whose centre (Hz) follows ``center(t)``."""
    sigma = octaves / 2.0

    def gains(t: np.ndarray, f: np.ndarray) -> np.ndarray:
        c = center(t)[:, None]
        g = np.exp(-0.5 * (np.log2(np.maximum(f[None, :], 1.0) / c) / sigma) ** 2)
        return floor + (1 - floor) * g
    return gains


def moving_lowpass(cutoff: Callable[[np.ndarray], np.ndarray], order: float = 2.0
                   ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    def gains(t: np.ndarray, f: np.ndarray) -> np.ndarray:
        c = cutoff(t)[:, None]
        return 1.0 / np.sqrt(1.0 + (f[None, :] / c) ** (2 * order))
    return gains


# Dynamics and colour ------------------------------------------------------------------------------------
def saturate(x: np.ndarray, drive: float = 2.0) -> np.ndarray:
    return (np.tanh(x * drive) / math.tanh(drive)).astype(F32)


def normalize(x: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    p = float(np.max(np.abs(x))) if x.size else 0.0
    return (x * (db(peak_db) / p)).astype(F32) if p > 1e-9 else x.astype(F32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def limit(x: np.ndarray, ceiling_db: float = -0.8, knee: float = 0.7) -> np.ndarray:
    """Soft limiter: linear below ``knee`` of the ceiling, then a tanh shoulder up to the ceiling."""
    c = db(ceiling_db)
    k = c * knee
    a = np.abs(x)
    over = a > k
    out = x.copy()
    out[over] = np.sign(x[over]) * (k + (c - k) * np.tanh((a[over] - k) / (c - k)))
    return out.astype(F32)


def gate_curve(n: int, beat: float, pattern: Sequence[float], depth: float = 0.6, release: float = 0.25
               ) -> np.ndarray:
    """A side-chain style pump: the level dips at each beat of ``pattern`` (positions in beats within a bar)
    and recovers over ``release`` beats."""
    bar = 4 * beat
    t = times(n) % bar
    g = np.ones(n, dtype=F32)
    for p in pattern:
        dt = (t - p * beat) % bar
        g = np.minimum(g, (1 - depth + depth * np.clip(dt / (release * beat), 0, 1) ** 0.6).astype(F32))
    return g


# Space --------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=16)
def reverb_ir(seconds: float, rt_low: float, rt_high: float, predelay: float = 0.015, seed: int = 7,
              early: int = 12, room: float = 0.04, brightness: float = 9000.0) -> np.ndarray:
    """A stereo impulse response: early reflections within ``room`` seconds, then a diffuse tail of
    decorrelated noise whose RT60 falls from ``rt_low`` (bass) to ``rt_high`` (treble)."""
    n = samples(seconds)
    t = times(n)
    out = np.zeros((2, n), dtype=F32)
    centres = (90.0, 300.0, 900.0, 2500.0, 6000.0, 13000.0)
    r = rng(seed)
    for ch in range(2):
        w = r.standard_normal(n)
        spec = np.fft.rfft(w)
        f = np.fft.rfftfreq(n, 1 / SR)
        lf = np.log2(np.maximum(f, 20.0))
        weights = np.stack([np.exp(-0.5 * ((lf - math.log2(c)) / 0.8) ** 2) for c in centres])
        weights /= weights.sum(axis=0, keepdims=True)
        tail = np.zeros(n)
        for i, c in enumerate(centres):
            u = i / (len(centres) - 1)
            rt = rt_low * (rt_high / rt_low) ** u
            tail += np.fft.irfft(spec * weights[i], n) * np.exp(-6.9078 * t / rt)
        tail *= np.clip((t - predelay) / 0.03, 0, 1) ** 2  # the diffuse field builds up after the pre-delay
        er = np.zeros(n)
        for _ in range(early):
            d = predelay * 0.5 + r.uniform(0.002, room)
            k = int(d * SR)
            if k < n:
                er[k] += r.uniform(0.25, 0.9) * (1 if r.random() < 0.5 else -1) * math.exp(-d / room)
        ir = tail / (np.sqrt(np.sum(tail ** 2)) + 1e-12) + er * 0.35
        out[ch] = ir
    out = filt(out, lowpass(brightness, 1.5))
    return out / np.sqrt(np.mean(np.sum(out.astype(np.float64) ** 2, axis=1)))


ROOMS: dict[str, tuple] = {
    # name: reverb_ir arguments
    "cockpit": (0.45, 0.32, 0.18, 0.004, 11, 10, 0.012, 7000.0),
    "hangar": (3.2, 2.6, 1.3, 0.02, 12, 14, 0.06, 8000.0),
    "space": (5.0, 4.2, 2.6, 0.03, 13, 8, 0.08, 11000.0),  # the cinematic "space" of the music and big events
    "outdoor": (1.6, 1.0, 0.45, 0.012, 14, 6, 0.05, 6500.0),
    "hall": (3.6, 3.0, 1.8, 0.025, 15, 12, 0.05, 9500.0),
    "plate": (2.2, 1.9, 1.5, 0.008, 16, 4, 0.01, 12000.0),
    "helmet": (0.18, 0.09, 0.05, 0.001, 17, 6, 0.003, 5500.0),  # inside a space helmet: tiny, close, dull
}


def room(name: str) -> np.ndarray:
    return reverb_ir(*ROOMS[name])


def convolve(x: np.ndarray, ir: np.ndarray, circular: bool = False) -> np.ndarray:
    """FFT convolution of a mono or stereo signal with a stereo impulse response. ``circular`` folds the
    tail back onto the start (loops); otherwise the result is longer by the impulse length."""
    x2 = stereo(x).astype(F32)
    n, m = x2.shape[1], ir.shape[1]
    size = fast_len(n + m)
    y = np.empty((2, n if circular else n + m - 1), dtype=F32)
    for ch in range(2):
        full = np.fft.irfft(np.fft.rfft(x2[ch], size) * np.fft.rfft(ir[ch].astype(F32), size), size)
        if circular:
            acc = full[:n].copy()
            pos = n
            while pos < n + m - 1:
                seg = full[pos:min(pos + n, n + m - 1)]
                acc[:len(seg)] += seg
                pos += n
            y[ch] = acc
        else:
            y[ch] = full[:n + m - 1]
    return y


def reverb(x: np.ndarray, room_name: str, wet: float, dry: float = 1.0, circular: bool = False,
           tail: bool = True) -> np.ndarray:
    """Dry plus ``wet`` reverb. One-shots grow by the reverb tail (cut where it falls below -60 dB)."""
    ir = room(room_name)
    wet_sig = convolve(x, ir, circular) * wet
    dry_sig = stereo(x)
    if circular:
        return (dry_sig * dry + wet_sig).astype(F32)
    out = wet_sig
    out[:, :dry_sig.shape[1]] += dry_sig * dry
    return trim(out) if tail else out[:, :dry_sig.shape[1]]


def delay(x: np.ndarray, seconds: float, feedback: float = 0.4, repeats: int = 6, pingpong: bool = True,
          damp: float = 4500.0, circular: bool = True) -> np.ndarray:
    """Echoes only (no dry signal): each repeat ``feedback`` quieter, alternating sides when ``pingpong``.
    The echoes are filtered once, darker than the source, rather than repeat by repeat."""
    x2 = stereo(x)
    n = x2.shape[1]
    d = samples(seconds)
    src = filt(x2.mean(axis=0) if pingpong else x2, lowpass(damp, 1.0), circular=circular)
    out = np.zeros((2, n if circular else n + d * repeats), dtype=F32)
    level = 1.0
    for i in range(1, repeats + 1):
        level *= feedback
        echo = pan(src * level, -0.8 if i % 2 else 0.8) if pingpong else src * level
        place(out, echo, d * i, wrap=circular)
    return out


def widen(x: np.ndarray, ms: float = 12.0, circular: bool = False) -> np.ndarray:
    """Mono to stereo by decorrelation: a short delay and a gentle comb on one side."""
    d = samples(ms / 1000.0)
    if circular:
        right = np.roll(x, d)
    else:
        right = np.concatenate([np.zeros(d, F32), x[:-d]]) if d < len(x) else x
    side = (right - x) * 0.35
    return np.stack([x - side, x + side]).astype(F32)


def trim(x: np.ndarray, floor_db: float = -60.0) -> np.ndarray:
    """Cut the silent end of a one-shot (with a 20 ms fade to the cut)."""
    level = np.max(np.abs(x), axis=0)
    above = np.nonzero(level > db(floor_db) * max(1e-9, float(level.max())))[0]
    end = int(above[-1]) + 1 if len(above) else 1
    return fade(x[:, :end], 0.0, min(0.02, end / SR / 2))


def seamless(x: np.ndarray, period: int, xfade: float = 0.05) -> np.ndarray:
    """Fold a signal longer than ``period`` into a loop of exactly ``period`` samples: what comes after the
    period is added back over the start, with an equal-power crossfade at the seam."""
    x2 = stereo(x)
    out = x2[:, :period].copy()
    extra = x2[:, period:]
    k = min(extra.shape[1], samples(xfade))
    if extra.shape[1] > k:
        place(out, extra[:, k:], k, wrap=True)
    if k:
        u = np.linspace(0, 1, k, dtype=F32)
        out[:, :k] = out[:, :k] * np.sin(u * math.pi / 2) + extra[:, :k] * np.cos(u * math.pi / 2)
    return out


def to_pcm16(x: np.ndarray) -> bytes:
    """Stereo float [-1, 1] to interleaved little-endian 16-bit samples, with TPDF dither."""
    x2 = stereo(x)
    r = rng(x2.shape[1])
    dither = (r.random(x2.shape, dtype=F32) - r.random(x2.shape, dtype=F32)) / 32768.0
    pcm = np.clip((x2 + dither) * 32767.0, -32768, 32767).astype("<i2")
    return pcm.T.tobytes()
