"""Voiced dialogue: neural text-to-speech (Piper) plus the processing that puts each voice in the world.

Lines come from ``content/story.py``. Each character has a speaker of the multi-speaker model
``en_US-libritts_r-medium`` (904 voices, trained on LibriTTS-R, CC BY 4.0) and an ``fx``:

* ``radio``: a ship-to-ship channel: 300 Hz-3.4 kHz, a little drive and static, squelch clicks either end;
* ``distress``: a failing beacon: narrower, crushed, with dropouts and heavy static;
* ``clean``: the narrator: warm, with a touch of hall;
* ``ai``: the station mind: ring-modulated shimmer and a metallic comb;
* ``alien``: slowed, three detuned copies and a long space reverb;
* ``chorus``: two voices at once, slowed and detuned, in a vast reverb.

Synthesis only runs in the render process (``audio/render.py``), never in the game loop. The model is
downloaded once (about 78 MB) into ``<data>/cache/voices``. Without the ``piper-tts`` package or the
model, voicing fails quietly and transmissions are subtitled only.
"""

from __future__ import annotations

import logging
import math
import urllib.request
import zlib
from pathlib import Path

import numpy as np

from starbound_remastered.audio import dsp
from starbound_remastered.audio.dsp import F32
from starbound_remastered.content.story import Character, character as character_of, lines_of

log = logging.getLogger(__name__)

VOICE_VERSION = 1
MODEL = "en_US-libritts_r-medium"
MODEL_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium/"
MODEL_FILES = (f"{MODEL}.onnx", f"{MODEL}.onnx.json", "MODEL_CARD")
MODEL_RATE = 22050

#: Where the Debian package ``starbound-horizons-remastered-voices`` installs the voice engine and model
#: (Piper is not in Debian, so the package carries its own copy, outside the system Python path).
SYSTEM_ENGINE = Path("/usr/lib/starbound-horizons-remastered/voices")
SYSTEM_MODEL = Path("/usr/share/starbound-horizons-remastered/voices")

_voice = None  # the loaded PiperVoice (render process only)


def _use_system_engine() -> None:
    import sys

    if SYSTEM_ENGINE.is_dir() and str(SYSTEM_ENGINE) not in sys.path:
        sys.path.append(str(SYSTEM_ENGINE))  # after site-packages: a pip-installed piper-tts wins


def parse(name: str) -> tuple[str, int]:
    """``voice:<script>:<line>`` -> (script id, line index)."""
    _, script, index = name.split(":")
    try:
        count = len(lines_of(script))
    except KeyError:
        count = 0
    if not 0 <= int(index) < count:
        raise KeyError(f"unknown voice line {name!r}")
    return script, int(index)


def cache_name(name: str) -> str:
    script, index = parse(name)
    line = lines_of(script)[index]
    character = character_of(line.speaker)
    key = zlib.crc32(repr((character, line.text)).encode())
    return f"voice-{script}-{index}-v{VOICE_VERSION}-{key:08x}.pcm"


def ensure_model(folder: Path) -> Path:
    """The model's path: the packaged copy if installed, else ``folder``, downloading it there first if needed
    (atomically, so a broken download never stays)."""
    if all((SYSTEM_MODEL / name).is_file() for name in MODEL_FILES[:2]):
        return SYSTEM_MODEL / MODEL_FILES[0]
    folder.mkdir(parents=True, exist_ok=True)
    for filename in MODEL_FILES:
        target = folder / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        log.warning("Downloading the voice model file %s (one time)", filename)
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(MODEL_URL + filename, timeout=60) as response, open(tmp, "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
        tmp.replace(target)
    return folder / MODEL_FILES[0]


def _load(folder: Path):  # type: ignore[no-untyped-def]
    global _voice
    if _voice is None:
        _use_system_engine()
        from piper_tts import PiperVoice  # optional dependency: ImportError means "no voices"

        _voice = PiperVoice.load(str(ensure_model(folder)))
    return _voice


def synthesize(text: str, speaker: int, rate: float, folder: Path) -> np.ndarray:
    """Raw speech, mono float32 at ``MODEL_RATE``."""
    _use_system_engine()
    from piper_tts import SynthesisConfig

    voice = _load(folder)
    config = SynthesisConfig(speaker_id=speaker, length_scale=rate, noise_scale=0.6, noise_w_scale=0.75)
    chunks = [c.audio_float_array for c in voice.synthesize(text, syn_config=config)]
    return np.concatenate(chunks).astype(F32) if chunks else np.zeros(1, F32)


# Processing ----------------------------------------------------------------------------------------------
def resample(x: np.ndarray, ratio: float) -> np.ndarray:
    """Band-limited resampling by ``ratio`` (output length = input length x ratio), via one FFT."""
    n = len(x)
    m = max(1, int(round(n * ratio)))
    spec = np.fft.rfft(x)
    out = np.zeros(m // 2 + 1, dtype=spec.dtype)
    k = min(len(spec), len(out))
    out[:k] = spec[:k]
    return (np.fft.irfft(out, m) * (m / n)).astype(F32)


def to_rate(x: np.ndarray) -> np.ndarray:
    return resample(x, dsp.SR / MODEL_RATE)


def _squelch(seed: int, length: float = 0.09) -> np.ndarray:
    n = dsp.samples(length)
    burst = dsp.filt(dsp.noise(n, seed), dsp.bandpass(2500, 2.0)) * dsp.decay(n, length * 0.6, 0.001) * 0.25
    click = np.zeros(n, F32)
    click[:dsp.samples(0.002)] = 0.6
    return burst + dsp.filt(click, dsp.highpass(800))


def radio(x: np.ndarray, seed: int, low: float = 320.0, high: float = 3400.0, drive: float = 2.2,
          static: float = 0.012) -> np.ndarray:
    x = dsp.filt(x, dsp.chain(dsp.highpass(low, 3), dsp.lowpass(high, 3), dsp.peak(1800, 4, 1.0)))
    x = dsp.saturate(x / (np.max(np.abs(x)) + 1e-9) * 0.9, drive)
    pad = dsp.samples(0.12)
    body = np.concatenate([np.zeros(pad, F32), x, np.zeros(pad, F32)])
    hiss = dsp.filt(dsp.noise(len(body), seed + 1), dsp.bandpass(2200, 2.5)) * static
    body = body + hiss * (0.6 + 0.4 * dsp.smooth_random(len(body), 3, seed + 2))
    start, end = _squelch(seed + 3), _squelch(seed + 4, 0.14)
    body[:len(start)] += start
    body[-len(end):] += end
    return body


def distress(x: np.ndarray, seed: int) -> np.ndarray:
    x = radio(x, seed, 450, 2800, 3.0, 0.05)
    r = dsp.rng(seed + 9)
    gate = np.ones(len(x), F32)
    t = 0.3
    while t < len(x) / dsp.SR - 0.2:  # dropouts: the beacon is failing
        t += r.uniform(0.5, 1.6)
        a, b = dsp.samples(t), dsp.samples(t + r.uniform(0.04, 0.14))
        gate[a:b] = 0.08
    gate = dsp.filt(gate, dsp.lowpass(80, 1))
    crushed = np.round(x * 24) / 24  # a few bits: digital breakup
    return (crushed * gate + dsp.filt(dsp.noise(len(x), seed), dsp.bandpass(1800, 3)) * 0.03).astype(F32)


def machine(x: np.ndarray, seed: int) -> np.ndarray:
    t = np.arange(len(x)) / dsp.SR
    ring = x * np.sin(2 * math.pi * 52 * t).astype(F32)
    out = x * 0.8 + ring * 0.28
    for ms, g in ((7.0, 0.35), (11.0, 0.25)):  # a metallic comb
        d = dsp.samples(ms / 1000)
        out[d:] += out[:-d] * g
    out = dsp.filt(out, dsp.chain(dsp.highpass(140, 2), dsp.lowpass(7500, 2), dsp.peak(2600, 3, 0.8)))
    return out


def detuned(x: np.ndarray, ratios: tuple[float, ...]) -> np.ndarray:
    copies = [resample(x, 1 / r) for r in ratios]
    n = max(len(c) for c in copies)
    out = np.zeros(n, F32)
    for c in copies:
        out[:len(c)] += c / len(copies)
    return out


def process(raw: np.ndarray, character: Character, seed: int, layer: np.ndarray | None = None) -> np.ndarray:
    """Raw speech at ``MODEL_RATE`` -> the finished stereo line at ``dsp.SR``."""
    x = to_rate(raw)
    fx = character.fx
    if fx == "radio":
        out = dsp.widen(radio(x, seed), 4)
    elif fx == "distress":
        out = dsp.widen(distress(x, seed), 6)
    elif fx == "ai":
        out = dsp.reverb(dsp.widen(machine(x, seed), 9), "plate", 0.18)
    elif fx in ("alien", "chorus"):
        voice = detuned(x, (0.84, 0.82, 0.865))
        if layer is not None:
            other = detuned(to_rate(layer), (1.02, 0.99))
            n = max(len(voice), len(other))
            voice = np.pad(voice, (0, n - len(voice))) + np.pad(other, (0, n - len(other))) * 0.7
        voice = dsp.filt(voice, dsp.chain(dsp.highpass(90, 2), dsp.peak(300, 3, 1.0), dsp.lowpass(9000, 2)))
        out = dsp.reverb(dsp.widen(voice, 17), "space", 0.45 if fx == "chorus" else 0.3)
    else:  # clean narration
        x = dsp.filt(x, dsp.chain(dsp.highpass(70, 2), dsp.shelf(250, 2.0, high=False), dsp.lowpass(11000, 2)))
        out = dsp.reverb(dsp.stereo(x), "hall", 0.12)
    out = dsp.fade(dsp.stereo(out), 0.005, 0.03)
    return dsp.normalize(out, -2.0)


def render_line(name: str, folder: Path) -> np.ndarray:
    script, index = parse(name)
    line = lines_of(script)[index]
    character = character_of(line.speaker)
    seed = zlib.crc32(name.encode())
    raw = synthesize(line.text, character.voice, character.rate, folder)
    layer = synthesize(line.text, character.layer, character.rate, folder) if character.layer >= 0 else None
    return process(raw, character, seed, layer)


def envelope(pcm: bytes, rate: int = dsp.SR, fps: int = 30) -> list[float]:
    """Loudness per 1/``fps`` s (0-1) of interleaved 16-bit stereo: drives the speaker's mouth on screen."""
    x = np.frombuffer(pcm, "<i2").astype(F32).reshape(-1, 2).mean(axis=1) / 32768.0
    hop = rate // fps
    frames = len(x) // hop
    if frames == 0:
        return [0.0]
    rms = np.sqrt(np.mean(np.square(x[:frames * hop].reshape(frames, hop)), axis=1))
    peak = float(np.percentile(rms, 95)) + 1e-6
    return [float(v) for v in np.clip(rms / peak, 0, 1)]
