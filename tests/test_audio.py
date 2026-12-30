"""The procedural audio: DSP, sound designs, the composer, render jobs and the audio manager."""

from __future__ import annotations

import time

import numpy as np
import pygame
import pytest

from starbound_remastered.audio import composer, dsp, render
from starbound_remastered.content.story import voice_names
from starbound_remastered.audio.manager import AudioManager
from starbound_remastered.content.music import CHORDS, TRACK_LIST, TRACKS, Chord, S, TrackDef
from starbound_remastered.content.sounds import LOOPS, SOUND_LIST, SOUNDS
from starbound_remastered.core.config import AudioConfig


def seam_ratio(x: np.ndarray) -> float:
    """How big the jump from the last sample to the first is, against the signal's normal steps."""
    steps = np.abs(np.diff(x, axis=1))
    return float(np.max(np.abs(x[:, 0] - x[:, -1]) / (np.percentile(steps, 99.9, axis=1) + 1e-9)))


# DSP ----------------------------------------------------------------------------------------------------
def test_fast_len_is_5_smooth_and_minimal() -> None:
    for n in (1, 7, 1000, 44101, 1_000_001):
        m = dsp.fast_len(n)
        assert m >= n
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        assert k == 1
    assert dsp.fast_len(1000) == 1000


@pytest.mark.parametrize("circular", [False, True])
def test_stft_filter_with_unit_gain_is_transparent(circular: bool) -> None:
    x = dsp.noise(30000, 3, "pink")
    y = dsp.stft_filter(x, lambda t, f: np.ones((len(t), len(f))), circular=circular)
    assert np.max(np.abs(x - y)) < 1e-4


def test_circular_filter_matches_true_circular_convolution() -> None:
    x = dsp.noise(44100 * 3 + 7, 4)  # not a fast FFT size: goes through the wrapped path
    y = dsp.filt(x, dsp.lowpass(300), circular=True)
    exact = np.fft.irfft(np.fft.rfft(x) * dsp.lowpass(300)(np.fft.rfftfreq(len(x), 1 / dsp.SR)), len(x))
    assert np.max(np.abs(y - exact)) < 1e-3


def test_band_limited_oscillator_has_no_aliasing() -> None:
    n = dsp.SR
    x = dsp.osc(dsp.saw_amps(400), 3520.0, n)
    spec = np.abs(np.fft.rfft(x * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1 / dsp.SR)
    off_harmonic = (np.abs((freqs / 3520.0) - np.round(freqs / 3520.0)) > 0.02) & (freqs > 200)
    assert spec[off_harmonic].max() < spec.max() * 10 ** (-50 / 20)


def test_reverb_impulse_is_stereo_and_decorrelated() -> None:
    ir = dsp.room("hall")
    assert ir.shape[0] == 2 and np.all(np.isfinite(ir))
    corr = np.corrcoef(ir[0], ir[1])[0, 1]
    assert abs(corr) < 0.3


def test_pcm16_is_interleaved_stereo() -> None:
    x = np.stack([np.full(10, 0.5, np.float32), np.full(10, -0.5, np.float32)])
    pcm = np.frombuffer(dsp.to_pcm16(x), "<i2")
    assert len(pcm) == 20
    assert np.all(np.abs(pcm[0::2] - 16383) < 3) and np.all(np.abs(pcm[1::2] + 16383) < 3)


# Sound designs ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def designs() -> dict[str, np.ndarray]:
    return {spec.name: spec.design() for spec in SOUND_LIST}


def test_every_sound_renders_clean_stereo(designs: dict[str, np.ndarray]) -> None:
    for name, x in designs.items():
        assert x.ndim == 2 and x.shape[0] == 2, name
        assert x.dtype == np.float32, name
        assert np.all(np.isfinite(x)), name
        peak = float(np.max(np.abs(x)))
        assert 0.05 < peak <= 1.0, (name, peak)
        if name not in LOOPS:
            assert x.shape[1] / dsp.SR < 8.0, name
            assert np.max(np.abs(x[:, -50:])) < 0.02, name  # one-shots end in silence, not a click


def test_loops_repeat_without_a_seam(designs: dict[str, np.ndarray]) -> None:
    for name in LOOPS:
        assert seam_ratio(designs[name]) < 1.0, name
        assert designs[name].shape[1] / dsp.SR >= 1.0, name


def test_designs_are_deterministic(designs: dict[str, np.ndarray]) -> None:
    for name in ("explosion", "wind", "ui_select"):
        assert np.array_equal(SOUNDS[name].design(), designs[name]), name


def test_the_game_uses_only_designed_sounds() -> None:
    """Every sound name the scenes play exists (the redesign kept the original names)."""
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parent.parent / "starbound_remastered"
    used = set()
    for path in root.rglob("*.py"):
        used |= set(re.findall(r'(?:audio\.play|self\.sfx|audio\.loop)\("([a-z_]+)"', path.read_text("utf-8")))
    assert used and used <= set(SOUNDS)


# Composer -----------------------------------------------------------------------------------------------
def test_track_definitions_are_consistent() -> None:
    assert set(TRACKS) == {"title", "space", "station", "surface", "combat", "approach"}
    for track in TRACK_LIST:
        assert 60 <= track.duration <= 200, track.name
        cycle = sum(c.bars for c in track.progression)
        assert track.bars % cycle == 0 or track.bars > cycle, track.name


def test_voicing_covers_colour_tones_and_leads_smoothly() -> None:
    first = composer.voicing(50, CHORDS["maj9"], None)
    assert len(first) == 4 and all(52 <= m <= 76 for m in first)
    pcs = {m % 12 for m in first}
    assert {(50 + 4) % 12, (50 + 11) % 12, (50 + 14) % 12} <= pcs  # third, seventh, ninth
    second = composer.voicing(47, CHORDS["min9"], first)
    assert sum(abs(a - b) for a, b in zip(first, second)) <= 8


def test_timeline_follows_the_form() -> None:
    c = composer.Composer(TRACKS["title"])
    assert len(c.bars) == TRACKS["title"].bars
    assert [b.section.name for b in c.bars[:9]][-1] == "theme"
    assert c.bars[16].chord_root == c.bars[0].chord_root  # the 16-bar progression comes round again


SHORT = TrackDef("test", "Test", 120, 45, "dorian", (Chord(0, "min9", 1), Chord(5, "maj7", 1)),
                 (S("a", 2, "pad sub arp kick hats lead", 0.6), S("b", 2, "strings choir taiko riser bells", 0.8)),
                 seed=5, lead="flute", drums="pop", loudness=-18.0)


def test_short_track_renders_as_a_level_seamless_loop() -> None:
    x = composer.render_track(SHORT)
    assert x.shape == (2, dsp.samples(SHORT.duration))
    assert np.all(np.isfinite(x)) and np.max(np.abs(x)) <= dsp.db(-0.99)
    assert abs(20 * np.log10(dsp.rms(x)) - SHORT.loudness) < 1.5
    assert seam_ratio(x) < 1.0
    assert np.array_equal(composer.render_track(SHORT), x)


# Render jobs and the manager ---------------------------------------------------------------------------------
def test_cache_names_are_the_same_in_every_process() -> None:
    """The render process must write the file the game looks for, whatever its hash seed."""
    import subprocess
    import sys
    code = ("from starbound_remastered.audio import render; from starbound_remastered.content.music import TRACKS;"
            "print(' '.join(render.cache_name('music:' + t) for t in sorted(TRACKS)))")
    names = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            env={**__import__("os").environ, "PYTHONHASHSEED": str(seed)}).stdout for seed in (1, 2, 3)}
    assert len(names) == 1


def test_render_files_writes_valid_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    render.render_files(["blip", "ui_move"], str(tmp_path))
    for name in ("blip", "ui_move"):
        data = (tmp_path / render.cache_name(name)).read_bytes()
        assert render.valid(data)
    assert render.cache_name("music:space").startswith("music-space-v")


@pytest.fixture
def mixer_manager(tmp_path):  # type: ignore[no-untyped-def]
    # Pre-fill the cache so the test needs no rendering: short stand-ins for every sound and track.
    for spec in SOUND_LIST:
        (tmp_path / render.cache_name(spec.name)).write_bytes(dsp.to_pcm16(np.full((2, 2000), 0.1, np.float32)))
    for track in TRACK_LIST:
        (tmp_path / render.cache_name(f"music:{track.name}")).write_bytes(dsp.to_pcm16(np.zeros((2, 4000), np.float32)))
    for name in voice_names():
        speech = np.sin(np.linspace(0, 900, 22050, dtype=np.float32)) * np.linspace(0, 1, 22050, dtype=np.float32)
        (tmp_path / render.cache_name(name)).write_bytes(dsp.to_pcm16(np.stack([speech, speech]) * 0.5))
    (tmp_path / "title-v1-0000abcd.pcm").write_bytes(b"old chiptune render")
    manager = AudioManager(AudioConfig(), tmp_path, enabled=True, threaded=True)
    if not manager.init():
        pytest.skip("no audio driver")
    deadline = time.monotonic() + 10
    while not all(manager.ready(s.name) for s in SOUND_LIST) and time.monotonic() < deadline:
        manager.update(0.016)
        time.sleep(0.01)
    yield manager
    manager.shutdown()


def test_manager_plays_panned_effects_loops_and_music(mixer_manager) -> None:  # type: ignore[no-untyped-def]
    m = mixer_manager
    assert pygame.mixer.get_init()[0] == dsp.SR and pygame.mixer.get_init()[2] == 2
    assert not m._render_procs  # everything was cached: no render process
    assert not (m.cache_dir / "title-v1-0000abcd.pcm").exists()  # stale renders are cleaned up
    channel = m.play("explosion", 0.8, pan=-1.0)
    assert channel is not None and m.played == 1
    m.loop("engine")
    m.set_music("space")
    deadline = time.monotonic() + 5
    while m.music_playing != "space" and time.monotonic() < deadline:
        m.loop("engine")
        m.update(0.05)
        time.sleep(0.01)
    assert m.music_playing == "space"
    assert m.loop_level("engine") > 0


def test_render_process_fills_the_cache(tmp_path) -> None:  # type: ignore[no-untyped-def]
    manager = AudioManager(AudioConfig(), tmp_path, enabled=True, threaded=True)
    manager.available = True  # no mixer needed: drive the loader directly
    manager._spawn(["blip"])
    data = manager._load("blip")
    assert data is not None and render.valid(data)
    for proc, _ in manager._render_procs:
        assert proc.wait(timeout=20) == 0


def test_manager_speaks_voice_lines_and_ducks_music(mixer_manager) -> None:  # type: ignore[no-untyped-def]
    m = mixer_manager
    name = "voice:t1a:0"
    m.request_voice(name)
    deadline = time.monotonic() + 10
    while not m.ready(name) and time.monotonic() < deadline:
        m.update(0.016)
        time.sleep(0.01)
    length = m.play_voice(name)
    assert length is not None and 0.4 < length < 0.6
    assert m.voice_playing
    for _ in range(20):
        m.update(0.05)
    assert m._duck < 0.5  # the music dips under dialogue
    time.sleep(0.3)
    assert 0.0 <= m.mouth() <= 1.0
    m.stop_voice()
    assert not m.voice_playing


def test_every_sound_has_a_bus_and_ambience_is_only_loops() -> None:
    from starbound_remastered.content.sounds import AMBIENCE_SOUNDS, BUSES, LOOPS, SOUNDS, UI_SOUNDS

    assert UI_SOUNDS <= set(SOUNDS) and AMBIENCE_SOUNDS <= LOOPS and not UI_SOUNDS & LOOPS
    assert all(spec.bus in BUSES for spec in SOUNDS.values())
    assert SOUNDS["ui_select"].bus == "ui" and SOUNDS["wind"].bus == "ambience" and SOUNDS["engine"].bus == "sfx"
    assert all(hasattr(AudioConfig(), f"{bus}_volume") for bus in BUSES)


def test_each_bus_follows_its_own_volume(mixer_manager) -> None:  # type: ignore[no-untyped-def]
    m = mixer_manager
    m.config.master_volume, m.config.sfx_volume, m.config.ambience_volume, m.config.ui_volume = 0.5, 1.0, 0.4, 0.0
    assert m.level_of("explosion") == pytest.approx(0.5) and m.level_of("hum") == pytest.approx(0.2)
    assert m.play("ui_select") is None and m.played == 0  # the interface is muted; effects are not
    channel = m.play("explosion")
    assert channel is not None and channel.get_volume() == pytest.approx(0.5, abs=0.01)
    for _ in range(30):  # long enough for both loops to fade in
        m.loop("hum")
        m.loop("engine")
        m.update(0.05)
    hum = pygame.mixer.Channel(2 + sorted(LOOPS).index("hum"))
    engine = pygame.mixer.Channel(2 + sorted(LOOPS).index("engine"))
    assert hum.get_volume() == pytest.approx(0.2, abs=0.01) and engine.get_volume() == pytest.approx(0.5, abs=0.01)
    m.config.ui_volume = 1.0
    assert m.play("ui_select") is not None
