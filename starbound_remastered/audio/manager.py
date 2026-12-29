"""The audio manager (SH-018): sound effects, ambient loops and music, with volume controls.

* **No device, no problem:** if the mixer can't open (no audio device, no driver, or ``--no-sound``),
  the manager logs once and every call does nothing. The game runs silently.
* **Rendering in another process:** effects and music are synthesised with numpy (``audio/sfx.py``,
  ``audio/composer.py``): about 5 s for every effect together and 7-18 s per music track. A render
  process (a fresh interpreter, niced) does that work and writes 16-bit stereo PCM to the disk cache
  (``<data>/cache/audio``), keyed by name and design version, so each sound renders once per install.
  A worker thread waits for the files and hands them to the main thread. At start-up the process
  renders every missing effect, then every missing track, the title theme first. An effect asked for
  before it is ready is skipped, not delayed; a new track waits while the old one keeps playing.
  Without a cache folder, or with ``threaded=False``, sounds render in the thread or inline instead.
* **Channels:** two music channels crossfade between tracks. One reserved channel per ambient loop.
  The rest are shared by effects; when all are busy a new effect is dropped. The same effect can't
  restart within ``MIN_REPEAT`` seconds. Effects can be panned (``play(name, volume, pan)``).
* **Ambient loops** (engine, laser, hum, alarm, wind, scoop) play while a scene asks for them with
  :meth:`AudioManager.loop` each frame, and fade out when it stops asking.
* **Volumes** come from the live config every frame, so the settings menu changes them at once: master
  x music for the score, and master x the sound's own bus (effects, ambience or interface,
  ``content.sounds``) for everything else. Dialogue follows the effects volume.
"""

from __future__ import annotations

import logging
import math
import queue
import subprocess
import threading
import time
from collections import OrderedDict
from pathlib import Path

import pygame

from starbound_remastered.audio import render, voice
from starbound_remastered.content.music import TRACK_LIST, TRACKS
from starbound_remastered.content.sounds import LOOPS, SOUND_LIST, SOUNDS
from starbound_remastered.content.story import chapter_scripts, voice_names
from starbound_remastered.core.config import AudioConfig
from starbound_remastered.platform.process import audio_render_command, creation_flags

log = logging.getLogger(__name__)

SAMPLE_RATE = render.SAMPLE_RATE
MUSIC_CHANNELS = 2
LOOP_NAMES: tuple[str, ...] = tuple(sorted(LOOPS))
VOICE_CHANNEL = MUSIC_CHANNELS + len(LOOP_NAMES)  # one reserved channel for dialogue
RESERVED = VOICE_CHANNEL + 1
VOICE_CACHE = 40  # voice lines kept in memory (about 1 MB each)
DUCK = 0.38  # music level under dialogue
DUCK_SPEED = 3.0  # per second
TOTAL_CHANNELS = RESERVED + 24
MIN_REPEAT = 0.05  # seconds before the same effect may restart
CROSSFADE = 2.5  # seconds
LOOP_FADE = 0.2  # seconds for a loop to fade in or out
MUSIC_CACHE = 2  # music Sounds kept in memory (about 20-28 MB each)
QUEUE_SIZE = 128
POLL = 0.05  # seconds between checks for a file from the render process


def music_cache_name(name: str) -> str:
    return render.cache_name(f"music:{name}")


class AudioManager:
    def __init__(self, config: AudioConfig, cache_dir: Path | None = None, enabled: bool = True,
                 threaded: bool = True, buffer: int = 1024, processes: bool = True) -> None:
        self.config = config
        self.buffer = buffer  # mixer buffer in samples (the platform's choice, SHM-001)
        self.suspended = False
        self.cache_dir = cache_dir
        self.enabled = enabled
        self.threaded = threaded
        self.processes = processes and threaded and cache_dir is not None
        self.available = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._music: OrderedDict[str, pygame.mixer.Sound] = OrderedDict()
        self._ready: dict[str, bytes] = {}  # finished renders waiting to become Sounds (worker -> main thread)
        self._requested: set[str] = set()
        self._lock = threading.Lock()
        self._jobs: queue.Queue[str | None] = queue.Queue(maxsize=QUEUE_SIZE)
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._render_procs: list[tuple[subprocess.Popen, frozenset[str]]] = []
        self._last_played: dict[str, float] = {}
        self._wanted_loops: dict[str, float] = {}
        self._loop_levels: dict[str, float] = {name: 0.0 for name in LOOP_NAMES}
        self._voices: OrderedDict[str, pygame.mixer.Sound] = OrderedDict()
        self._envelopes: dict[str, list[float]] = {}
        self.voice_failed = False  # no voice engine or model: dialogue is subtitled only
        self.voice_line: str | None = None  # the line on the voice channel
        self._voice_started = 0.0
        self._duck = 1.0
        self.music_wanted: str | None = None
        self.music_playing: str | None = None
        self._crossfade = CROSSFADE  # seconds for the transition in progress
        #: Set by the scene each frame while the player hears dialogue over a radio (the ship's comms or the
        #: suit's headset, SHR-019): lines open and close with a squelch.
        self.radio = False
        self._radio_now = False
        self._voice_was_playing = False
        self._music_fade: list[tuple[int, float, float]] = []  # (channel number, level, target)
        self._music_channel = 0
        self.played = 0  # effects started (diagnostics and tests)

    # Life cycle -------------------------------------------------------------------------------------
    def init(self) -> bool:
        """Open the mixer; returns ``False`` (and stays silent) if there is no usable audio device."""
        if not self.enabled:
            log.info("Sound disabled")
            return False
        try:
            # allowedchanges=0: SDL converts to the device's format, so our 16-bit stereo buffers stay valid.
            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=render.CHANNELS, buffer=self.buffer,
                              allowedchanges=0)
            pygame.mixer.set_num_channels(TOTAL_CHANNELS)
            pygame.mixer.set_reserved(RESERVED)
        except (pygame.error, OSError) as error:
            log.warning("No audio device (%s): running without sound", error)
            return False
        self.available = True
        log.info("Audio: %s", pygame.mixer.get_init())
        self._clean_cache()
        if self.processes:
            self._start_renderer()
        if self.threaded:
            self._worker = threading.Thread(target=self._work, name="audio-render", daemon=True)
            self._worker.start()
        for spec in SOUND_LIST:
            self._request(spec.name)
        return True

    def _clean_cache(self) -> None:
        """Delete renders no current sound or track uses (older design versions, the old chiptune cache)."""
        if self.cache_dir is None or not self.cache_dir.is_dir():
            return
        keep = {render.cache_name(s.name) for s in SOUND_LIST} | {music_cache_name(t.name) for t in TRACK_LIST}
        keep |= {render.cache_name(v) for v in voice_names()}
        for path in self.cache_dir.iterdir():
            if path.suffix in (".pcm", ".tmp") and path.name not in keep:
                try:
                    path.unlink()
                except OSError:
                    pass

    def _start_renderer(self) -> None:
        """One process renders every effect and track not yet cached: effects, then the title theme, then
        the rest of the music, so later scenes find their tracks ready."""
        assert self.cache_dir is not None
        order = [spec.name for spec in SOUND_LIST]
        tracks = [f"music:{t.name}" for t in sorted(TRACK_LIST, key=lambda t: t.name != "title")]
        early = voice_names(chapter_scripts(0) + chapter_scripts(1))
        order += tracks[:1] + early + tracks[1:] + [v for v in voice_names() if v not in early]
        missing = [name for name in order if not (self.cache_dir / render.cache_name(name)).exists()]
        if missing:
            self._spawn(missing)

    def _spawn(self, names: list[str]) -> None:
        assert self.cache_dir is not None
        # A fresh interpreter (never a fork of a process that owns a GL context), run as a module so it
        # does not depend on how the game itself was started.
        command = [*audio_render_command(), str(self.cache_dir), *names]
        try:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    cwd=str(Path(__file__).resolve().parents[2]), creationflags=creation_flags())
        except OSError as error:
            log.warning("Could not start the audio render process (%s): rendering in a thread", error)
            self.processes = False
            return
        log.info("Rendering %d sounds in the background (pid %s)", len(names), proc.pid)
        self._render_procs.append((proc, frozenset(names)))

    def shutdown(self) -> None:
        if not self.available:
            return
        self.available = False
        self._stop.set()
        if self._worker is not None:
            try:
                self._jobs.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=2.0)
            self._worker = None
        for proc, _ in self._render_procs:
            if proc.poll() is None:
                proc.terminate()  # a half-rendered file is never visible (renders are written atomically)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._render_procs.clear()
        pygame.mixer.quit()

    def suspend(self) -> None:
        """Silence everything while the app is in the background (SHM-001); :meth:`resume` undoes it."""
        if self.available and not self.suspended:
            pygame.mixer.pause()
        self.suspended = True

    def resume(self) -> None:
        if self.available and self.suspended:
            pygame.mixer.unpause()
        self.suspended = False

    # Rendering --------------------------------------------------------------------------------------
    def _request(self, name: str) -> None:
        if name in self._requested:
            return
        self._requested.add(name)
        if not self.threaded:
            self._finish(name, self._load(name))
            return
        try:
            self._jobs.put_nowait(name)
        except queue.Full:
            self._requested.discard(name)  # asked again later

    def _work(self) -> None:
        while not self._stop.is_set():
            name = self._jobs.get()
            if name is None or self._stop.is_set():
                return
            try:
                data = self._load(name)
            except Exception:  # noqa: BLE001 - a broken sound must not kill the worker
                log.exception("Could not render %s", name)
                continue
            if data is None:
                return  # stopping
            with self._lock:
                self._ready[name] = data

    def _path(self, name: str) -> Path | None:
        return self.cache_dir / render.cache_name(name) if self.cache_dir is not None else None

    def _read(self, path: Path) -> bytes | None:
        try:
            data = path.read_bytes()
        except OSError as error:
            log.warning("Could not read cached audio %s: %s", path, error)
            return None
        return data if render.valid(data) else None

    def _load(self, name: str) -> bytes | None:
        """The PCM of ``name``: from the cache, from the render process (waiting for it), or rendered here."""
        path = self._path(name)
        if path is not None and path.exists():
            data = self._read(path)
            if data is not None:
                return data
            path.unlink(missing_ok=True)
        if path is not None and self.processes:
            if not self._rendering(name):
                self._spawn([name])
            while not self._stop.is_set():
                if path.exists():
                    data = self._read(path)
                    if data is not None:
                        return data
                if not self._rendering(name):
                    if path.exists():
                        continue  # written just as the process ended
                    if name.startswith("voice:"):
                        self.voice_failed = True  # no engine or model: never fall back to the game process
                        return b""
                    log.warning("The render process did not produce %s: rendering in a thread from now on", name)
                    self.processes = False
                    break
                time.sleep(POLL)
            if self._stop.is_set():
                return None
        if name.startswith("voice:"):
            try:
                data = render.render(name, self.cache_dir)
            except Exception as error:  # noqa: BLE001 - no voices is not an error
                log.warning("Voice unavailable (%s)", error)
                self.voice_failed = True
                return b""
        else:
            data = render.render(name)
        if path is not None:
            try:
                render.write(path, data)
            except OSError as error:
                log.warning("Could not cache %s: %s", path, error)
        return data

    def _rendering(self, name: str) -> bool:
        return any(name in names and proc.poll() is None for proc, names in self._render_procs)

    def _finish(self, name: str, data: bytes | None) -> None:
        if not data:
            return
        sound = pygame.mixer.Sound(buffer=data)
        if name.startswith("voice:"):
            self._voices[name] = sound
            self._envelopes[name] = voice.envelope(data)
            while len(self._voices) > VOICE_CACHE:
                old, _ = self._voices.popitem(last=False)
                self._envelopes.pop(old, None)
                self._requested.discard(old)
            return
        if name.startswith("music:"):
            self._music[name[6:]] = sound
            while len(self._music) > MUSIC_CACHE:
                old = next((k for k in self._music if k not in (self.music_playing, self.music_wanted)), None)
                if old is None:
                    break
                del self._music[old]
                self._requested.discard(f"music:{old}")
        else:
            self._sounds[name] = sound

    def ready(self, name: str) -> bool:
        return name in self._sounds or name in self._music or name in self._voices

    # Dialogue ---------------------------------------------------------------------------------------
    def request_voice(self, name: str) -> None:
        """Start loading (or rendering) a voice line, ``voice:<script>:<line>``, ahead of when it is needed."""
        if self.available and not self.voice_failed and name not in self._voices:
            self._request(name)

    def play_voice(self, name: str) -> float | None:
        """Speak a line on the dialogue channel (replacing any line playing). Returns its length in seconds,
        or ``None`` if it isn't ready (or there are no voices)."""
        if not self.available:
            return None
        sound = self._voices.get(name)
        if sound is None:
            self.request_voice(name)
            return None
        if self._radio_now:
            self.play("radio", 0.8)
        channel = pygame.mixer.Channel(VOICE_CHANNEL)
        channel.set_volume(min(1.0, self.voice_level_setting))
        channel.play(sound)
        self._voices.move_to_end(name)
        self.voice_line = name
        self._voice_started = time.monotonic()
        return sound.get_length()

    def stop_voice(self) -> None:
        if self.available:
            pygame.mixer.Channel(VOICE_CHANNEL).fadeout(120)
        self.voice_line = None

    @property
    def voice_playing(self) -> bool:
        return self.available and self.voice_line is not None and pygame.mixer.Channel(VOICE_CHANNEL).get_busy()

    @property
    def voice_level_setting(self) -> float:
        """Dialogue follows the effects volume, lifted a little so it sits above the action."""
        return min(1.0, self.sfx_level * 1.15)

    def mouth(self) -> float:
        """How loud the line being spoken is right now (0-1): animates the speaker's portrait."""
        if not self.voice_playing:
            return 0.0
        env = self._envelopes.get(self.voice_line or "", [])
        i = int((time.monotonic() - self._voice_started) * 30)
        return env[i] if 0 <= i < len(env) else 0.0

    # Playing ----------------------------------------------------------------------------------------
    @property
    def sfx_level(self) -> float:
        return self.config.master_volume * self.config.sfx_volume

    @property
    def music_level(self) -> float:
        return self.config.master_volume * self.config.music_volume

    def bus_level(self, bus: str) -> float:
        """Master x the volume setting of one of ``content.sounds.BUSES``."""
        return self.config.master_volume * getattr(self.config, f"{bus}_volume")

    def level_of(self, name: str) -> float:
        """The volume a sound plays at before its own level: its bus's setting x master."""
        return self.bus_level(SOUNDS[name].bus)

    def play(self, name: str, volume: float = 1.0, pan: float = 0.0) -> pygame.mixer.Channel | None:
        """Start a sound effect, ``pan`` from -1 (left) to 1 (right); returns its channel (to stop it early),
        or ``None`` if it wasn't played (silent, not ready yet, played too recently, or every channel busy)."""
        if name not in SOUNDS:
            raise KeyError(f"unknown sound {name!r}")
        bus_level = self.level_of(name)
        if not self.available or bus_level <= 0:
            return None
        now = time.monotonic()
        if now - self._last_played.get(name, -1.0) < MIN_REPEAT:
            return None
        sound = self._sounds.get(name)
        if sound is None:
            self._request(name)
            return None
        channel = pygame.mixer.find_channel(False)
        if channel is None:
            return None
        self._last_played[name] = now
        level = max(0.0, min(1.0, volume * bus_level))
        if pan:
            angle = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
            channel.set_volume(min(1.0, level * math.cos(angle) * math.sqrt(2)),
                               min(1.0, level * math.sin(angle) * math.sqrt(2)))
        else:
            channel.set_volume(level)
        channel.play(sound)
        self.played += 1
        return channel

    def loop(self, name: str, level: float = 1.0) -> None:
        """Keep an ambient loop playing at ``level`` this frame (call every frame while it should sound)."""
        if name not in LOOPS:
            raise KeyError(f"unknown loop {name!r}")
        self._wanted_loops[name] = max(level, self._wanted_loops.get(name, 0.0))

    def set_music(self, track: str | None, crossfade: float | None = None) -> None:
        """Ask for a track (``None``: silence). ``crossfade``: the transition's length in seconds when this
        changes the track (the default ``CROSSFADE``; longer for the slow moves between space, approach and
        surface)."""
        if track is not None and track not in TRACKS:
            raise KeyError(f"unknown track {track!r}")
        if track != self.music_wanted:
            self._crossfade = max(0.1, crossfade) if crossfade else CROSSFADE
        self.music_wanted = track

    def loop_level(self, name: str) -> float:
        return self._loop_levels[name]

    # Per frame --------------------------------------------------------------------------------------
    def update(self, dt: float) -> None:
        if not self.available:
            self._wanted_loops.clear()
            return
        with self._lock:
            ready, self._ready = self._ready, {}
        for name, data in ready.items():
            self._finish(name, data)
        self._update_loops(dt)
        self._update_music(dt)
        self._update_radio()

    def _update_radio(self) -> None:
        """A squelch as a radio line ends; the scene asks again every frame for the radio."""
        playing = self.voice_playing
        if self._voice_was_playing and not playing and self._radio_now:
            self.play("radio", 0.6)
        self._voice_was_playing = playing
        self._radio_now, self.radio = self.radio, False

    def _update_loops(self, dt: float) -> None:
        step = dt / LOOP_FADE
        for index, name in enumerate(LOOP_NAMES):
            target = self._wanted_loops.get(name, 0.0)
            level = self._loop_levels[name]
            level = min(target, level + step) if level < target else max(target, level - step)
            self._loop_levels[name] = level
            channel = pygame.mixer.Channel(MUSIC_CHANNELS + index)
            sound = self._sounds.get(name)
            if level > 0.001 and sound is not None:
                if not channel.get_busy():
                    channel.play(sound, loops=-1)
                channel.set_volume(level * self.level_of(name))
            elif channel.get_busy():
                channel.stop()
        self._wanted_loops.clear()

    def _update_music(self, dt: float) -> None:
        wanted = self.music_wanted
        if wanted != self.music_playing:
            if wanted is None:
                self._fade_out_music()
                self.music_playing = None
            elif wanted in self._music:
                self._fade_out_music()
                self._music_channel = 1 - self._music_channel
                channel = pygame.mixer.Channel(self._music_channel)
                channel.set_volume(0.0)
                channel.play(self._music[wanted], loops=-1)
                self._music_fade = [f for f in self._music_fade if f[0] != self._music_channel]
                self._music_fade.append((self._music_channel, 0.0, 1.0))
                self._music.move_to_end(wanted)
                self.music_playing = wanted
            else:
                self._request(f"music:{wanted}")  # keep the old track until the new one is ready
        target_duck = DUCK if self.voice_playing else 1.0
        self._duck += max(-DUCK_SPEED * dt, min(DUCK_SPEED * dt, target_duck - self._duck))
        if self.voice_playing:
            pygame.mixer.Channel(VOICE_CHANNEL).set_volume(self.voice_level_setting)
        step = dt / self._crossfade
        fades = []
        for number, level, target in self._music_fade:
            level = min(target, level + step) if level < target else max(target, level - step)
            channel = pygame.mixer.Channel(number)
            channel.set_volume(level * self.music_level * self._duck)
            if level == target:
                if target == 0.0:
                    channel.stop()
                continue
            fades.append((number, level, target))
        self._music_fade = fades
        if self.music_playing is not None and all(n != self._music_channel for n, _, _ in fades):
            pygame.mixer.Channel(self._music_channel).set_volume(self.music_level * self._duck)  # follows the settings

    def music_level_of(self, number: int) -> float:
        """The current fade level of a music channel (1 when not fading and playing)."""
        for n, level, _ in self._music_fade:
            if n == number:
                return level
        return 1.0 if pygame.mixer.Channel(number).get_busy() else 0.0

    def _fade_out_music(self) -> None:
        number = self._music_channel
        if not pygame.mixer.Channel(number).get_busy():
            return
        level = next((lv for n, lv, _ in self._music_fade if n == number), 1.0)
        self._music_fade = [f for f in self._music_fade if f[0] != number]
        self._music_fade.append((number, level, 0.0))
