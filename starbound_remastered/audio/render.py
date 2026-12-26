"""Render jobs: turn a sound or track name into 16-bit stereo PCM, and cache it on disk.

This module never imports pygame, because it also runs in the render process. The audio manager starts
that process so the numpy work never competes with the game loop for the interpreter. Names are the
sound names of ``content/sounds.py``, or ``music:<track>`` for the tracks of ``content/music.py``.
"""

from __future__ import annotations

import logging
import os
import sys
import zlib
from collections.abc import Iterable
from pathlib import Path

from starbound_remastered.audio import dsp, voice
from starbound_remastered.audio.composer import COMPOSER_VERSION, render_track
from starbound_remastered.audio.sfx import SFX_VERSION
from starbound_remastered.content.music import TRACKS
from starbound_remastered.content.sounds import SOUNDS
from starbound_remastered.platform.process import lower_priority

log = logging.getLogger(__name__)

SAMPLE_RATE = dsp.SR
CHANNELS = 2


def cache_name(name: str) -> str:
    if name.startswith("voice:"):
        return voice.cache_name(name)
    if name.startswith("music:"):
        track = TRACKS[name[6:]]
        return f"music-{track.name}-v{COMPOSER_VERSION}-{zlib.crc32(repr(track).encode()):08x}.pcm"
    if name not in SOUNDS:
        raise KeyError(f"unknown sound {name!r}")
    return f"sfx-{name}-v{SFX_VERSION}.pcm"


def voices_dir(cache_dir: Path) -> Path:
    """Where the voice model lives: next to the audio cache (``<data>/cache/voices``)."""
    return Path(cache_dir).parent / "voices"


def render(name: str, cache_dir: Path | None = None) -> bytes:
    if name.startswith("voice:"):
        if cache_dir is None:
            raise ValueError("voices need a cache folder for the voice model")
        return dsp.to_pcm16(voice.render_line(name, voices_dir(cache_dir)))
    if name.startswith("music:"):
        return dsp.to_pcm16(render_track(TRACKS[name[6:]]))
    return dsp.to_pcm16(SOUNDS[name].design())


def valid(data: bytes) -> bool:
    return bool(data) and len(data) % (2 * CHANNELS) == 0


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)  # atomic: a reader never sees half a file


def render_files(names: Iterable[str], cache_dir: str) -> None:
    """Render every name that has no cache file yet, in order (the entry point of the render process)."""
    lower_priority()  # the game comes first
    root = Path(cache_dir)
    voices_ok = True
    for name in names:
        path = root / cache_name(name)
        if path.exists() or (name.startswith("voice:") and not voices_ok):
            continue
        try:
            write(path, render(name, root))
        except ImportError as error:  # no piper-tts: no voices at all, so stop trying
            log.warning("No voices (%s): install piper-tts for voiced dialogue", error)
            voices_ok = False
        except OSError as error:
            if name.startswith("voice:"):
                log.warning("Could not get the voice model (%s): transmissions stay unvoiced", error)
                voices_ok = False
            else:
                log.exception("Could not render %s", name)
        except Exception:  # noqa: BLE001 - one broken design must not stop the rest
            log.exception("Could not render %s", name)


def main(argv: list[str]) -> int:
    """``python -m starbound_remastered.audio.render <cache dir> <name>...``: how the manager runs it."""
    if len(argv) < 2:
        print("usage: python -m starbound_remastered.audio.render CACHE_DIR NAME...", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.WARNING, format="audio-render: %(message)s")
    render_files(argv[1:], argv[0])
    root = Path(argv[0])
    return 0 if all((root / cache_name(name)).exists() for name in argv[1:]) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
