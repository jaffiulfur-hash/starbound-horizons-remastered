"""What the packaged Windows game needs from the code, as far as it can be tested anywhere."""

from __future__ import annotations

import os
import subprocess
import sys

from starbound_remastered.gfx.gltex import WGL_NOT_FOUND
from starbound_remastered.platform import process


def test_helpers_run_from_the_game_itself_when_packaged(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    assert process.audio_render_command() == [sys.executable, "-m", "starbound_remastered.audio.render"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert process.audio_render_command() == [sys.executable, process.RENDER_AUDIO]


def test_background_helper_starts_and_runs_behind_the_game() -> None:
    code = "from starbound_remastered.platform.process import lower_priority; lower_priority()"
    subprocess.run([sys.executable, "-c", code], check=True, creationflags=process.creation_flags(), env=dict(os.environ))


def test_no_message_box_outside_the_packaged_game() -> None:
    process.show_error("title", "text")  # returns at once: nobody would be there to close it


def test_a_missing_wgl_function_is_recognised() -> None:
    assert {None, 0, 1, 2, 3, 2 ** (8 * (8 if sys.maxsize > 2 ** 32 else 4)) - 1} == set(WGL_NOT_FOUND)


def test_gradients_run_smoothly_from_end_to_end() -> None:
    from starbound_remastered.ui.canvas import _gradient

    for size, horizontal, end in (((300, 20), True, (299, 0)), ((20, 300), False, (0, 299)), ((1, 1), True, (0, 0))):
        surf = _gradient(size, (10, 20, 30), 200, 40, horizontal)
        assert surf.get_size() == size and tuple(surf.get_at((0, 0))) == (10, 20, 30, 200)
        assert size == (1, 1) or tuple(surf.get_at(end)) == (10, 20, 30, 40)
