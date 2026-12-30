"""The game's sounds (SH-018, redesigned): every effect and ambient loop, by name.

The designs themselves are in ``audio/sfx.py``. Loops (``loop=True``) are the ambient sounds the audio
manager holds while a scene asks for them: engine, laser, ship hum, alarm, wind and scoop; and since the
Lunar Frontier (SHR-019) the cockpit's thrusters, structural creaks and life support, and the suit's
breathing and ventilation.
``peak`` is the level each one-shot is mastered to; the relative loudness of the game's sounds is set here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from starbound_remastered.audio import sfx


@dataclass(frozen=True)
class SoundDef:
    name: str
    design: Callable[[], np.ndarray]  # stereo float32 at dsp.SR
    loop: bool = False
    bus: str = "sfx"  # which volume setting it follows: one of ``BUSES``


#: The volume settings a sound can follow (each scaled by the master volume). Music has its own.
BUSES: tuple[str, ...] = ("sfx", "ambience", "ui")
#: Interface feedback: menu movement, choices, refusals and the till.
UI_SOUNDS: frozenset[str] = frozenset({"ui_move", "ui_select", "ui_back", "ui_error", "coin"})
#: The background of a place: the ship's interior, the wind outside, the suit round your head. What the ship
#: or pilot *does* (engine, thrusters, laser, scoop, alarm) is an effect.
AMBIENCE_SOUNDS: frozenset[str] = frozenset({"hum", "wind", "creak", "lifesupport", "breath", "breath_hard",
                                             "suit_fan"})


def _bus(name: str) -> str:
    return "ui" if name in UI_SOUNDS else "ambience" if name in AMBIENCE_SOUNDS else "sfx"


def _defs() -> tuple[SoundDef, ...]:
    one_shots = ("ui_move", "ui_select", "ui_back", "ui_error", "coin", "blip",
                 "bump", "ore", "crumble", "shoot", "enemy_shoot", "bolt_hit", "shatter", "shield_hit", "hull_hit",
                 "explosion", "pickup", "evade", "jump_charge", "jump", "warning", "repair", "refine", "lost",
                 "chime", "discovery", "fanfare", "dock", "undock", "touchdown", "hatch", "land", "takeoff", "hail",
                 "step", "sample", "suit_step", "suit_move", "suit_alarm", "radio", "sensor", "sensor_big")
    loops = ("engine", "laser", "hum", "alarm", "wind", "scoop", "rcs", "creak", "lifesupport", "breath",
             "breath_hard", "suit_fan")
    return (tuple(SoundDef(name, getattr(sfx, name), bus=_bus(name)) for name in one_shots)
            + tuple(SoundDef(name, getattr(sfx, f"loop_{name}"), loop=True, bus=_bus(name)) for name in loops))


SOUND_LIST: tuple[SoundDef, ...] = _defs()
SOUNDS: dict[str, SoundDef] = {spec.name: spec for spec in SOUND_LIST}
LOOPS: frozenset[str] = frozenset(spec.name for spec in SOUND_LIST if spec.loop)


def sound(name: str) -> SoundDef:
    try:
        return SOUNDS[name]
    except KeyError:
        raise KeyError(f"unknown sound {name!r}") from None
