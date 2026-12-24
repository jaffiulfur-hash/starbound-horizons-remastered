"""Action-based keyboard input.

Scenes never look at raw key codes. Keys are mapped to named *actions*
(``thrust``, ``ui_confirm`` ...) through configurable bindings, so controls can
be remapped without touching game code.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping

import pygame

log = logging.getLogger(__name__)


def key_code(name: str) -> int | None:
    """Resolve a pygame key name (``"left shift"``, ``"f11"``) to a key code."""
    try:
        return pygame.key.key_code(name)
    except (ValueError, pygame.error):
        return None


def key_name(code: int) -> str:
    return pygame.key.name(code)


def display_key_name(name: str) -> str:
    """Short upper-case label for a key name, suitable for the bitmap font."""
    labels = {"left shift": "LSHIFT", "right shift": "RSHIFT", "left ctrl": "LCTRL", "right ctrl": "RCTRL",
              "return": "ENTER", "escape": "ESC", "backspace": "BKSP", "left alt": "LALT", "right alt": "RALT"}
    return labels.get(name, name.upper())


class InputMap:
    """Bidirectional mapping between actions and key codes."""

    def __init__(self, bindings: Mapping[str, Iterable[str]],
                 fixed: Mapping[str, Iterable[str]] | None = None) -> None:
        """``fixed`` bindings (the platform's, e.g. Android's Back key) always apply and are never saved."""
        self._bindings: dict[str, list[str]] = {}
        self._fixed = {action: list(keys) for action, keys in (fixed or {}).items()}
        self._key_to_actions: dict[int, set[str]] = {}
        self.set_bindings(bindings)

    def set_bindings(self, bindings: Mapping[str, Iterable[str]]) -> None:
        self._bindings = {action: list(keys) for action, keys in bindings.items()}
        self._key_to_actions = {}
        for source in (self._bindings, self._fixed):
            self._add(source)

    def _add(self, bindings: Mapping[str, list[str]]) -> None:
        for action, names in bindings.items():
            for name in names:
                code = key_code(name)
                if code is None:
                    log.warning("Unknown key %r bound to action %r; ignoring", name, action)
                    continue
                self._key_to_actions.setdefault(code, set()).add(action)

    @property
    def bindings(self) -> dict[str, list[str]]:
        return {action: list(keys) for action, keys in self._bindings.items()}

    def actions_for_key(self, code: int) -> frozenset[str]:
        return frozenset(self._key_to_actions.get(code, ()))

    def keys_for_action(self, action: str) -> list[str]:
        return list(self._bindings.get(action, []))


def rebind(
    bindings: dict[str, list[str]],
    action: str,
    slot: int,
    new_key: str,
    exclusive_group: Iterable[str],
) -> list[str]:
    """Assign ``new_key`` to ``bindings[action][slot]`` in place.

    Within ``exclusive_group`` (e.g. the gameplay actions) a key may only drive one
    action, so it is removed from any other action in the group. Returns the
    actions that lost the key, so the UI can tell the player.
    """
    if slot < 0:
        raise ValueError("slot must be non-negative")
    displaced: list[str] = []
    for other in exclusive_group:
        if other != action and new_key in bindings.get(other, []):
            bindings[other] = [k for k in bindings[other] if k != new_key]
            displaced.append(other)
    keys = [k for k in bindings.get(action, []) if k != new_key]
    if slot >= len(keys):
        keys.append(new_key)
    else:
        keys[slot] = new_key
    bindings[action] = keys
    return displaced


class InputState:
    """Tracks which actions are held, fed by pygame keyboard events."""

    def __init__(self, input_map: InputMap) -> None:
        self.map = input_map
        self._held_keys: set[int] = set()

    def process_event(self, event: pygame.event.Event) -> frozenset[str]:
        """Update held keys; return the actions newly *pressed* by this event."""
        if event.type == pygame.KEYDOWN:
            if event.key in self._held_keys:
                return frozenset()  # key repeat
            self._held_keys.add(event.key)
            return self.map.actions_for_key(event.key)
        if event.type == pygame.KEYUP:
            self._held_keys.discard(event.key)
        return frozenset()

    def is_held(self, action: str) -> bool:
        return any(action in self.map.actions_for_key(code) for code in self._held_keys)

    def held_actions(self) -> frozenset[str]:
        actions: set[str] = set()
        for code in self._held_keys:
            actions |= self.map.actions_for_key(code)
        return frozenset(actions)

    def reset(self) -> None:
        """Release everything (focus loss: we will not receive the KEYUP events)."""
        self._held_keys.clear()
