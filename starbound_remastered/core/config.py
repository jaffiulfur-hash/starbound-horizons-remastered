"""Typed, validated, persistent game configuration.

The configuration is stored as JSON in the user data directory. Loading never
crashes the game: unreadable or invalid values are logged and replaced by
defaults, and a corrupt file is moved aside so the user's data is not lost.
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from starbound_remastered.core.fileio import read_json, write_json_atomic

log = logging.getLogger(__name__)

CONFIG_VERSION = 1
CONFIG_FILENAME = "config.json"

QUALITY_LEVELS: tuple[str, ...] = ("low", "medium", "high", "ultra")
FPS_CHOICES: tuple[int, ...] = (30, 60, 75, 120, 144, 165, 240)
MSAA_CHOICES: tuple[int, ...] = (0, 2, 4, 8)
VISUAL_STYLES: tuple[str, ...] = ("astronomical", "cinematic")
#: Individual graphics settings (SHR-020). Each is "auto" (follows the quality preset) or a quality level of
#: its own; any that isn't "auto" makes the preset read "Custom". ``DisplayConfig.level`` resolves them.
DETAIL_SETTINGS: dict[str, tuple[str, str]] = {
    # field: (label, what it changes)
    "shadow_quality": ("Shadow resolution", "Shadow cascades and their map size on the Moon"),
    "terrain_detail": ("Terrain detail", "How finely the Moon's terrain and planet ground are split near you"),
    "star_density": ("Star density", "Faintest star drawn and the Milky Way's resolution"),
    "texture_quality": ("Texture resolution", "Planet, ground and Earth map sizes"),
    "anisotropy": ("Anisotropic filtering", "Sharpness of ground textures at grazing angles"),
    "atmosphere": ("Atmospheric scattering", "Rayleigh and Mie scattering samples in atmospheres"),
    "effects": ("Volumetric effects", "Stellar-wind particles, space dust, warp streaks, and exhaust and boot dust"),
    "lensing": ("Gravitational lensing", "Ray integration around black holes (Low: first-order bending only)"),
    "view_distance": ("View distance", "How far small bodies, rocks and terrain detail are kept"),
}
DETAIL_CHOICES: tuple[str, ...] = ("auto", "low", "medium", "high", "ultra")
HDR_BUFFERS: tuple[str, ...] = ("full", "compact")


def detail(config: Any, setting: str) -> str:
    """The quality level in effect for one of ``DETAIL_SETTINGS`` on any display config (one without the
    individual settings follows its ``quality``)."""
    value = getattr(config, setting, "auto")
    return getattr(config, "quality", "high") if value == "auto" else value


VACUUM_MODES: tuple[str, ...] = ("realistic", "cinematic")
RESOLUTIONS: tuple[tuple[int, int], ...] = ((1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3840, 2160))
TOUCH_CONTROL_MODES: tuple[str, ...] = ("auto", "on", "off")
TOUCH_HANDS: tuple[str, ...] = ("right", "left")
TOUCH_SIZES: dict[str, float] = {"small": 0.85, "medium": 1.0, "large": 1.2}
TOUCH_STICK_MODES: tuple[str, ...] = ("point", "classic")

#: Actions the player may rebind in the settings menu, in display order.
REBINDABLE_ACTIONS: tuple[str, ...] = (
    "thrust",
    "reverse",
    "rotate_left",
    "rotate_right",
    "brake",
    "mine",
    "fire",
    "evade",
    "interact",
    "hail",
    "journal",
    "map",
    "jump",
    "story_jump",
    "repair",
    "inventory",
    "pause",
    "leap",
    "sprint",
    "warp",
    "cruise",
    "flight_assist",
    "scanner",
    "chat",
    "pitch_up",
    "pitch_down",
    "roll_left",
    "roll_right",
    "strafe_up",
    "strafe_down",
    "strafe_left",
    "strafe_right",
    "time_warp_up",
    "time_warp_down",
    "target_next",
    "hold_mode",
    "camera_view",
    "landing_gear",
    "eva",
    "flashlight",
    "telescope",
    "autoland",
    "sol_mine",
    "sol_dock",
    "frontier",
    "mining_site",
)

#: Actions used only on foot, and only in flight. A key may drive one of each (space: mining laser in
#: flight, jump on foot); actions used in both places (walking keys, interact, pause...) stay exclusive.
FOOT_ACTIONS: tuple[str, ...] = ("leap", "sprint", "flashlight")
FLIGHT_ONLY_ACTIONS: tuple[str, ...] = ("brake", "mine", "fire", "evade", "hail", "jump", "story_jump", "repair", "warp", "cruise",
                                        "flight_assist", "scanner", "chat", "mining_site")
#: Six-degree-of-freedom flight in the Solar System only (``scenes.solflight``). Sol doesn't use the planar
#: flight's weapons, mining, hails, cruise, scanner or chat, nor ``interact`` while flying, so these keys may
#: double up with those (and with the on-foot keys).
SOL_ACTIONS: tuple[str, ...] = ("pitch_up", "pitch_down", "roll_left", "roll_right", "strafe_up", "strafe_down",
                                "strafe_left", "strafe_right", "time_warp_up", "time_warp_down", "target_next",
                                "hold_mode", "camera_view", "landing_gear", "eva", "telescope", "autoland",
                                "sol_mine", "sol_dock", "frontier")
NOT_IN_SOL: tuple[str, ...] = ("mine", "fire", "evade", "hail", "cruise", "scanner", "chat", "interact", "story_jump")


def exclusive_group(action: str) -> tuple[str, ...]:
    """The actions that may not share a key with ``action``."""
    if action in SOL_ACTIONS:
        return tuple(a for a in REBINDABLE_ACTIONS if a not in FOOT_ACTIONS and a not in NOT_IN_SOL)
    sol = SOL_ACTIONS if action in NOT_IN_SOL or action in FOOT_ACTIONS else ()
    if action in FOOT_ACTIONS:
        return tuple(a for a in REBINDABLE_ACTIONS if a not in FLIGHT_ONLY_ACTIONS and a not in sol)
    if action in FLIGHT_ONLY_ACTIONS:
        return tuple(a for a in REBINDABLE_ACTIONS if a not in FOOT_ACTIONS and a not in sol)
    return tuple(a for a in REBINDABLE_ACTIONS if a not in sol)

ACTION_LABELS: dict[str, str] = {
    "thrust": "Thrust",
    "reverse": "Reverse thrust",
    "rotate_left": "Rotate left",
    "rotate_right": "Rotate right",
    "brake": "Brake",
    "mine": "Mining laser",
    "fire": "Fire cannon",
    "evade": "Evasive manoeuvre",
    "interact": "Land / dock / interact",
    "hail": "Hail / contacts",
    "journal": "Journal",
    "map": "Navigation map",
    "jump": "Jump drive",
    "story_jump": "Story jump (straight to the current objective)",
    "repair": "Field repair",
    "inventory": "Inventory",
    "leap": "Jump (on foot)",
    "sprint": "Sprint (on foot)",
    "warp": "Warp drive",
    "cruise": "Cruise drive (open space)",
    "flight_assist": "Flight assist on/off",
    "scanner": "Particle scanner",
    "ui_drop": "Menu drop item",
    "pause": "Pause",
    "chat": "Chat (multiplayer)",
    "pitch_up": "Sol: pitch nose up",
    "pitch_down": "Sol: pitch nose down",
    "roll_left": "Sol: roll left",
    "roll_right": "Sol: roll right",
    "strafe_up": "Sol: thrusters up",
    "strafe_down": "Sol: thrusters down",
    "strafe_left": "Sol: thrusters left",
    "strafe_right": "Sol: thrusters right",
    "time_warp_up": "Sol: faster time",
    "time_warp_down": "Sol: slower time",
    "target_next": "Sol: next target",
    "hold_mode": "Sol: attitude hold mode",
    "camera_view": "Sol: camera view",
    "landing_gear": "Sol: landing gear up/down",
    "eva": "Sol: go outside / climb aboard",
    "flashlight": "Helmet lamp (on foot)",
    "telescope": "Sol: telescope",
    "autoland": "Six-axis flight: autoland",
    "sol_mine": "Six-axis flight: mining laser",
    "frontier": "Lunar Frontier: missions, sites and the base",
    "sol_dock": "Six-axis flight: dock at a depot / anchor or collect a mining rig",
    "mining_site": "Course to the nearest mining site (press again for the next)",
    "ui_up": "Menu up",
    "ui_down": "Menu down",
    "ui_left": "Menu left",
    "ui_right": "Menu right",
    "ui_confirm": "Menu confirm",
    "ui_back": "Menu back",
    "toggle_fullscreen": "Toggle fullscreen",
    "toggle_debug": "Toggle diagnostics",
    "photo": "Photo mode",
}

DEFAULT_BINDINGS: dict[str, list[str]] = {
    "thrust": ["w", "up"],
    "reverse": ["s", "down"],
    "rotate_left": ["a", "left"],
    "rotate_right": ["d", "right"],
    "brake": ["left shift", "x"],
    "mine": ["space", "f"],
    "fire": ["g", "left ctrl"],
    "evade": ["q"],
    "interact": ["e"],
    "hail": ["h"],
    "journal": ["j"],
    "map": ["m"],
    "jump": ["k"],
    "story_jump": ["b"],
    "repair": ["r"],
    "inventory": ["i", "tab"],
    "pause": ["escape", "p"],
    "leap": ["space"],
    "sprint": ["left shift"],
    "warp": ["v"],
    "cruise": ["c"],
    "flight_assist": ["z"],
    "scanner": ["n"],
    "chat": ["return", "t"],
    "pitch_up": ["g"],
    "pitch_down": ["t"],
    "roll_left": ["q"],
    "roll_right": ["e"],
    "strafe_up": ["space"],
    "strafe_down": ["left ctrl"],
    "strafe_left": ["c"],
    "strafe_right": ["b"],
    "time_warp_up": ["."],
    "time_warp_down": [","],
    "target_next": ["l"],
    "hold_mode": ["o"],
    "camera_view": ["f"],
    "landing_gear": ["u"],
    "eva": ["y"],
    "flashlight": ["l"],
    "telescope": ["h"],
    "autoland": ["n"],
    "sol_mine": ["1", "right ctrl"],
    "sol_dock": ["2", "return"],
    "frontier": ["4"],
    "mining_site": ["3"],
    "ui_up": ["up", "w"],
    "ui_down": ["down", "s"],
    "ui_left": ["left", "a"],
    "ui_right": ["right", "d"],
    "ui_confirm": ["return", "space"],
    "ui_back": ["escape", "backspace"],
    "ui_drop": ["x", "delete"],
    "toggle_fullscreen": ["f11"],
    "toggle_debug": ["f3"],
    "photo": ["f12"],
}

MAX_KEYS_PER_ACTION = 2


@dataclass
class DisplayConfig:
    """Window and 3D graphics settings."""

    width: int = 1600  # window size when windowed (fullscreen uses the desktop resolution)
    height: int = 900
    fullscreen: bool = False
    #: Fullscreen resolution: 0 draws at the screen's own resolution; else the height the game draws at, with the
    #: width following the screen's shape, and the image stretched to fill the screen (cheaper on high-DPI screens).
    fullscreen_height: int = 0
    vsync: bool = True
    fps_cap: int = 144
    background_fps: int = 10
    msaa: int = 4  # multisample anti-aliasing: 0, 2, 4 or 8 samples
    render_scale: float = 1.0  # 3D resolution relative to the window (0.5 to 1.0); the interface stays sharp
    bloom: bool = True
    bloom_strength: float = 0.6
    fov: float = 62.0  # vertical field of view of the hovering camera, degrees
    ui_scale: float = 1.0
    camera_shake: bool = True
    quality: str = "high"
    hd_textures: bool = True  # use the high-resolution texture pack when it is installed
    ray_tracing: bool = False  # sun shadows and reflections on RTX and similar cards (gfx/raytrace.py)
    show_fps: bool = False
    #: "cinematic" (the default since the cinematic upgrade): skies like long-exposure photographs of the Milky Way (the real catalogue sky in the Solar
    #: System, brought out like a long exposure), film lens effects and grade, light shafts, and depth of field
    #: and motion blur in cutscenes; "astronomical": the real sky by magnitude, eye adaptation, no lens flare,
    #: restrained bloom. A settings file keeps the style it was saved with.
    visual_style: str = "cinematic"
    #: Cinematic-style effects, each its own switch (they do nothing in the astronomical style).
    film_grain: bool = True  # fine animated grain over the image
    light_shafts: bool = True  # god rays from a star past planets, ships and rocks
    motion_blur: bool = True  # camera motion blur in cutscenes and on the title screen
    depth_of_field: bool = True  # focus on a cutscene's subject (and the title's ship)
    letterbox: bool = False  # 2.39:1 bars over the flight view
    #: Eye adaptation in space: the exposure follows the scene's brightness (else it stays dark-adapted).
    eye_adaptation: bool = True
    #: Exposure compensation, in stops, on top of the adaptation (or of the dark-adapted eye without it).
    exposure_ev: float = 0.0
    #: How fast the eye adapts, relative to the human eye's (0.25-4).
    adaptation_speed: float = 1.0
    #: HDR render buffers: "full" 16-bit float RGBA, or "compact" packed 11/11/10-bit float (half the memory
    #: and bandwidth, slight colour banding in smooth gradients). The pipeline is HDR either way.
    hdr_buffers: str = "full"
    #: Individual settings (``DETAIL_SETTINGS``): "auto" follows ``quality``.
    shadow_quality: str = "auto"
    terrain_detail: str = "auto"
    star_density: str = "auto"
    texture_quality: str = "auto"
    anisotropy: str = "auto"
    atmosphere: str = "auto"
    effects: str = "auto"
    lensing: str = "auto"
    view_distance: str = "auto"

    def level(self, setting: str) -> str:
        """The quality level in effect for one of ``DETAIL_SETTINGS`` (its own, or the preset's)."""
        value = getattr(self, setting)
        return self.quality if value == "auto" else value

    @property
    def custom(self) -> bool:
        """True when any individual setting overrides the preset (the menu shows "Custom")."""
        return any(getattr(self, k) != "auto" for k in DETAIL_SETTINGS)

    def apply_preset(self, quality: str) -> None:
        """Choose a preset: every individual setting follows it again."""
        self.quality = quality
        for k in DETAIL_SETTINGS:
            setattr(self, k, "auto")


@dataclass
class AudioConfig:
    """Volume levels, 0-1: music, effects, ambience and the interface are each scaled by the master volume
    (SH-018; ambience and interface since 1.16). ``content.sounds`` says which sound follows which."""

    master_volume: float = 0.8
    music_volume: float = 0.6
    sfx_volume: float = 0.8
    ambience_volume: float = 0.8
    ui_volume: float = 0.8
    #: Sound in vacuum (SHR-019): "realistic" hears only what reaches the ship or suit through its structure
    #: (and the cockpit's sensor tones for what happens outside); "cinematic" hears everything, as in 1.4.
    vacuum: str = "realistic"


@dataclass
class GameplayConfig:
    """Gameplay preferences."""

    pause_on_focus_loss: bool = True
    camera_lookahead: bool = True
    #: Flight controls: "mouse" (point-and-click orders and an orbit camera) or "classic" (keys only, chase camera).
    flight_controls: str = "mouse"
    #: On-screen touch controls (SHM-004): "auto" shows them on touch devices until a key is used.
    touch_controls: str = "auto"
    touch_hand: str = "right"
    touch_size: str = "medium"
    touch_stick: str = "point"  # "point": point to steer; "classic": turn and thrust like the keys
    #: Controls the player dragged to new places (SHM-005): layout ("flight", "surface") -> control
    #: ("stick", or a button's action) -> [dx, dy] in game pixels, for right-handed play.
    touch_layout: dict[str, dict[str, list[int]]] = field(default_factory=dict)


@dataclass
class NetworkConfig:
    """Multiplayer: the last server and pilot name (never the password)."""

    server: str = "127.0.0.1"
    pilot: str = ""
    #: "off" (plain TCP: only for this PC or a trusted LAN) or "on" (TLS, verified against the system's
    #: certificate authorities, or ``ca_file`` for a server with its own self-signed certificate).
    tls: str = "off"
    ca_file: str = ""
    #: The private update server's link, with its key (``net.updates``); empty: the game never looks for updates.
    update_link: str = ""


@dataclass
class ControlsConfig:
    """Keyboard bindings: action name → list of pygame key names."""

    bindings: dict[str, list[str]] = field(default_factory=lambda: copy.deepcopy(DEFAULT_BINDINGS))


@dataclass
class Config:
    """Root configuration object."""

    version: int = CONFIG_VERSION
    display: DisplayConfig = field(default_factory=DisplayConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    gameplay: GameplayConfig = field(default_factory=GameplayConfig)
    controls: ControlsConfig = field(default_factory=ControlsConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "Config":
        """Build a config from untrusted data, repairing any invalid values."""
        cfg = cls()
        if not isinstance(data, dict):
            log.warning("Config root is not an object; using defaults")
            return cfg
        _load_section(cfg.display, data.get("display"), _DISPLAY_RULES)
        _load_section(cfg.audio, data.get("audio"), _AUDIO_RULES)
        audio = data.get("audio")
        if isinstance(audio, dict) and "sfx_volume" in audio:
            # A config from before the ambience and interface volumes: they were part of the effects volume,
            # so they start where the player had set it and the mix doesn't change.
            for key in ("ambience_volume", "ui_volume"):
                if key not in audio:
                    setattr(cfg.audio, key, cfg.audio.sfx_volume)
        gameplay = data.get("gameplay")
        if isinstance(gameplay, dict):
            cfg.gameplay.touch_layout = _load_touch_layout(gameplay.get("touch_layout"))
            gameplay = {k: v for k, v in gameplay.items() if k != "touch_layout"}
        _load_section(cfg.gameplay, gameplay, _GAMEPLAY_RULES)
        _load_section(cfg.network, data.get("network"), _NETWORK_RULES)
        cfg.controls.bindings = _load_bindings(
            (data.get("controls") or {}).get("bindings") if isinstance(data.get("controls"), dict) else None
        )
        return cfg

    def copy(self) -> "Config":
        return copy.deepcopy(self)


# --- validation -----------------------------------------------------------------

@dataclass(frozen=True)
class Rule:
    """Validation rule: expected type plus an optional clamp range or allowed set."""

    type: type
    range: tuple[float, float] | None = None
    choices: tuple[Any, ...] | None = None

FLIGHT_CONTROL_MODES: tuple[str, ...] = ("mouse", "classic")

_DISPLAY_RULES: dict[str, Rule] = {
    "width": Rule(int, range=(640, 7680)),
    "height": Rule(int, range=(360, 4320)),
    "fullscreen": Rule(bool),
    "fullscreen_height": Rule(int, range=(0, 8640)),
    "vsync": Rule(bool),
    "fps_cap": Rule(int, choices=FPS_CHOICES),
    "background_fps": Rule(int, range=(1, 30)),
    "msaa": Rule(int, choices=MSAA_CHOICES),
    "render_scale": Rule(float, range=(0.5, 1.0)),
    "bloom": Rule(bool),
    "bloom_strength": Rule(float, range=(0.0, 1.5)),
    "fov": Rule(float, range=(45.0, 90.0)),
    "ui_scale": Rule(float, range=(0.75, 1.5)),
    "camera_shake": Rule(bool),
    "hd_textures": Rule(bool),
    "ray_tracing": Rule(bool),
    "quality": Rule(str, choices=QUALITY_LEVELS),
    "show_fps": Rule(bool),
    "visual_style": Rule(str, choices=VISUAL_STYLES),
    "eye_adaptation": Rule(bool),
    "exposure_ev": Rule(float, range=(-3.0, 3.0)),
    "adaptation_speed": Rule(float, range=(0.25, 4.0)),
    "hdr_buffers": Rule(str, choices=HDR_BUFFERS),
    "film_grain": Rule(bool),
    "light_shafts": Rule(bool),
    "motion_blur": Rule(bool),
    "depth_of_field": Rule(bool),
    "letterbox": Rule(bool),
    **{k: Rule(str, choices=DETAIL_CHOICES) for k in DETAIL_SETTINGS},
}
_AUDIO_RULES: dict[str, Rule] = {
    "master_volume": Rule(float, range=(0.0, 1.0)),
    "music_volume": Rule(float, range=(0.0, 1.0)),
    "sfx_volume": Rule(float, range=(0.0, 1.0)),
    "ambience_volume": Rule(float, range=(0.0, 1.0)),
    "ui_volume": Rule(float, range=(0.0, 1.0)),
    "vacuum": Rule(str, choices=VACUUM_MODES),
}
_GAMEPLAY_RULES: dict[str, Rule] = {
    "pause_on_focus_loss": Rule(bool),
    "camera_lookahead": Rule(bool),
    "flight_controls": Rule(str, choices=FLIGHT_CONTROL_MODES),
    "touch_controls": Rule(str, choices=TOUCH_CONTROL_MODES),
    "touch_hand": Rule(str, choices=TOUCH_HANDS),
    "touch_size": Rule(str, choices=tuple(TOUCH_SIZES)),
    "touch_stick": Rule(str, choices=TOUCH_STICK_MODES),
}

TLS_MODES: tuple[str, ...] = ("off", "on")
_NETWORK_RULES: dict[str, Rule] = {
    "server": Rule(str),
    "pilot": Rule(str),
    "tls": Rule(str, choices=TLS_MODES),
    "ca_file": Rule(str),
    "update_link": Rule(str),
}


def _coerce(value: Any, rule: Rule) -> Any:
    """Return a valid value for ``rule`` or raise ``ValueError``."""
    expected = rule.type
    if expected is bool:
        if not isinstance(value, bool):
            raise ValueError("expected boolean")
        return value
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            raise ValueError("expected integer")
        value = int(value)
    elif expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("expected number")
        value = float(value)
    elif expected is str:
        if not isinstance(value, str):
            raise ValueError("expected string")
    if rule.range is not None:
        lo, hi = rule.range
        value = expected(max(lo, min(hi, value)))
    if rule.choices is not None and value not in rule.choices:
        raise ValueError(f"must be one of {list(rule.choices)}")
    return value


def _load_section(target: Any, data: Any, rules: dict[str, Rule]) -> None:
    if data is None:
        return
    if not isinstance(data, dict):
        log.warning("Config section %s is not an object; using defaults", type(target).__name__)
        return
    for key, value in data.items():
        if key not in rules:
            log.info("Ignoring unknown config key %s.%s", type(target).__name__, key)
            continue
        try:
            setattr(target, key, _coerce(value, rules[key]))
        except ValueError as exc:
            log.warning("Invalid config value %s.%s=%r (%s); keeping default", type(target).__name__, key, value, exc)


TOUCH_LAYOUT_NAMES: tuple[str, ...] = ("flight", "surface")


def _load_touch_layout(data: Any) -> dict[str, dict[str, list[int]]]:
    """Moved touch controls: only known layouts, and pairs of whole numbers no larger than the view."""
    layouts: dict[str, dict[str, list[int]]] = {}
    if data is None:
        return layouts
    if not isinstance(data, dict):
        log.warning("Config gameplay.touch_layout is not an object; using the standard layout")
        return layouts
    for name, moves in data.items():
        if name not in TOUCH_LAYOUT_NAMES or not isinstance(moves, dict):
            log.info("Ignoring touch layout %r", name)
            continue
        cleaned: dict[str, list[int]] = {}
        for control, offset in moves.items():
            if (isinstance(control, str) and isinstance(offset, list) and len(offset) == 2
                    and all(isinstance(v, int) and not isinstance(v, bool) for v in offset)):
                cleaned[control] = [max(-MAX_VIEW_WIDTH, min(MAX_VIEW_WIDTH, v)) for v in offset]
            else:
                log.warning("Invalid offset for touch control %s.%s; ignoring it", name, control)
        if cleaned:
            layouts[name] = cleaned
    return layouts


def _load_bindings(data: Any) -> dict[str, list[str]]:
    bindings = copy.deepcopy(DEFAULT_BINDINGS)
    if data is None:
        return bindings
    if not isinstance(data, dict):
        log.warning("Config controls.bindings is not an object; using defaults")
        return bindings
    for action, keys in data.items():
        if action not in DEFAULT_BINDINGS:
            log.info("Ignoring binding for unknown action %r", action)
            continue
        if not isinstance(keys, list) or not all(isinstance(k, str) for k in keys):
            log.warning("Invalid key list for action %r; keeping default", action)
            continue
        cleaned = [k.strip().lower() for k in keys if k.strip()][:MAX_KEYS_PER_ACTION]
        bindings[action] = cleaned
    return bindings


# --- persistence ----------------------------------------------------------------


def config_path(data_dir: str | os.PathLike[str]) -> Path:
    return Path(data_dir) / CONFIG_FILENAME


def default_config(platform=None) -> Config:  # type: ignore[no-untyped-def]
    """A fresh config with the platform's first-run defaults (SHM-001)."""
    from starbound_remastered.platform import current

    config = Config()
    (platform or current()).apply_first_run_defaults(config)
    return config


def load_config(path: str | os.PathLike[str], platform=None) -> Config:  # type: ignore[no-untyped-def]
    """Load configuration from ``path``; never raises for bad file contents.

    Without a usable file the platform's defaults apply (``platform`` defaults to the current one).
    """
    path = Path(path)
    if not path.exists():
        log.info("No config at %s; using defaults", path)
        return default_config(platform)
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        backup = path.with_suffix(".corrupt.json")
        log.error("Could not read config %s (%s); moving it to %s and using defaults", path, exc, backup)
        try:
            os.replace(path, backup)
        except OSError:
            log.exception("Could not move corrupt config aside")
        return default_config(platform)
    version = data.get("version") if isinstance(data, dict) else None
    if version != CONFIG_VERSION:
        log.info("Config version %r differs from %d; values will be validated and upgraded", version, CONFIG_VERSION)
    return Config.from_dict(data)


def save_config(config: Config, path: str | os.PathLike[str]) -> bool:
    """Persist configuration atomically. Returns ``False`` (and logs) on failure."""
    try:
        config.version = CONFIG_VERSION
        write_json_atomic(path, config.to_dict())
        log.debug("Saved config to %s", path)
        return True
    except OSError:
        log.exception("Failed to save config to %s", path)
        return False
