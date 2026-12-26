"""A station's hangar bay in 3D: the backdrop of the docked screen.

A long deck with ribbed walls, a ceiling of light panels and an open bay door at +X that looks out
on the system (the star and, if the station orbits one, its host world). The player's ship sits on
a lit landing pad in the middle while a camera slowly circles it. Everything is built from
``meshes`` primitives and drawn with the shared renderer; the station kind sets the trim colour.

World layout (hangar units, one unit = one ship-model unit): the deck is the plane y = 0, the pad is
centred on the origin, the bay door is the +X wall.
"""

from __future__ import annotations

import math
from typing import Any

from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.gfx.camera import FrameView, look_view
from starbound_remastered.gfx.meshes import DARK_METAL, GLOW, METAL, PAINT, MeshData, box, cylinder, torus
from starbound_remastered.ui.theme import PALETTE, lerp_color, linear

HALF_LENGTH = 74.0   # along X; the bay door is at +X
HALF_WIDTH = 62.0    # along Z
HEIGHT = 38.0
RIB_SPACING = 12.4
PAD_RADIUS = 19.0
SHIP_SCALE = 1.4
SHIP_HEIGHT = 3.2    # the ship rests on its landing struts above the pad
DOOR_HALF_WIDTH = 44.0
DOOR_TOP = 29.0
DOOR_BOTTOM = 1.2
CAMERA_DISTANCE = 56.0
CAMERA_FOV = 50.0
ORBIT_SPEED = 0.028  # radians per second: one lap in about four minutes

DECK: meshes.Material = (0.35, 0.62, 0.0)
WALL: meshes.Material = (0.25, 0.55, 0.0)
LAMP: meshes.Material = (0.0, 0.4, 1.0)


def _ribs() -> list[float]:
    """X positions of the wall ribs."""
    count = int(HALF_LENGTH * 2 / RIB_SPACING)
    return [-HALF_LENGTH + i * RIB_SPACING for i in range(1, count + 1) if -HALF_LENGTH + i * RIB_SPACING < HALF_LENGTH - 2]


def _trim(kind: str) -> tuple[int, int, int]:
    return meshes.STATION_TRIMS.get(kind, (120, 200, 220))


# Meshes -------------------------------------------------------------------------------------------------
def structure() -> MeshData:
    """Deck, walls, ceiling, ribs, pipes, the door frame and props. Ceiling lamps are emissive (white)."""
    deck, plate, wall = linear((54, 60, 72)), linear((74, 82, 96)), linear((66, 74, 88))
    panel, rib, dark = linear((84, 92, 108)), linear((128, 136, 150)), linear((30, 34, 44))
    ceiling, lamp, pipe = linear((40, 44, 54)), linear((255, 250, 240)), linear((150, 120, 80))
    L, W, H = HALF_LENGTH, HALF_WIDTH, HEIGHT
    m = MeshData()
    # Deck with plating seams.
    m.merge(box(L * 2, 1.0, W * 2, deck, DECK).moved(dy=-0.5))
    z = -W + 8.0
    while z < W:
        m.merge(box(L * 2, 0.06, 0.3, plate, DECK).moved(dy=0.03, dz=z))
        z += 8.0
    x = -L + 8.0
    while x < L:
        m.merge(box(0.3, 0.06, W * 2, plate, DECK).moved(dx=x, dy=0.03))
        x += 8.0
    # Side walls with raised panels, the back wall, the ceiling.
    for s in (1, -1):
        m.merge(box(L * 2, H, 1.0, wall, WALL).moved(dy=H / 2, dz=s * (W + 0.5)))
        for i in range(int(L * 2 / RIB_SPACING) + 1):
            px = -L + 6.2 + i * RIB_SPACING
            if px > L - 4:
                break
            for row, (y0, h) in enumerate(((4.0, 9.0), (14.5, 9.0))):
                shade = panel if (i + row) % 2 else wall
                m.merge(box(RIB_SPACING - 3.6, h, 0.4, shade, WALL).moved(dx=px, dy=y0 + h / 2, dz=s * (W - 0.2)))
        # Pipes along the wall.
        for y in (25.5, 27.0):
            m.merge(cylinder(0.55, L * 2, 10, pipe, METAL).moved(dx=-L, dy=y, dz=s * (W - 1.6)))
    m.merge(box(1.0, H, W * 2, wall, WALL).moved(dx=-L - 0.5, dy=H / 2))
    for i in range(5):  # big panels on the back wall
        pz = -W + 10 + i * (W * 2 - 20) / 4
        m.merge(box(0.5, 16.0, 14.0, panel if i % 2 else wall, WALL).moved(dx=-L + 0.2, dy=12.0, dz=pz))
    m.merge(box(L * 2, 1.0, W * 2, ceiling, WALL).moved(dy=H + 0.5))
    # Ribs: columns on both walls joined by a ceiling beam, with knee braces.
    ribs = _ribs()
    for x in ribs:
        for s in (1, -1):
            m.merge(box(2.4, H, 2.4, rib, METAL).moved(dx=x, dy=H / 2, dz=s * (W - 1.2)))
            m.merge(box(2.6, 1.2, 2.6, dark, DARK_METAL).moved(dx=x, dy=0.6, dz=s * (W - 1.2)))
            m.merge(box(2.0, 1.6, 9.0, rib, METAL).moved(dx=x, dy=H - 4.2, dz=s * (W - 5.2), roll=-s * 0.7))
        m.merge(box(2.4, 2.2, W * 2, rib, METAL).moved(dx=x, dy=H - 1.1))
    # Ceiling lamps between the ribs.
    for x in [(a + b) / 2 for a, b in zip([-L] + ribs, ribs + [L])]:
        for z in (-18.0, 0.0, 18.0):
            m.merge(box(7.0, 0.5, 1.6, lamp, LAMP).moved(dx=x, dy=H - 0.2, dz=z))
    # The bay door frame (+X): lintel, jambs, sill, and the retracted door leaves above.
    frame = linear((96, 104, 118))
    m.merge(box(2.0, H - DOOR_TOP, W * 2, wall, WALL).moved(dx=L + 1.0, dy=(H + DOOR_TOP) / 2))
    for s in (1, -1):
        side = W - DOOR_HALF_WIDTH
        m.merge(box(2.0, H, side, wall, WALL).moved(dx=L + 1.0, dy=H / 2, dz=s * (DOOR_HALF_WIDTH + side / 2)))
        m.merge(box(3.0, DOOR_TOP, 1.6, frame, METAL).moved(dx=L + 0.4, dy=DOOR_TOP / 2,
                                                         dz=s * (DOOR_HALF_WIDTH + 0.8)))
    m.merge(box(3.0, 1.6, DOOR_HALF_WIDTH * 2 + 3.2, frame, METAL).moved(dx=L + 0.4, dy=DOOR_TOP + 0.8))
    m.merge(box(3.0, DOOR_BOTTOM, DOOR_HALF_WIDTH * 2, frame, METAL).moved(dx=L + 0.4, dy=DOOR_BOTTOM / 2))
    for i in range(3):
        m.merge(box(1.2, 1.4, DOOR_HALF_WIDTH * 2, dark, DARK_METAL).moved(dx=L - 1.2 - i * 1.4,
                                                                           dy=DOOR_TOP + 2.4 + i * 1.6))
    # Pad: a raised disc with a darker centre and radial markings.
    pad, pad_dark, mark = linear((92, 100, 116)), linear((42, 46, 56)), linear((210, 214, 220))
    m.merge(cylinder(PAD_RADIUS, 0.5, 48, pad, DECK).moved(pitch=math.pi / 2))
    m.merge(cylinder(PAD_RADIUS - 3.2, 0.56, 48, pad_dark, DECK).moved(pitch=math.pi / 2))
    for i in range(12):
        a = i * math.pi / 6
        rr = PAD_RADIUS - 1.6
        m.merge(box(2.6, 0.08, 0.5, mark, PAINT).moved(dx=math.cos(a) * rr, dy=0.52, dz=math.sin(a) * rr, yaw=-a))
    # Landing struts under the ship.
    for sx, sz in ((5.0, 0.0), (-7.0, 5.6), (-7.0, -5.6)):
        m.merge(cylinder(0.32, SHIP_HEIGHT - 0.2, 8, dark, DARK_METAL).moved(pitch=math.pi / 2, dx=sx, dy=0.5,
                                                                             dz=sz))
        m.merge(cylinder(1.1, 0.35, 12, dark, DARK_METAL).moved(pitch=math.pi / 2, dx=sx, dy=0.55, dz=sz))
    # Props: crate stacks, fuel tanks, a service gantry.
    crate_a, crate_b = linear((150, 110, 64)), linear((70, 96, 120))
    for (cx, cz, n) in ((-56.0, 50.0, 3), (-46.0, 53.0, 2), (-60.0, -48.0, 2), (40.0, 52.0, 2), (-26.0, -54.0, 1), (10.0, -55.0, 2)):
        for k in range(n):
            col = crate_a if (k + int(cx)) % 2 else crate_b
            m.merge(box(5.0, 4.0, 5.0, col, PAINT).moved(dx=cx + (k % 2) * 5.6, dy=2.0 + (k // 2) * 4.05,
                                                        dz=cz, yaw=0.08 * k))
    tank = linear((200, 204, 212))
    for tz in (-54.0, -47.0):
        m.merge(cylinder(3.0, 14.0, 24, tank, PAINT).moved(pitch=math.pi / 2, dx=44.0, dz=tz))
        m.merge(cylinder(3.2, 0.8, 24, dark, DARK_METAL).moved(pitch=math.pi / 2, dx=44.0, dy=10.0, dz=tz))
    for s in (1, -1):
        m.merge(box(1.4, 22.0, 1.4, rib, METAL).moved(dx=-52.0, dy=11.0, dz=s * 24.0))
    m.merge(box(2.0, 1.6, 50.0, rib, METAL).moved(dx=-52.0, dy=22.6))
    m.merge(box(3.4, 2.2, 3.4, dark, DARK_METAL).moved(dx=-52.0, dy=20.8, dz=-12.0))
    m.merge(cylinder(0.12, 9.0, 6, dark, DARK_METAL).moved(pitch=-math.pi / 2, dx=-52.0, dy=19.8, dz=-12.0))
    return m


def trim() -> MeshData:
    """Emissive strips in the station's colour (drawn with the trim emissive colour)."""
    L, W = HALF_LENGTH, HALF_WIDTH
    c = (1.0, 1.0, 1.0)
    m = MeshData()
    m.merge(torus(PAD_RADIUS - 0.8, 0.22, 96, 8, c, GLOW).moved(dy=0.56))
    m.merge(torus(PAD_RADIUS - 3.4, 0.12, 96, 6, c, GLOW).moved(dy=0.6))
    for s in (1, -1):
        m.merge(box(L * 2, 0.35, 0.25, c, GLOW).moved(dy=2.4, dz=s * (W - 0.1)))
        m.merge(box(L * 2, 0.25, 0.25, c, GLOW).moved(dy=24.2, dz=s * (W - 0.1)))
    m.merge(box(0.25, 0.35, W * 2, c, GLOW).moved(dx=-L + 0.1, dy=2.4))
    # Guide lights on the deck from the pad to the bay door.
    for i in range(7):
        x = PAD_RADIUS + 3.0 + i * 5.6
        for z in (-8.0, 8.0):
            m.merge(box(2.2, 0.12, 0.5, c, GLOW).moved(dx=x, dy=0.06, dz=z))
    return m


def hazard() -> MeshData:
    """Amber hazard stripes and lamps around the bay door."""
    L = HALF_LENGTH
    amber, black = linear((246, 168, 56)), linear((20, 20, 24))
    m = MeshData()
    n = 18
    width = DOOR_HALF_WIDTH * 2 / n
    for i in range(n):
        z = -DOOR_HALF_WIDTH + (i + 0.5) * width
        col = amber if i % 2 else black
        m.merge(box(4.0, 0.08, width, col, (0.0, 0.6, 0.0)).moved(dx=L - 3.0, dy=0.05, dz=z, yaw=0.0))
    for s in (1, -1):
        for y in (4.0, 12.0, 20.0):
            m.merge(box(0.6, 1.0, 0.6, (1.0, 1.0, 1.0), GLOW).moved(dx=L - 1.2, dy=y, dz=s * (DOOR_HALF_WIDTH + 0.8)))
    return m


# The view ----------------------------------------------------------------------------------------------
class HangarView:
    """Draws the hangar. ``kind`` (a station kind) picks the trim colour; ``star`` and ``planet``
    are what the open bay door looks out on: ``star`` is ``(core, glow)`` palette names, ``planet``
    is ``(profile, seed)`` or ``None``."""

    def __init__(self, kind: str = "trade_hub", seed: int = 0, star: tuple[str, str] = ("gold", "amber"),
                 planet: tuple[Any, int] | None = None) -> None:
        self.kind = kind
        self.seed = seed
        self.star = star
        self.planet = planet
        self.trim_color = linear(_trim(kind))
        self.view: FrameView | None = None

    def camera(self, t: float, size: tuple[int, int], shift: float = 0.0) -> FrameView:
        """The orbiting camera. ``shift`` moves the ship sideways on screen (-1..1 of the half-width)."""
        yaw = math.pi + 0.55 + t * ORBIT_SPEED
        pitch = 0.26 + 0.05 * math.sin(t * 0.11)
        d = CAMERA_DISTANCE + 3.0 * math.sin(t * 0.07)
        focus = (0.0, SHIP_HEIGHT + 3.0, 0.0)
        eye = (focus[0] + math.cos(yaw) * math.cos(pitch) * d, focus[1] + math.sin(pitch) * d,
               focus[2] + math.sin(yaw) * math.cos(pitch) * d)
        # Aim beside the ship so it appears at ``shift`` across the screen.
        aspect = size[0] / max(1, size[1])
        lateral = -shift * math.tan(math.radians(CAMERA_FOV) / 2) * aspect * d
        right = (math.sin(yaw), 0.0, -math.cos(yaw))  # perpendicular to the view, horizontal
        target = (focus[0] + right[0] * lateral, focus[1] - 1.5, focus[2] + right[2] * lateral)
        return look_view(eye, target, CAMERA_FOV, size, near=0.5, far=40000.0)

    def draw(self, r: Any, t: float, size: tuple[int, int], shift: float = 0.0) -> FrameView:
        view = self.camera(t, size, shift)
        self.view = view
        inside_light = mathx.normalize((0.35, 1.0, 0.25))
        star_dir = mathx.normalize((0.92, 0.18, -0.35))
        r.begin(view, t, (star_dir, (3.0, 2.9, 2.7)), sky=(0.05, 0.056, 0.072), ground=(0.018, 0.018, 0.024))
        nebula = (("violet", "teal"), ("indigo", "nebula_pink"), ("teal_dark", "violet"), ("maroon", "indigo"))
        r.sky(view, self.seed, nebula[self.seed % len(nebula)], 1.1)
        # Outside the bay door: the system's star and the host world, lit by the star.
        r.star((star_dir[0] * 9000.0, star_dir[1] * 9000.0, star_dir[2] * 9000.0), 160.0, *self.star, self.seed)
        if self.planet is not None:
            profile, pseed = self.planet
            r.planet(profile, pseed, 900.0, (2300.0, -520.0, 420.0), t * 0.01, 0.3)
        # The hangar, lit from above.
        r.set_light(inside_light, (1.7, 1.62, 1.5))
        r.trace_shadows = False  # that light is the ceiling's: the roof must not block it
        r.set_env(0.45)  # indoors: the nebula only through the open bay
        r.model(r.model_mesh("hangar_structure", structure), mathx.IDENTITY,
                emissive=(3.0, 2.9, 2.7), emissive_gain=1.0, wear=0.45)
        pulse = 0.75 + 0.25 * math.sin(t * 1.6)
        r.model(r.model_mesh("hangar_trim", trim), mathx.IDENTITY, emissive=self.trim_color,
                emissive_gain=3.0 * pulse, wear=0.0)
        blink = 1.0 if int(t * 1.25) % 2 == 0 else 0.25
        r.model(r.model_mesh("hangar_hazard", hazard), mathx.IDENTITY, emissive=linear("amber"),
                emissive_gain=3.0 * blink, wear=0.3)
        # The ship, parked.
        bob = math.sin(t * 0.8) * 0.05
        ship = mathx.model(0.0, SHIP_HEIGHT + bob, 0.0, yaw=0.0, size=SHIP_SCALE)
        r.model(r.model_mesh("ship", meshes.player_ship), ship, emissive=linear((110, 210, 255)),
                emissive_gain=0.5, wear=0.12)
        self._glows(r, t, ship, blink)
        r.finish()
        return view

    def _glows(self, r: Any, t: float, ship: mathx.Mat4, blink: float) -> None:
        trim = self.trim_color
        L, W, H = HALF_LENGTH, HALF_WIDTH, HEIGHT
        # Idle engines.
        for nx, ny, nz in (*meshes.NOZZLES, meshes.CORE_NOZZLE):
            p = mathx.transform(ship, (nx - 0.3, ny, nz))[:3]
            r.glow(p, 2.0, linear((120, 200, 255)), 0.8 + 0.15 * math.sin(t * 7 + nz))
        # Navigation lights on the wing-tip pods (the fin strobes stay dark in the hangar).
        for name in ("starboard", "port"):
            pos, col = meshes.NAV_LIGHTS[name]
            p = mathx.transform(ship, pos)[:3]
            r.glow(p, 1.0, linear(col), 4.0 * (1.0 if int(t * 1.1 + (pos[2] > 0) * 0.5) % 2 == 0 else 0.15))
        # A chasing light around the pad ring.
        for i in range(3):
            a = t * 1.3 + i * 2 * math.pi / 3
            p = (math.cos(a) * (PAD_RADIUS - 0.8), 0.9, math.sin(a) * (PAD_RADIUS - 0.8))
            r.glow(p, 3.2, trim, 2.4)
        # Rim lights: the ceiling lamps' halo and wall strips.
        ribs = _ribs()
        warm = linear((255, 244, 225))
        for x in [(a + b) / 2 for a, b in zip([-L] + ribs, ribs + [L])]:
            for z in (-18.0, 0.0, 18.0):
                r.glow((x, H - 1.4, z), 7.5, warm, 0.22)
        for x in ribs:
            for s in (1, -1):
                r.glow((x, 2.4, s * (W - 1.0)), 4.0, trim, 0.9)
                r.glow((x, 24.2, s * (W - 1.0)), 3.0, trim, 0.6)
        # Hazard lamps by the door, blinking.
        amber = linear("amber")
        for s in (1, -1):
            for y in (4.0, 12.0, 20.0):
                r.glow((L - 1.6, y, s * (DOOR_HALF_WIDTH + 0.8)), 3.2, amber, 3.0 * blink)
        # The containment field across the bay door: faint edge lines and a shimmer.
        field = linear(lerp_color(PALETTE["sky"], PALETTE["white"], 0.3))
        shimmer = 0.25 + 0.1 * math.sin(t * 2.3)
        x = L + 0.2
        corners = [(x, DOOR_BOTTOM, -DOOR_HALF_WIDTH), (x, DOOR_TOP, -DOOR_HALF_WIDTH),
                   (x, DOOR_TOP, DOOR_HALF_WIDTH), (x, DOOR_BOTTOM, DOOR_HALF_WIDTH)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            r.beam(a, b, 0.6, field, shimmer * 3.0)
        for i in range(1, 6):
            y = DOOR_BOTTOM + (DOOR_TOP - DOOR_BOTTOM) * ((i / 6 + t * 0.03) % 1.0)
            r.beam((x, y, -DOOR_HALF_WIDTH), (x, y, DOOR_HALF_WIDTH), 0.25, field, shimmer * 0.5)
        # Dust motes drifting in the light.
        for i in range(60):
            a = i * 2.39996
            rr = 8.0 + (i * 37 % 40)
            y = (i * 7.3 + t * (0.4 + (i % 5) * 0.08)) % (H - 4) + 2.0
            p = (math.cos(a + t * 0.01) * rr, y, math.sin(a + t * 0.01) * rr * 0.9)
            r.glow(p, 0.18, warm, 0.6)
