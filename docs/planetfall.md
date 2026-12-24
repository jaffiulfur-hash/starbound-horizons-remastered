# Planetfall: landing anywhere on the planets of the galaxy

Status: **released in 1.6.0** (asked for on 2026-12-23, after 1.5.2); 1.6.1 fixed a rescue tow during the descent.
The user's choices: fly down seamlessly (the ship switches to the Solar System's six-axis flight near a
planet), keep every surface feature and spread it over the whole world, and build it all in one go.

## What changes for the player

Before: pressing E within 2 km of a planet played a descent cutscene and dropped the explorer into a
landing zone about 1.5 km across (a tile map built for the visit, one of eight per world), unrelated to the
planet drawn from orbit. Takeoff played another cutscene.

Now: flying down below **300 km** over a planet or moon that has ground (`ENTRY_ALTITUDE`, under the lowest
station orbit of 400 km) hands the ship to six-axis flight around that world, in place, with no cut: the
same keys keep flying it (W thrust, A/D yaw); pitch (G/T), roll (Q/E), translation, the hold modes, landing
gear and time warp join them, as in Sol. The world is one continuous sphere, the planet drawn from space
(the same height and colour function), and the ship can set down anywhere on it and the pilot can walk
anywhere. Climbing back above **360 km** (`EXIT_ALTITUDE`) hands the ship back to the galaxy's planar
flight.

* **Autoland** (N, `autoland`; E is roll in six-axis flight): the flight computer brakes the orbit away on
  the main engine (nose along the needed thrust, a stopping-distance guard so it never arrives fast),
  lowers the gear below 4 km, takes over on the hover hold from 450 m down at a gentle sink, and lets the
  ship settle on its pads. Any flight key hands control back. From 290 km on the test world (0.76 g, 8 bar)
  it touches down at 1.4 m/s about 8 minutes later with the hull untouched. **Limit:** it needs the RCS to
  hover, so it refuses on worlds above about 1.08 g ("LAND BY HAND"); a pilot can still land there on the
  main engine. An autopilot "Land" order flies to the world, and on reaching planetfall height carries on
  as the autoland.
* **The drives** wait for the climb out: in-system warp, the jump home and the interstellar drive answer
  "CLIMB OUT OF ORBIT FOR THE GALAXY'S DRIVES"; the Sol map and telescope (set up for the Milky Way's sky)
  likewise. The sky is the home galaxy's, as in the plane.
* **On foot** (Y, as in Sol): walking, the lope in low gravity, jumping, the helmet lamp; the suit's oxygen
  and battery; the world's hazards (heat, cold, radiation, corrosive or toxic air, pressure; lava, vents,
  storms and tremors) drain the suit as they did in the landing zones.
* **Features everywhere**: resource deposits to sample (the world's own deposits, by biome), structures to
  survey (ruins, wrecks, beacons from `content/structures.py`), vents and lava, scattered over the whole
  sphere by hashed cells, so the same spot always holds the same things. The suit's scanner (on the HUD,
  above the suit panel) gives the bearing and distance to the nearest unsurveyed structure within 25 km;
  E beside one surveys it. The suit's integrity bar shows the hazards' drain; it recharges within 22 m of
  the ship. Water deeper than 0.6 m can't be waded; shallower slows the walker.
* The story's and side quests' "land on" steps complete on touchdown (every touchdown, so a step that began
  after an earlier one still completes), samples go to the hold on boarding (science missions count them),
  structures go in the journal, as before; the first landing on each world is a journal entry worth 900.
* **Saves** keep the whole descent: the session, the walker and the suit, footprints and what was taken. A
  descent that can't be restored (its world gone from a changed galaxy) puts the ship back in orbit where it
  began, with a note, never losing the save.
* **Multiplayer** keeps the classic landing (the landing-zone scenes): a shared galaxy's server keeps every
  ship in the plane. Those scenes stay for it, and in single player they are no longer reached.

## How it is built

| Part | Where | What |
| --- | --- | --- |
| Planet shape | `sim/planet/shape.py` | The planet maps' bake shader (`gfx/planetmaps.py`) ported to numpy: the same PCG hash, value noise, fbm, ridged noise, craters, cones, dunes, mesas, lava, crevasses and seas. A test bakes on the GPU and compares. |
| Surface | `sim/planet/surface.py` | `PlanetSurface`: heights in metres (the shape's relief scaled to the world, plus walking-scale detail below the maps' resolution), colour, sea level, lava, ice and the biome at any point; rocks, deposits, structures and vents by hashed cells. Implements the terrain protocol below. |
| Terrain protocol | `sim/sol/terrain.py` | The Moon's terrain became one implementation of `Surface` (`MOON`); patches, the height cache, chunks and rocks take a surface. |
| Galaxy systems in 6DOF | `sim/planet/system.py`, `sim/sol/systems.py` | A galaxy star system registered as a 6DOF system on the fly: the star, the planets, the moons, at their galaxy orbits (the galaxy plane is the ecliptic, z up), turning as the galaxy draws them. |
| Session | `sim/sol/session.py` | `SolSession.planetfall`: the session in a galaxy system, on the galaxy's clock. No interstellar drive, telescope or jump home there; climbing out ends it. |
| World | `sim/world.py` | `enter_planetfall`, `leave_planetfall`, the hand-over each step; saves. |
| On foot | `sim/sol/eva.py`, `sim/planet/expedition.py` | The walker on any surface, with the galaxy world's hazards, deposits, structures and survey. |
| Autoland | `sim/planet/autoland.py`, `SolSession._autoland_step` | Velocity tracking toward a straight-down stopping profile, then the hover hold, then settling. |
| Rendering | `gfx/solar.py`, `gfx/solshaders.py`, `gfx/lunar.py`, `gfx/moonview.py` | The planet's impostor reads the same baked maps as the galaxy's view (material 7); near the ground the cube-sphere terrain streams in from worker processes, coloured by the surface, with seas, ice, lava glow and air (sky, sun through the air, aerial perspective); structures, deposit crystals and vents. From inside the air the sky's scattering steps crowd near the eye (a thick atmosphere's light comes from its first kilometres). |
| Scenes | `scenes/flight.py`, `scenes/solflight.py`, `ui/solhud.py` | The hand-over in both directions; the galaxy's sky; the autoland's phase over the landing panel; the suit, what is carried and the scanner on foot. |

### Coordinates

The 6DOF frame of a galaxy system is centred on its star with the galaxy plane as the ecliptic: a planar
point `(x, y)` and height `h` (the galaxy renderer's `(x, h, y)`) is `(x, -y, h)`. The Sol renderer maps the
ecliptic to render space as `(e.x, e.z, -e.y)`, so a galaxy system draws the same in both views.

A world's body-fixed frame has z on its pole. The planet maps are octahedral with +Y on the pole, so a
body-fixed direction `b` is the map direction `(b.x, b.z, -b.y)`. The galaxy renderer now spins a planet
about a fixed, tilted pole (`u_spin = Ry(spin) Rx(tilt)`, a real obliquity); it used to spin it about the
plane's normal with the map tilted on it, which made the ice caps circle the pole.

### Fixed along the way

- **Ground contact on a turning world.** Each physics substep used the body's orientation at the end of the
  frame. The Moon turns slowly enough that nobody saw it; a galaxy planet's surface moves at hundreds of
  m/s, so at a long frame (1/15 s) a ship on its pads slid along the ground at 20 m/s. Each substep now has
  its own orientation (`session._Frame`); a test lands at 1/60 s and at 1/15 s.
- **The walker's ground patch** (`HeightCache`, about 12 m across) was shared by the walker and the
  third-person camera 6 m away, so the two rebuilt it for each other every frame (also on the Moon). The
  camera has its own patch now.
- **Walking-detail shape from tiles** (`PlanetSurface._shape_tiled`): below the planet shape's finest detail
  (about 260 m on the test world) its values come from 516 m tiles evaluated once and interpolated (at most
  7.5 mm of height from the direct evaluation; a test holds it under 3 cm). A ground patch builds in 5 ms
  instead of 20.

## Performance (measured)

`--route planetfall` (added for this; see `docs/performance.md` for the command and machine), 1080p High,
30 s, RTX 4060 laptop, on the test world (seed 4242's home world):

| Leg | fps (mean) | median | p95 | p99 | GPU median |
| --- | --- | --- | --- | --- | --- |
| In the air, 8 km | 159.9 | 5.93 ms | 7.46 ms | 14.15 ms | 2.91 ms |
| Landed | 120.8 | 8.21 ms | 9.58 ms | 10.43 ms | 3.57 ms |
| On foot | 107.7 | 8.64 ms | 10.98 ms | 23.55 ms | 3.47 ms |

The Moon route on the same run: orbit 193 fps, landed 129, on foot 130 (p99 under 11 ms). On foot on a
galaxy world the p99 is higher: a new shape tile (about 15 ms, every 516 m) or the features' lookup (every
225 m) lands in one frame. The 60 fps target holds on every leg.

## Known limits

- The autoland needs the RCS to hover: not above about 1.08 g (see above).
- The sky is single scattering; under a red dwarf through 8 bar of methane it is a dim orange-brown and
  sunsets are very dark, which is right for single scattering but darker than multiple scattering would be.
- The classic landing zones remain for multiplayer.

## Checklist

- [x] Shape port and GPU agreement test (`tests/test_planet_shape.py`)
- [x] PlanetSurface: heights, colours, sea, lava, ice, biomes; rocks, deposits, structures, vents
- [x] Terrain protocol (the Moon unchanged: its tests pass as before)
- [x] Galaxy systems in the 6DOF engine; orientation matches the galaxy renderer
- [x] Planetfall session rules; hand-over both ways; saves (`tests/test_planetfall.py`)
- [x] On foot: hazards, samples, structures, survey; story, side quests, missions, journal
- [x] Rendering: impostor from the baked maps, terrain with colour, seas and air
- [x] Scenes and HUD; autoland
- [x] The old landing zones retired from single-player play (kept for multiplayer)
- [x] Docs, tests, smoke stages (`planetfall_orbit`, `planetfall_air`, `planetfall_landed`, `planetfall_eva`),
      performance measured
- [ ] A play-through by hand (the descent, a walk, a survey, a climb out) on a few kinds of world
