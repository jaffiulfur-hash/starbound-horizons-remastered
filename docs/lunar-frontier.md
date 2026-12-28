# The Lunar Frontier

## Playing it

**Title → Lunar Frontier** starts a pilot above the Earth at today's date. A pilot from an older save joins on
the Frontier screen (**4**, in Sol).

**The campaign.** Thirteen missions, one after another. The tracker at the top right names the step and what to do
now; a gold marker shows where it is. The missions pay credits and *materials*, which modules are built from. Every
sample gives a little material too.

**Getting there.** On the Frontier screen, *Set course* or a site's name flies the ship there: by warp from far away, by
a hop over the ground from nearby. It arrives above the site and lands itself. Course to Earth orbit lifts off by itself.

**Day and night.** A lunar day is a month long. The sites page says which are in daylight; *Wait for daylight* lets the
time pass on the ground.

**On foot.** The interact key does what the prompt says: work at a marked place, drive the rover or step off it,
assemble a module, enter the habitat (which refills the suit), or take a sample. Stand still beside the work while the
bar fills. The rover comes with the fifth mission, waits beside the ship, and feeds the suit while you drive it.

**Port Selene.** Order modules on its page, then walk to the crates and assemble them.

| Module | Does |
| --- | --- |
| Habitat | Opens the base: refuelling, repairs, cargo sales, suits and contracts |
| Solar Array | Powers the oxygen plant |
| Oxygen Plant | Free fuel and air; earns credits |
| Fusion Reactor | Powers the dome and the observatory; earns credits |
| Beacon Mast | Contracts pay a quarter more |
| Landing Pad | A lit, dust-free pad |
| Greenhouse Dome | Room for twelve; earns credits |
| Rover Garage | The rover goes half as fast again |
| Observatory | Earns credits |

Earnings gather at the base for a limited number of days; collect them there.

**Losing the ship.** The tug takes it to Port Selene, or to Earth orbit before there is a base. The mission stays where it
was.

**The sites** stand at their real coordinates with the ground's real kind of rock. The terrain itself is
generated (`docs/planetary-exploration.md`), so craters and slopes there are not the surveyed ones. The Aristarchus
wreck, Port Selene and the characters are fiction.

## How it is built

| Where | What |
| --- | --- |
| `content/frontier.py` | The sites, modules, missions, contracts, cast and lines |
| `sim/sol/frontier.py` | The rules: steps, work, the base, contracts, where things stand, saving |
| `sim/sol/session.py` | Courses to a site, hops, waiting, the autoland to a point |
| `sim/sol/eva.py` | The rover and the suit's tanks |
| `gfx/frontiermeshes.py` | The models: landers, rover, instruments, modules |
| `gfx/solmaps.py` | The planets' maps |
| `scenes/frontier.py` | The Frontier screen and the ending |

A save has a `frontier` entry; older saves without one load unchanged. `tests/test_frontier.py` plays the campaign
from the first mission to the last; `tests/test_scenes_frontier.py` covers the screens.

## The planets

The planets, the Moon seen from far away and the larger moons are painted by code from their published features: where
the dark regions, belts, spots, caps and rayed craters are, and their colours. They are baked into maps on the GPU as
each comes near. No photographs are used.

---

# History: the 1.5.0 update — analysis, plan and checklist

Status: **Phases 1 to 6 built and released as 1.5.0** (2026-12-23): version bump, Debian changelog
entry and the three packages. **1.5.1** (the same day) fixes bugs found after the release (see
`CHANGELOG.md`) and adds closed-loop life support in Sol. Nothing is committed (the project has no git
repository).

Decisions taken with the user before starting (2026-12-22):

| Question | Decision |
| --- | --- |
| Six degrees of freedom | Only in the real-scale Sol region. The galaxy, combat, AI, autopilot, multiplayer and the save format shared with the 2D game keep planar Newtonian flight. |
| Scale | The **whole game** moves to real scale: real star, planet and orbit sizes, real interstellar distances. This rebalances missions, economy distances, story triggers and the 1.4.0 cruise and gravity work. |
| Catalogues | An offline tool converts a downloaded catalogue. The packages ship the ~9,000 naked-eye stars from HYG (CC BY-SA 4.0, attributed). Everything else is procedural, and Earth imagery is procedural (no third-party art). |
| Delivery | Phase by phase. The game stays runnable and the tests stay green after each phase, with a report at each boundary. |

## SHR-001 Project analysis

| Area | What exists |
| --- | --- |
| Languages | Python 3.13 (about 53,000 lines), GLSL 330 core. The dedicated server is pure Python (`starbound_server`). |
| Rendering backend | OpenGL 3.3 core through moderngl, in a window owned by pygame (SDL2). HDR RGBA16F scene target with MSAA, six-level bloom, ACES tone map, banded interface upload (`gfx/window.py`). |
| Engine architecture | A scene stack (`core/scene.py`, `scenes/*`) driven by `core/app.py`: fixed-step simulation (`core/timestep.py`), then rendering, interpolated. The simulation (`sim/*`) is pure Python and never imports graphics; `gfx/*` reads it. |
| Physics | Since 1.4.0: Newtonian planar flight in SI units (`sim/ship.py`). Force over mass, RCS angular acceleration, flight assist relative to a local frame (`sim/gravity.py`), inverse-square gravity, swept circle collisions (`sim/physics.py`, `World._collide`). Positions are `pygame.math.Vector2`, which is float64. |
| Planetary systems | Procedural, deterministic from the seed (`sim/universe/*`). Square sectors 6,144 m across with up to 3 systems. Orbits are scaled at `AU_PX` = 300 m per AU and the system edge is 1,000 m. Stars are about 39 m in radius and planets a few metres. Moons, stations, belts and points of interest are streamed per sector (`streaming.py`). |
| Spacecraft movement | Player ship: thrust, reverse, RCS, brake, flight assist, warp (in-system), cruise drive (folded space, up to 0.92 c, interstellar), jump drive (between sectors). The autopilot (`sim/autopilot.py`) flies orders. Hostiles use the same model. |
| Camera | `gfx/camera.py`: a chase or orbit camera hovering over the plane. Rendering is camera-relative (`FrameView.rel`, origin at the focus) with reversed-Z 32F depth (`gfx/depth.py`). Near 0.5 m, far 60 km. |
| Assets | Procedural textures baked on the GPU (`gfx/bake.py`, `materials.py`, `planetmaps.py`) plus the optional HD texture pack (`gfx/texpack.py`, generated offline by `packgen.py`, never third-party art). Meshes are built in code (`gfx/meshes.py`). Fonts are bundled. |
| Audio | numpy-synthesised effects and a procedural score (`audio/*`), mixed through pygame.mixer and cached to disk. Story voices are Piper TTS, shipped as a separate package. |
| Saves | JSON slots with a backup, a checksum, and `SAVE_VERSION` = 1 with a `MIGRATIONS` chain (`core/saves.py`). The format is shared with the original 2D game, which imports the remastered edition's saves too. |
| Graphics settings | `core/config.py` `DisplayConfig`: quality low/medium/high/ultra, MSAA, render scale, bloom, FOV, vsync, frame limit, UI scale, HD textures, fullscreen resolution (1.4.1). Persisted in `config.json` and validated by `Rule`s. |
| Linux | The primary platform: Debian 13 packages (game, voices, HD textures) from `packaging/build-deb.sh`. PRIME offload on NVIDIA laptops: the game asks for the NVIDIA GPU itself (`core/gpu.py`, since 1.5.1), and the desktop entry asks for the discrete GPU. |
| Web | **Not supported.** The remastered edition is desktop-only (`platform/detect.py` always returns the desktop platform), so there is no web build to preserve. Android code paths exist only in the shared rules (touch); there is no Android build of this edition. |
| Build | `pyproject.toml` (deps: pygame, moderngl, numpy), `packaging/build-deb.sh` and `debian/` for the .debs, `pytest` (388 tests plus GL tests with `SBH_GL_SMOKE=1`), `python -m starbound_remastered.smoke` (22 rendered stages; `--bench` for frame times). |

### What the spec conflicts with, and how each conflict is resolved

1. **Precision at real scale.** float64 resolves about 16 km at 1e20 m. Fix (Phase 1, done): `sim/frames.py` stores
   positions as integer cells (2^40 m) plus a local float offset, and the active simulation runs in a
   floating origin that follows the ship.
2. **Far plane.** At 60 km the far plane clips planets millions of km away. Fix (Phase 1, done):
   `mathx.perspective(far=inf)` builds the infinite projection; under reversed-Z it stores exactly
   near / distance.
3. **Planar simulation.** 6DOF applies in Sol only (decision above). Sol gets its own 3D flight model and
   camera. The planar galaxy is unchanged, so AI, multiplayer and the shared save format stay valid.
4. **Compressed universe.** The whole game is rescaled (Phase 1b). Gameplay travel across real distances
   uses faster-than-light drives that are kept separate from the physics (SHR-016): the warp drive becomes
   an in-system FTL drive and the jump drive stays for sectors. Physical properties never change silently.
5. **Tile surfaces.** Today's surfaces are a 384 m tile map behind a landing cutscene. The Moon needs a
   spherical, streamed terrain (Phase 4). Other worlds keep the tile surfaces until that system can
   replace them.
6. **Python performance.** Terrain and star fields must be generated with numpy, incrementally or in a
   worker thread, and drawn instanced on the GPU. Per-object Python loops cost milliseconds (see the 1.4.1
   performance notes in `docs/remaster.md`).

## Technical plan

**Phase 1 — foundations (done).** Units and constants (`core/units.py`), high-precision positions and the
floating origin (`sim/frames.py`), the infinite reversed-Z projection (`gfx/mathx.py`), and tests
(`tests/test_frames_units.py`).

**Phase 1b — real scale for the whole game (done).** What was built is described under *Phase 1b as
built* below; the plan as written was:
- The universe generator in SI units: sectors of about 10 ly (cells of `GalacticPosition`), real star radii
  and luminosities by class, orbits in AU from a Titius-like spacing, real planet radii and masses, moons
  at real distances, and stations in low orbit.
- The world on the floating origin: collisions, gravity with real GM (removing the 1.4.0 0.35 g scaling),
  escape velocity and the local frame.
- Drives: warp becomes the in-system FTL drive (light-minutes in seconds, dropping out at a safe distance);
  cruise and jump become interstellar FTL, kept separate from the physics.
- Gameplay distances: the autopilot, missions, economy travel times, story triggers, hostiles' engagement
  ranges and the multiplayer protocol (`SPEED_LIMIT` and coordinates).
- Save format 2 with a migration from format 1 that maps old positions onto the new layout (relative to the
  nearest body) and never drops data. The 2D game's import path is checked.
- Rendering: bodies at real size with `far = inf`, impostors for distant bodies, camera ranges and map
  scales.

### Phase 1b as built

- **Generation** (`sim/scale.py`, `sim/universe/generator.py`, `sim/universe/starsystem.py`). The
  generators make the same random draws in the same order as before, so every id, name, planet profile,
  civilisation and market is unchanged, and then convert to SI. A sector is 86,016 floating-origin
  cells of 2^40 m across (`scale.SECTOR_SIZE`, about 9.997 ly). Stars get real radii and
  masses by class, orbits are the old spacing at 1 AU per 300 old units, planets get radii by size class,
  moons sit at 3–11 planet radii (inside the Hill sphere), stations orbit 400–2,000 km up, belts are
  clusters of 4 km rock fields, and periods follow Kepler's third law with real GM (a planet's GM comes
  from its surface gravity). `tests/test_rules_starsystem.py::test_real_scale_layout_is_physical` checks
  this.
- **Coordinates** (`sim/world.py`, `sim/frames.py`). Places that belong to the galaxy (generator output,
  routes, missions, the story's and side quests' sites, markets, civilisations) are stored in galactic
  metres. The simulation runs in local metres from a `FloatingOrigin`, rebased past 10^8 m and on every
  jump, load, rescue and relocation; streamed sectors are moved into local coordinates as they load.
  Conversions go through `GalacticPosition`, so they are exact at any distance.
- **Physics.** Gravity uses real masses (`scale.star_gm`, `Planet.gm`); the 1.4.0 0.35 g scaling is gone.
  The local frame (the body whose sphere of influence the ship is in; a station within reach always wins)
  sets the relative velocity the HUD, autopilot, combat AI, docking and landing use.
- **Drives.** Warp is the in-system FTL drive, from 20 km to 500 AU in 1.6–12 s, ending matched to the
  target's motion. Cruise folds space up to `FOLD_C` per unit of β and is held back by mass lock (0.5 AU).
  Jumps are unchanged in sectors.
- **Survival.** Solar power and heat come from insolation (W/m²) rather than distance in old units.
- **Saves: format 2** (`core/saves.py`, `sim/legacy_scale.py`, `sim/snapshot.py`). Format 1 saves
  (compressed scale, including the 2D game's) are upgraded when read: galaxy-scale places are scaled with
  the sector, standoffs are worked out again, and the ship is moved beside the nearest station with a note
  saying so. Credits, cargo, missions, discoveries, story and side quests are kept. The file is not
  changed until the slot is saved again, and then the format 1 file is kept for good as `<slot>.v1.json`.
  A damaged format 1 file is refused and left as it is. Tests: `tests/test_save_migration.py`.
- **Multiplayer: protocol 2** (`net/protocol.py`, `net/session.py`, `starbound_server/server.py`).
  States carry the galactic cell and the offset in it, so other pilots are placed exactly in each client's
  local frame; local chat reaches 1,000,000 km. Old clients are refused with a clear message.
- **Rendering.** With reversed-Z depth the far plane is infinite (`camera.configure_depth`), so planets
  and stars are drawn at their real size and distance. Without reversed-Z, bodies past a third of the
  finite far plane are drawn in scaled space (`FrameView.place`: same size on screen, same depth order).
  The camera rides along with the local frame, space dust drifts with it, and the heliosphere particles
  are drawn in old-map units scaled to metres, so they keep their look. HUD distances use m, km, AU and
  ly (`core.units.distance`).

**Phase 2 — Astronomical Realism and the deep sky.** `display.visual_style` ("astronomical", the default for
new installs, or "cinematic"). Equatorial, galactic and ecliptic transforms. An instanced star renderer
with magnitude-based flux and blackbody colour, no twinkling, and level of detail by magnitude. The HYG
bright stars (`tools/build_catalogue.py`, then a compact runtime file with an index, a version and
attribution) plus procedural fainter populations. A Milky Way from a galactic model (disk, bulge, arms,
dust lanes, Orion Spur position) baked to an HDR cubemap. Eye adaptation: measured scene luminance with
temporal smoothing and a manual override. Restrained bloom, no constant lens flare in the realistic style.

### Phase 2 as built

- **Style.** `display.visual_style`: "astronomical" (the default then, also for existing configs: the key was
  new, so they took the default; the later cinematic upgrade made "cinematic" the default for new players,
  `docs/cinematic-style.md`) or "cinematic" (the painted nebula skies, lens ghosts, fringing and colour
  grade of 1.4). Settings → Graphics: Visual style, Eye adaptation (Auto or Dark-adapted), Exposure
  (−3 to +3 EV, 0.5 steps). The astronomical style turns off the lens flare, chromatic fringing and colour
  grade and draws bloom at 0.55 of the cinematic strength. Maps, menus, the hangar and comms keep their
  painted backdrops (they are interface, not a view of the sky).
- **Frames** (`sim/astro.py`). ICRS equatorial, IAU galactic (the Hipparcos rotation matrix), J2000
  ecliptic (obliquity 84,381.448″), and the engine's render space (in the Solar System the game plane is
  the ecliptic and up is the north ecliptic pole). Photometry: magnitudes, flux, distance modulus,
  surface brightness, B−V to temperature (Ballesteros 2012).
- **Catalogue** (`tools/build_catalogue.py`, `sim/catalogue.py`, `assets/sky/bright_stars.sbc`). The HYG
  database v4.4 (Codeberg; CC BY-SA 4.0, verified on the README, the LICENSE file and astronexus.com),
  every star to V = 6.5 except the Sun: 8,920 stars, 440 named, 288 KB. A binary file with a version, a
  JSON header (source, SHA-256 of the source file, licence, attribution, names, designations) and a
  10-degree sky grid for lookups. The game reads it from its package and never downloads anything.
- **The galaxy model** (`sim/sky.py` `DiskModel`). Stellar emission (an exponential disk, logarithmic
  spiral arms with the game galaxies' own formula, a local spur, a flattened bulge, analytic satellite
  clumps) and dust (an exponential layer, thicker in the arms, and Gaussian dark clouds), integrated along
  each line of sight in 96 geometric steps with reddening per channel (Cardelli et al. 1989). One emission
  constant for every galaxy, calibrated to the Milky Way at l = 90° in the plane (21.9 mag/arcsec²); the
  model then gives 20.3 in the Sagittarius clouds, 22.6 at the anticentre and 23.3–23.4 at the poles
  (Leinert et al. 1998 measured about 20.3, 22.3 and 23–24). The Milky Way from the Sun has the Orion Spur,
  the Great Rift (Aquila and Cygnus), Ophiuchus, the Coalsack, Taurus, Lupus, Chamaeleon, and the
  Magellanic Clouds at their integrated magnitudes. Each game galaxy gets a model from its own kind,
  arms, twist, rotation and richness, seen from the ship's position in it.
- **Stars.** At the Sun: the catalogue plus procedural fainter stars from 6.5 to the quality's limit
  (low 6.5, medium 7.5, high and ultra 8.5: about 67,700 stars on high), placed by the model's light and
  counted by the star-count slope. In a game galaxy: its real generated systems within 8 sectors at their
  true magnitudes (luminosity from radius and temperature), plus the procedural population scaled by the
  galaxy's star density there. Blackbody colours of unit luminance, no twinkling, sorted brightest first
  so each level of detail is a prefix.
- **Rendering** (`gfx/astrosky.py`). The diffuse light is baked on the GPU into an HDR cubemap with the
  same model (a GL test compares the bake with numpy to 0.1%); a new sky bakes one face a frame into a back
  buffer while the old one shows. Game-galaxy skies are rebuilt on a worker thread every 20 light years
  of travel. Stars are energy-conserving point sprites (a GL test checks the summed energy) that widen
  from magnitude 3 up; points brighter than magnitude −4 are drawn at −4.
- **Brightness and adaptation.** Star to star and Milky Way to Milky Way ratios are exact. Two
  documented compressions: the dark-adapted sky sits 4 stops below a sunlit scene (the real ratio, about
  10^8, exceeds both the eye's range and half-float targets), and a magnitude-6.5 star peaks at 1.5 times
  the 21.9 mag/arcsec² sky (both at the eye's threshold, which is what makes 6.5 the naked-eye limit). The
  diffuse light keeps 40% of its colour (rod vision). The eye adaptation runs on the GPU: a centre-weighted
  mean luminance (128² pyramid), exposure = 0.03 / mean within the scene's range, 0.35 s towards light
  and 2.2 s towards dark. In space in the astronomical style the range is 1 to 16; everywhere else it is
  1, the look the game is tuned for. "Dark-adapted" holds 16.
- **Fix found on the way:** in interstellar space the mouse hover ring around something that fills the
  view overflowed pygame's circle (a crash); the ring is skipped and the name follows the cursor.

**Phase 3 — Sol (done).** What was built is described under *Phase 3 as built* below. The plan was:
the Sun and planets from Keplerian elements, the Moon, time acceleration, Earth rendering, the realistic
Sun at real size, and 6DOF flight in Sol.

### Phase 3 as built

- **Getting there.** The game had no intergalactic travel; Sol is in its own Milky Way, so a dedicated
  intergalactic jump was added. On the galaxy map, **G** sets (or clears) the course for Sol; **K** jumps
  for 40 fuel (`INTERGALACTIC_FUEL`). From Sol, **K** jumps home after an 8 s charge. (Until 1.8.1 both
  needed the ship out of every deep gravity well; 1.8.2 dropped that.) The title menu's
  **Lunar Frontier** starts a new pilot in Sol. Sol is single-player: a multiplayer session refuses the
  course, and a save that is in Sol leaves it when loaded into multiplayer. Arrival is 600,000 km from
  the Earth with the Earth ahead.
- **Ephemeris** (`sim/sol/ephemeris.py`, `bodies.py`). The planets and Pluto from the J2000 mean elements
  and rates (Standish, JPL, valid 1800–2050; time is clamped to that window), Kepler's equation by Newton's
  method. The Earth-Moon barycentre's orbit, the Moon from the Meeus chapter 47 series (the main terms,
  precessed to J2000). Bodies rotate on the IAU WGCCRE pole and prime-meridian models; the Moon is
  locked, with its libration from the same series. Real radii, flattening, GM, day and year, atmosphere
  facts. The clock is TT seconds since J2000 and starts at the present date; it keeps running while the
  ship is in the galaxy (`sol_offset`).
- **System state** (`sim/sol/system.py`). Snapshots of every body at the step's start and end, Hermite
  interpolation between them, point-mass gravity from every body, the reference body by sphere of
  influence, the ellipsoid surface, insolation with eclipses (disc overlap of each occluder).
- **6DOF flight** (`sim/sol/flight.py`, `session.py`). Quaternion attitude, body rates, a hull inertia
  shape, Euler's rigid-body equations integrated by a symplectic splitting (torque-free rotation keeps
  angular momentum exactly and its energy without drift; a test checks both). Main engine, reverse
  thrusters, RCS on three axes, brake. Flight assist holds rates (stability) or points the nose
  prograde, retrograde, radial in/out, normal/anti-normal, at the target or away from it (**O** cycles).
  Leapfrog (velocity Verlet) in substeps sized to the reference orbit (1/400 of its timescale). Time warp 1× to
  100,000×; above 10× the ship is on rails and cannot thrust (a burn drops the warp), and near the
  ground the warp is capped. Atmospheres give drag, stagnation heating (Sutton-Graves) and fuel scooping.
- **Warp drive in Sol.** Target a body and press **V**: the ship aligns, spools, crosses at
  faster-than-light speed outside the physics, and drops into a circular orbit at a safe height. It costs
  25 energy and fuel by distance, like the galaxy's warp.
- **Landing.** Contact with the ellipsoid surface: under 4 m/s a touchdown, over it hull damage per m/s;
  the ship rests and rotates with the ground, also at time warp, and lifts off with thrust. Being crushed
  inside a giant's atmosphere, impacts and entry heat use the survival system, so a lost ship is towed
  home to the galaxy as anywhere else.
- **Rendering** (`gfx/solar.py`, `gfx/solshaders.py`). Each body is a ray-traced impostor in a scissored
  strip (exact sphere or ellipsoid, written depth, float64 offsets from the camera). Materials: cratered
  rock with named features (Moon maria and rayed craters, Mars, Mercury, Pluto), Venus's cloud tops,
  Mars's polar caps, banded giants (Jupiter's Great Red Spot, Saturn's hexagon), ice giants, and the
  Earth. Earth: continents and climate from the game's own hand-drawn map (`sim/sol/geography.py`,
  built on a worker thread, 1024–2048 px by quality), biomes, ice, ocean glint, clouds with their
  shadows, city lights on the night side. Atmospheres by single scattering (Rayleigh and Mie, Chapman
  function). Saturn's rings with the planet's shadow, eclipses between the Earth and the Moon. Far bodies
  are point sprites at their apparent magnitude, cross-fading into discs. The Sun at real size with the
  1.4.0 surface effects. Light falls off with the inverse square; exposure follows the ship's insolation.
- **Interface.** The Sol HUD (`ui/solhud.py`): speed and altitude relative to the reference body,
  vertical and horizontal speed, orbit (apoapsis, periapsis, period, inclination, eccentricity), the
  target's distance, closing speed, arrival time and light time, the UTC date, sunlight and sphere of
  influence; body markers, target brackets and prograde/retrograde. The Sol map (**M**,
  `scenes/solmap.py`): a log-scale orrery with orbits, facts for each body, pick and warp. Mouse:
  left-drag is a virtual stick, click picks a target, right-drag looks around, the wheel zooms.
- **Saves.** The session is saved (`sol`, `sol_offset`, `sol_course`); saves without them load as
  before; saving is refused during a warp trip.

### Phase 4 as built

- **Terrain** (`sim/sol/terrain.py`). A deterministic, procedural Moon, generated in code (no imagery). It
  combines:
  - relief from a fractal spectrum;
  - maria with their flooded, smoother ground;
  - named basins and fresh rayed craters;
  - procedural craters from 0.4 m to 50 km across, with Pike's (1980) depth and rim laws, flat floors and
    central peaks above 15 km, ejecta blankets and wear with age;
  - albedo from the maria, highlands and fresh ejecta;
  - boulders scattered by freshness.

  The terrain is a cube sphere: 6 faces, each a quadtree to level 16 (chunks of 64 × 64 quads, 0.65 m
  between vertices at the finest). Coarse features are evaluated on an aligned sparse grid and
  interpolated, so neighbouring chunks, and the faces, meet exactly on their shared edges (a test checks
  this). Skirts hide cracks between levels. Collision and walking read local height patches
  (`HeightCache`), built in a few milliseconds.
- **Streaming and drawing** (`gfx/lunar.py`, `sim/sol/terrain_jobs.py`).
  - Chunks are chosen by their projected vertex spacing. Nodes below the horizon are culled, against a
    sphere under the local ground.
  - Chunks are built by a pool of worker processes at lower priority. The workers exit if the game dies.
  - Up to 6 chunks are uploaded per frame, and the least recently used are evicted past 1,200.
  - Lighting:
    - a Lommel-Seeliger and Lambert mix with the opposition surge;
    - earthshine from the Earth's phase;
    - up to 4 spot lamps;
    - regolith detail from a tiling noise texture;
    - sun shadows in 1–3 cascades by quality, cast by the terrain, the ship, its gear and the astronaut.
  - Boot prints are drawn as decals. Dust is drawn as streaks.
  - The terrain takes over from the Phase 3 impostor when the Moon is 80 pixels across. Until the chunks
    near the eye are built, the impostor is drawn lowered beneath them, so there is never a hole and never
    a loading screen.
- **Landing** (`sim/sol/landing.py`).
  - Four landing legs with stroke, stiffness and damping, plus contact points on the hull.
  - Friction. Touchdown is rated at 4 m/s on the struts and 1 m/s on the hull; damage scales with the
    speed over the rating, and scraping costs hull. A ship that tips over 65° has tipped.
  - **U** deploys or stows the gear (3.5 s). It cannot be stowed while the ship stands on it.
  - Instruments: radar altitude (below 5 km), vertical and horizontal speed, slope under the ship, tilt
    and time to contact. Callouts at 2000 m down to 10 m.
  - Warnings, most urgent first: PULL UP, SINK RATE, GEAR UP, SLOPE (over 15°), DRIFT, BANK ANGLE.
  - A hover hold that levels the ship and holds a vertical speed. **O** offers it only within 50 km of
    solid ground.
  - The ship rests on the ground at time warp too. The first landing on the Moon goes in the journal.
  - The ephemeris velocities are now exact derivatives of the positions, so a parked ship no longer slides
    by 0.18 m/s against the ground.
- **Dust** (`gfx/dust.py`). The engine plume blasts regolith sideways in a fast, flat sheet below 45 m
  (the Apollo descent videos). Footsteps, jumps and landings kick dust up. Every grain flies a vacuum
  ballistic arc and settles; there is no drag and no hanging cloud.
- **The spacewalk** (`sim/sol/eva.py`, `gfx/astronaut.py`). **Y** goes outside once landed; at the
  ladder, **Y** or **E** boards.
  - Movement:
    - walking (1 m/s), loping (**Shift**, about 2.2 m/s, hopping) and jumping (**Space**, 0.5 m on the
      Moon);
    - boot grip limits acceleration;
    - slopes over 32° can't be climbed;
    - rocks over 25 cm and the ship's hull block the way.
  - The suit:
    - oxygen (30 min) and battery (40 min; the lamp uses more);
    - alarms at 25% and 10%;
    - when the oxygen runs out, an emergency recall brings the walker back and the samples are lost.
  - **L** turns the helmet lamp on or off.
  - **E** takes a rock sample at least 12 m from the last one. The rock is named by its geology (mare
    basalt gives titanium, the highlands silicates; a quarter of mare sites yield helium-3). Samples go to
    the hold and the journal on boarding.
  - Footprints: up to 800 are kept, saved and drawn.
  - The HUD shows the ship's marker, its distance from the walker and its bearing.
  - Cameras: a third-person camera, dragged with the right mouse and zoomed with the wheel; **F** switches
    to the helmet view.
  - There is no time warp on foot.
- **Night.** The landing lights (two spot lamps under the nose) and the helmet lamp light the ground.
  Exposure adapts partly to them, so earthshine on the ground beyond stays visible. Night is
  computed against the real ground below the ship, which also works inside craters.
- **Saves.** The spacewalk, its samples, the footprints, the landings and the gear are saved. Older saves
  load without them.

### Phase 5 as built

- **The outer Solar System** (`sim/sol/bodies.py`, `sim/sol/outer.py`).
  - Eight trans-Neptunian objects join Pluto, with JPL elements: Eris, Haumea (and its ring), Makemake,
    Gonggong, Quaoar (two rings), Orcus, Sedna and Arrokoth. In December 2026 Eris is 95.4 AU from the
    Sun, Sedna 83 and Arrokoth 43.
  - The heliosphere. The termination shock is at 90 AU and the heliopause at 114 AU towards the nose
    (ecliptic longitude 255.4°, latitude 5.2°), stretched towards the tail. This fits Voyager 1 (94 and
    121.6 AU). Voyager 2's crossings come out a little too far (about 13 and 8 AU): the real heliosphere
    is asymmetric in a way the model is not.
  - The HUD shows the region the ship is in (solar wind, heliosheath, interstellar medium), with its
    density, temperature, flow and cosmic-ray level. Crossing the shock or the heliopause outwards is an
    event and a journal entry.
  - Small bodies are generated deterministically, cell by cell, only around the ship:
    - the Kuiper belt from 30 to 50 AU, with the 3:2 plutinos and the 50 AU cliff, normalised to about
      10⁵ bodies over 100 km, drawn above 20 km;
    - the scattered disk, falling as r⁻²·⁵;
    - the Oort cloud, 10¹² bodies falling as r⁻³·⁵.

    The densities are realistic. At 44.5 AU about 1,600 bodies lie within 1 AU, the nearest some 7
    million km away. The ship's census shows the count and the nearest body.
- **The star systems of the Milky Way** (`sim/sol/systems.py`). There are 13 systems at their real
  positions: the Sun, Alpha Centauri A and B, Proxima (b and d), Barnard's Star (b), Sirius A and B,
  Procyon A and B, ε Eridani (b), TRAPPIST-1, Arcturus, Betelgeuse, Gaia BH1, Cygnus X-1 with HDE 226868,
  and the Vela pulsar.
  - Binaries follow their published visual orbits. At 2020.0 they match the measured separations and
    angles: Sirius B 11.2″ at 68°, α Cen B 5.5″ at 346°, Procyon B 4.7″ at 323°.
  - Stars are drawn by class, from red dwarfs to Betelgeuse's giant convection cells. Each star lights its
    own planets.
  - Gravity is the Paczyński–Wiita potential near black holes, Newtonian elsewhere. Tides near compact
    objects damage the hull past 50 m/s² across the ship. The clock-rate dilation is shown.
- **The interstellar drive** (`sim/sol/session.py`, `scenes/solmap.py`).
  - The map has a second tab, the star chart: galactic longitude against log distance, with the drive
    time, fuel and a short description of each system. **Enter** sets the destination and **K** engages
    the drive.
  - The drive charges for 6 s (pressing **K** again cancels it). It works in any gravity well (since
    1.8.2) and needs 40 power. The trip takes 8 + 3·log₁₀(1 + d/ly) seconds; fuel is 8 + 6·log₁₀(…).
  - The ship arrives in a wide orbit where gravity is low enough to leave again.
  - Faster-than-light travel is gameplay and stays outside the physics; the HUD says so during the
    trip.
  - A floating origin rebases past 10¹³ m, so coordinates stay small in any system.
  - The first arrival in each system goes in the journal. Saves keep the system, the origin, the
    destination, the systems visited and the boundaries crossed, and older saves load in Sol.
- **Other skies** (`sim/sky.py`). The sky is rebuilt for wherever the ship is, from the catalogue seen
  from there, plus the systems' own stars the catalogue lacks, with dust extinction along the way.
  Examples: from α Centauri the Sun is a magnitude 0.4 star in Cassiopeia; from Proxima, α Cen A shines
  at −6.9; HDE 226868 is V 8.9 from Earth, 3.3 magnitudes of it dust.
- **Deep-sky objects** (`sim/dso.py`, `gfx/dsoview.py`).
  - The objects: M31, M42, the Horsehead (B33), M16, M45, M1, M33 and M51, plus the LMC, SMC and Sgr A*
    as catalogue entries. Positions, distances, sizes and V magnitudes come from SIMBAD.
  - They are drawn as procedural shapes (spiral, emission, Eagle, Horsehead, reflection, Crab), each
    normalised so its mean surface brightness matches its catalogue value; for example M31 is 22.2
    mag/arcsec² and B33 23.8.
  - To the eye they are as faint as in reality: M31's core and M42 can be seen, and the rest needs the
    telescope.
  - Parallax: seen from another system, the objects shift by the right amount, for example the Crab by
    a few degrees from Vela.
- **The telescope** (`sim/telescope.py`, `ui/telescopehud.py`).
  - **H** opens it from the ship.
  - Optics: magnification 1× to 4096× (fields of 60° down to 53″) with a 0.5 m aperture. The
    diffraction limit is 0.28″ and is shown.
  - Exposure: the eye's at ×1. Long exposures from ×3 to ×1000 subtract the sky background, as
    astronomers' processing does, and bring out what the eye cannot see; the Horsehead needs ×100.
  - Identification: what is centred is named, with its rows (body facts, deep-sky catalogue numbers and
    surface brightness, catalogue stars with spectral class and temperature from B−V and distance from
    here). Holding an object for a second logs it in the journal once.
  - Tracking (**O**) follows the identified object. The catalogue (**L**) slews to the next object.
  - **F** saves the image as a PNG in the user data folder.
  - Neutron stars build a folded light curve with Vela's two peaks.
  - Every view is labelled **TELESCOPE · SIMULATED IMAGE**.
- **Compact objects** (`gfx/blackhole.py`, `gfx/solar.py`).
  - Black holes are drawn by a lensing pass over the frame already drawn (stars, the companion, the disk,
    the ship). Each pixel's ray is integrated through the Schwarzschild orbit equation u″ = −u + 1.5u²;
    far from the hole the first-order deflection is used. The shadow, the photon ring and the lensed
    images (Gaia BH1's companion bent into two arcs) all come from the integration.
  - Only Cygnus X-1, fed by its companion's wind, has an accretion disk. It is a Shakura–Sunyaev disk:
    the temperature profile peaks at 4.6 million K, the colour is Planck at the shifted temperature, and
    it has Doppler beaming and gravitational redshift. Gaia BH1 is dormant, with no disk.
  - Neutron stars sweep pulsar beams (Vela's 89 ms). White dwarfs (Sirius B, Procyon B), giants
    (Arcturus) and supergiants (Betelgeuse) are drawn at their real sizes and temperatures.

**What is simulated and what is approximated (SHR-017).**

- Simulated:
  - light bending around a non-rotating black hole, integrated per pixel;
  - the shadow and photon ring;
  - the disk's temperature profile;
  - gravitational redshift and Doppler shift;
  - Paczyński–Wiita gravity;
  - tides;
  - gravitational clock rate;
  - stellar positions, parallax and extinction;
  - deep-sky surface brightness;
  - the outer Solar System's densities.
- Approximated:
  - Spin: Cygnus X-1 spins near-maximally but is drawn non-rotating (Schwarzschild); the HUD says so.
  - Disk brightness is compressed: a disk is hundreds of times brighter than the Sun's surface, so its
    brightness is shown as gain × (luminance / 380)^⅓ to keep the gradient and beaming visible. The eye
    may stop down to 0.2 while a disk is in view, and the telescope's camera to 0.01.
  - The lensing pass bends only what is already in the frame or in the sky cube: objects off-screen are
    seen through the sky cube, not as themselves.
  - Ray tracing works in steps, so the disk's weak-field edge shows faint stair steps at some angles.
  - Winds and plasma around other stars use the Sun's profile, scaled.
  - Starlight includes the disk's X-rays as light.
  - Deep-sky shapes are procedural, not imagery; only their sizes, orientations and surface brightness
    are real.
  - The heliosphere is axisymmetric (see Voyager 2 above).
  - Stellar-mass black holes are tiny: the shadow of Cygnus X-1 is 8″ across from 4 million km. Getting
    closer means fatal tides, so the shadow is best seen through the telescope.
  - Long exposures do not saturate stars, and they show no stars fainter than the catalogue and the
    generated field.

**Phase 6 — finish.** Vacuum audio rules (cockpit and suit only), the style selector and custom quality
settings, performance work on the 4060 at 1080p High with real measurements, save fields, integration
tests along the spec's route (Earth flyby to a Milky Way observation), and the documentation set.

### Phase 6 as built

- **Space audio (SHR-019)** (`scenes/flight.py`, `scenes/solflight.py`, `scenes/surface.py`,
  `audio/sfx.py`, `audio/manager.py`).
  - **Realistic sound in space** is the default; Settings → Audio → **Sound in space** has Realistic and
    Cinematic.
    - Realistic: an effect placed outside the ship is not heard. Shots, hits and break-ups are sonified by
      the cockpit's sensors as soft ticks and a low alert (`VACUUM_SENSOR`). The ship's own sounds (its
      guns, its laser, hits on its hull) reach the pilot through the hull.
    - Cinematic: the old sounds.
  - **In Sol, aboard,** the cockpit has:
    - the main engine as low vibration through the structure;
    - thruster valve pops and gas bursts with the RCS level;
    - structural creaks under engine and torque load;
    - electrical hum and the life-support fans;
    - alarms;
    - the fuel scoop.
  - **In the suit** (Sol spacewalks, and surfaces under 1% of an atmosphere):
    - the suit fan;
    - breathing that grows laboured after half a minute of loping and settles over a minute;
    - footsteps carried through the boots;
    - the suit's alarms;
    - the ship's alarm relayed faintly.
  - **Radio.** A radio squelch closes each transmission wherever the scene uses the speakers or the
    headset.
  - **New sounds.** Twelve new procedural designs: six one-shots and six loops.
  - **The soundtrack is kept.** A sixth track, "Long Descent" (D dorian, 56 bpm), plays on a planetary
    approach: below two radii of a solid body, left beyond three. The surface track plays once landed or
    on foot. Changes in Sol crossfade over 8 s; elsewhere the old 2.5 s.
- **Graphics settings (SHR-020)** (`core/config.py`, `scenes/settings.py`).
  - The **style selector** (Phase 2) is independent of the quality preset.
  - The new **Graphics detail** page lists nine settings. Each is Auto (follows the preset) or Low to
    Ultra:
    - shadow resolution;
    - terrain detail;
    - star density;
    - texture resolution;
    - anisotropic filtering;
    - atmospheric scattering;
    - volumetric effects;
    - gravitational lensing;
    - view distance.

    Setting one makes the preset read *Custom (High base)*. The next step on the preset returns every
    setting to Auto.
  - **Graphics** gains **Adaptation speed** (0.25× to 4×; SHR-018) and **HDR buffers** (Full 16-bit, or
    Compact R11F_G11F_B10F with a fallback if the driver refuses).
  - Rendering resolution (render scale and fullscreen resolution), AA, bloom, exposure, vsync and the frame
    limit already existed.
  - Every setting is saved in `config.json` and validated by `Rule`s; a bad value falls back to its
    default. What each level does is in `docs/rendering.md`.
  - Low's atmosphere uses 8 samples, not 4: 4 left a red band at the limb (seen in the smoke render).
- **Saves (SHR-022).** Every field the spec lists is saved and checked by `tests/test_sol_saves.py`
  through a real save file:
  - the ship's position, orientation, linear and angular velocity;
  - fuel, the clock, the landing and the target;
  - the astronaut's position, oxygen and samples;
  - discoveries and the seeds;
  - graphics preferences, which are kept in `config.json`.

  New in Phase 6: the spacewalk's stride and the suit's warnings already given, so a load doesn't repeat
  them. A save from a newer game is refused and left untouched. A 1.4 session (flight state only) loads
  with defaults for the rest.
- **Tests (SHR-023).**
  - `tests/test_route.py` flies the spec's whole route in one headless game, with the game's own physics
    and rules. The start date is pinned, because the title shortcut starts at the computer's clock and the
    Moon's geometry would change each run. The walker is steered as a player would: facing the goal,
    side-stepping obstacles, and going round the nose to the ladder.
    1. the title's Lunar Frontier entry;
    2. a hyperbolic Earth flyby: 4 km/s aimed 30,000 km off the centre, bent more than 45°;
    3. the warp drive's approach to the Moon;
    4. a circular lunar orbit;
    5. a deorbit burn, a coast and a suicide-burn descent on the main engine, then the hover hold;
    6. a touchdown on the gear under 4 m/s with no damage;
    7. outside the ship;
    8. a lope to the lowest ground within 200 m (a crater floor) and a sample there;
    9. the walk back to the ladder and boarding, with the sample in the journal;
    10. lifting off on the hover hold and climbing away;
    11. the interstellar drive to α Centauri;
    12. the telescope on Sagittarius A* (identified and logged);
    13. an autosave and a load (system, landings, journal, clock and position all restored).
  - `tests/test_settings_audio.py` covers the settings, the vacuum rule, the cockpit and suit loops,
    the music's hysteresis, the squelch and the dust budget.
  - `tests/test_physics_checks.py` covers angular diameters, eclipse geometry, lunar gravity and orbital
    angular momentum.
- **Performance (SHR-021).** Measured at 1080p High on the target machine, the slowest route (Moon,
  on foot) runs at 130.6 fps and the worst High p99 is 13.3 ms. A profile found the Phase 5 deep-sky
  objects redoing their geometry with numpy every frame (1.3 ms). It is now cached per 10⁻⁵ pc of observer
  movement. Numbers, method and techniques: `docs/performance.md`.
- **Documentation (SHR-024):**
  - `README.md` (a Lunar Frontier section) and `CHANGELOG.md` (new; released versions from
    `debian/changelog`);
  - in `docs/`: `astronomical-realism.md`, `rendering.md`, `spacecraft-physics.md`,
    `planetary-exploration.md`, `stellar-catalogues.md`, `performance.md`, `controls.md`,
    `scientific-accuracy.md` and `asset-licenses.md`.

## Checklist

Legend: ✅ done · 🔶 partial or existing from earlier work · ⬜ not started.

| ID | Item | Status | Notes |
| --- | --- | --- | --- |
| SHR-001 | Project analysis and plan | ✅ | This document |
| — | Units and constants | ✅ | `core/units.py` |
| — | High-precision coordinates, floating origin | ✅ | `sim/frames.py`; wired into the world in 1b |
| — | Infinite reversed-Z projection | ✅ | `gfx/mathx.perspective(far=inf)` |
| — | Real scale for the whole game | ✅ | Phase 1b: generation, coordinates, physics, drives, survival, saves, protocol, rendering |
| SHR-002 | Astronomical Realism style | ✅ | `display.visual_style`, default astronomical; Phase 2 |
| SHR-003 | Deep-space star rendering | ✅ | Magnitude flux, blackbody colour, no twinkling, LOD by magnitude, relativistic aberration kept; Phase 2 |
| SHR-004 | Milky Way | ✅ | Line-of-sight galaxy model with dust, calibrated; baked HDR cubemap; game galaxies from their own models |
| SHR-005 | Catalogue ingestion | ✅ | HYG v4.4 (CC BY-SA 4.0) to V 6.5, offline converter, indexed runtime file, attribution in file, credits and debian/copyright |
| SHR-006 | Realistic Solar System | ✅ | Sun, eight planets, Pluto, the Moon: J2000 elements, Meeus Moon, IAU rotation, real sizes and gravity; time warp to 100,000×; Phase 3 |
| SHR-007 | Realistic Sun | ✅ | 1.4.0 surface effects at real size; inverse-square light, eclipses, exposure by insolation; Phase 3 |
| SHR-008 | Earth | ✅ | Procedural continents from the game's own map, ocean glint, clouds and their shadows, ice, city lights, Rayleigh and Mie scattering; Phase 3 |
| SHR-009 | Lunar Frontier (explorable Moon) | ✅ | Procedural cube-sphere quadtree terrain to 0.65 m, maria, Pike craters, rocks, collision; worker streaming; Phase 4 |
| SHR-010 | Seamless planetary approach | ✅ | Floating origin (Phase 1b); from orbit to the ground with the impostor handing over at 80 px, no loading screen; Phase 4 |
| SHR-011 | Spacecraft physics | ✅ | 6DOF in Sol: quaternions, rigid-body rotation, RCS, assist and hold modes, Newtonian mode, landing on the ellipsoid; planar flight elsewhere; Phase 3 |
| SHR-012 | Landing system | ✅ | Gear legs, hull contacts, radar, slope, tilt, time to contact, callouts, warnings, damage, hover hold, dust; Phase 4 |
| SHR-013 | Astronaut exploration | ✅ | Tile-map on-foot locomotion since 1.4.0; Moon EVA with walk/lope/jump, suit O₂ and battery, lamp, samples, footprints, ship marker, helmet view; Phase 4 |
| SHR-014 | Deep-space objects | ✅ | M31, M42, B33, M16, M45, M1, M33, M51 drawn (procedural shapes at SIMBAD positions, sizes and catalogue surface brightness, with parallax); LMC, SMC, Sgr A* as catalogue entries; Phase 5 |
| SHR-015 | Observation system | ✅ | Telescope: 1–4096×, 0.5 m aperture with its diffraction limit, eye or long exposure ×3–×1000, identification, tracking, spectral class, distance, body facts, catalogue, PNG capture, journal log, pulsar light curve; labelled SIMULATED IMAGE; Phase 5 |
| SHR-016 | Interstellar space | ✅ | Eight TNOs, heliosphere regions and crossings, Kuiper belt, scattered disk and Oort cloud at realistic densities; 13 real systems, the star chart, the interstellar drive (FTL outside the physics), rebasing origin, skies from anywhere with extinction; Phase 5 |
| SHR-017 | Advanced phenomena | ✅ | Schwarzschild lensing integrated per pixel, shadow and photon ring, Shakura–Sunyaev disk with redshift and beaming (Cygnus X-1 only), dormant Gaia BH1, Vela pulsar beams, white dwarfs, giants, supergiants, binaries, Paczyński–Wiita gravity, tides, clock rate; simulated and approximated listed above; Phase 5 |
| SHR-018 | Eye adaptation | ✅ | GPU-measured luminance, temporal smoothing, manual (dark-adapted) mode, exposure compensation, adaptation speed 0.25–4× (Phase 6) |
| SHR-019 | Space audio | ✅ | Realistic (default) or Cinematic sound in space; nothing outside heard, sensor tones instead; cockpit engine vibration, RCS, creaks, hum, life support, alarms, radio squelch; suit fan, breathing by exertion, boot-borne steps, suit alarms; "Long Descent" approach track and 8 s crossfades; Phase 6 |
| SHR-020 | Graphics settings | ✅ | Style selector independent of quality; Low/Medium/High/Ultra/Custom; render scale and fullscreen resolution, shadows, terrain, star density, textures, MSAA, anisotropy, bloom, HDR buffers, exposure, atmospheric scattering, volumetric effects, lensing, view distance, vsync, frame limit; all persisted and validated; Phase 6 |
| SHR-021 | Performance | ✅ | Flight bench at 1080p High on the RTX 4060: 222 fps in 1.4.1; 151 fps mean after Phase 1b (median 6.5 ms, p99 8.8 ms, GPU 2.2 ms: CPU-bound, Python). Phase 2, same route, idle machine: astronomical 167.8 fps (median 5.72 ms, p95 8.11, p99 10.51, GPU 2.08 ms), cinematic 176.5 fps (median 5.51 ms, p99 8.57). Phase 3, Sol route (LEO, the Moon, Saturn) at 1080p High: 270 fps mean (median 3.27 ms, p95 5.26, p99 11.25, GPU 1.66 ms). Phase 4, Moon route at 1080p High: orbit at 40 km 211 fps (median 4.69 ms, p99 6.25, GPU 1.75 ms), landed 140.5 fps (median 7.02, p99 9.28, GPU 2.68), on foot 137.9 fps (median 7.07, p99 9.66). Phase 5, deep route (`--route deep`) at 1080p High: Cygnus X-1 disk with the lensing pass over the whole screen 236.7 fps (median 3.88 ms, p99 13.06, GPU 3.14 ms), Gaia BH1 strong field 256.6 fps (median 3.79, p99 5.91, GPU 2.96), telescope on M42 269.4 fps (median 3.20, p99 6.00, GPU 1.40). Phase 6 (final, 1080p High, i5-13450HX + RTX 4060): galaxy 181.5 fps (p99 7.03 ms), Sol 233.7 (p99 8.24), Moon orbit 198.0 / landed 135.9 / on foot 130.6 (p99 under 9.7), deep route 249–276 (p99 under 13.3): the 60 fps target is met everywhere. The deep-sky geometry cache took Sol from 218 to 234 fps. Details: `docs/performance.md` |
| SHR-022 | Saves | ✅ | Format 2 (real scale) with the format 1 migration and archive (Phase 1b); the Sol session, clock and course (Phase 3); the spacewalk, samples, footprints, landings and gear (Phase 4); the star system, origin, destination, systems visited and boundaries crossed (Phase 5); the suit's warnings and stride, every SHR-022 field checked through a save file, newer saves refused untouched (Phase 6) |
| SHR-023 | Tests | ✅ | Phase 1: 11 new tests. Phase 1b: 433 pass. Phase 2: 477 pass. Phase 3: 508 pass (GL included, on the RTX 4060): Meeus 47.a, the J2000 Earth, 2024–2025 eclipses and Mars opposition, rotation, rigid-body conservation, a stable LEO at 1000×, warp to lunar orbit, landing and impacts, the jump both ways, saves, the Sol scenes headless; nine Sol smoke stages. Phase 4: 536 pass: terrain determinism and seamless edges, Pike crater shapes, skirts, ephemeris velocity consistency, night inside craters, touchdown on the gear, hard and gear-up landings, gear, instruments, hover, walking, loping, jumping, samples and boarding, suit alarms and recall, lamp drain, saves with footprints, dust ballistics, the spacewalk keys headless; five Moon smoke stages and a Moon benchmark route. Phase 5: 585 pass (GL included): distances and binary orbits, quiet arrival points, Paczyński–Wiita gravity, exit distances, voyages there and back and cancelled, rebasing, saves with the system and old saves, heliosphere regions against Voyager 1, the heliopause crossing and its journal entry, Kuiper densities and determinism, populations, TNO distances, skies from other systems and extinction, deep-sky surface brightness and parallax, telescope optics, spectral classes, identification, tracking and logging, the pulsar light curve, the telescope key and star chart headless; 13 Phase 5 smoke stages and a deep benchmark route Phase 6: 607 pass (612 with the closed-loop life support tests, 2026-12-23) (GL included, RTX 4060): the 13-step integration route (`test_route.py`, pinned to 2026-12-27), settings and presets, persistence and bad values, the vacuum rule, cockpit and suit sound, music hysteresis, the squelch, the dust budget, every SHR-022 field through a save file, 1.4 sessions, newer saves refused, angular diameters, eclipse geometry, lunar gravity, orbital angular momentum; 50/50 smoke stages at 1280×720, plus 10 stages at Low with compact HDR and at Ultra |
| SHR-024 | Documentation | ✅ | README, CHANGELOG, and docs/: astronomical-realism, rendering, spacecraft-physics, planetary-exploration, stellar-catalogues, performance, controls, scientific-accuracy, asset-licenses; this document |

## Blockers and risks

- **HDR display output (SHR-020 "HDR").** The pipeline renders in HDR throughout, with a full or compact
  buffer option, but the window is SDR. SDL2's OpenGL path on Linux has no HDR (HDR10 or scRGB) swap
  chain. This needs a Vulkan or Wayland colour-management backend.
- **Cabin oxygen in Sol (resolved after 1.5.0, 2026-12-23).** The ship's cabin tank lasts 15 minutes, a
  rule kept from the original game; in Sol it runs on the real clock, so a careful real-scale Moon landing
  and moonwalk could outlast it. The owner chose closed-loop life support in Sol: the ship recycles 98% of
  the crew's oxygen (`sim.survival.CLOSED_LOOP_RECOVERY`, the ISS's water recovery) for 0.4 power per
  second, so a full tank lasts about 12.5 hours. Without power the loop stops, the tank drains at the full
  rate and the HUD says so. The galaxy keeps the 15-minute tank. The integration route no longer refills
  oxygen (`tests/test_life_support.py`, `tests/test_route.py`).
- **Web build.** There is no web build of this edition to keep compatible (see SHR-001).

- **The 2D game shares the save format.** The 2D game can't read format 2 saves (real scale). The
  remastered edition keeps reading format 1 through the migration, and keeps each slot's format 1 file.
- **The multiplayer server and clients must be upgraded together** (protocol 2). A server's stored worlds
  are upgraded as they load, like save files.
- **Close approach to a planet.** Only the Moon has quadtree terrain (Phase 4). Other solid bodies
  keep the smooth ellipsoid with shaded detail, and a spacewalk is possible only on the Moon.
- **Orbit lines in flight** were dropped: at real scale an orbit passes the ship as a straight line far
  thinner than float precision out there. The system map still shows orbits.
- **Catalogue source.** The HYG files on Codeberg are stored with Git LFS: the raw URL serves a pointer,
  the `media` URL the data (the converter refuses a pointer). Network is needed only to rebuild the
  catalogue on a developer's machine; the game stays offline.
- **The first sky of a flight** is built before its first frame (0.3–0.5 s for a dense region on high,
  measured under load); later ones build on a worker thread.
- **Game galaxies are flat** (every system lies in the game plane), so their real neighbour stars lie
  on the band's midline; the procedural population carries the galaxy's thickness.
- **Phase 3 simplifications.** Gravity is point masses (no J2 oblateness term), so low orbits do not
  precess; the Moon follows the main terms of the series (tens of kilometres from the full theory). The
  Earth's continents are the game's own coarse outlines, not survey data (no third-party imagery). Close
  to a planet the surface is the smooth ellipsoid with shaded detail (the Moon has terrain since Phase 4). On
  machines without floating-point depth the fallback draws bodies beyond 35% of the far plane in scaled
  space. Saturn's rings are almost edge-on in 2025–2026, as in reality, so from the ecliptic they look thin.
  The Earth map is built on a worker thread the first time (0.2–0.5 s); until then the Earth shows its
  oceans and clouds.
- **GL star-energy test on the Intel iGPU.** `tests/test_gl_sky.py::test_star_sprites_carry_their_flux`
  passes on the RTX 4060 (the target) and fails on the Intel iGPU for the faintest sprite (85% of its
  flux against a 10% tolerance): Mesa rasterises a 2.6-pixel point sprite over fewer pixel centres. The
  code is from Phase 2; run the GL tests with PRIME offload (`__NV_PRIME_RENDER_OFFLOAD=1
  __GLX_VENDOR_LIBRARY_NAME=nvidia`).
- **Phase 4 limits.**
  - The lamps don't cast shadows, and they light the terrain but not the meshes (the ship, rocks and the
    suit).
  - Footprints and dust exist only on the Moon.
  - The terrain needs floating-point (reversed-Z) depth. Without it, the Moon stays the Phase 3 impostor
    and collision uses the terrain heights.
  - The impostor's shading is procedural like the terrain but is not baked from it: at the 80-pixel
    handover the large maria and craters match, smaller details don't.
  - The Moon's face toward the Earth is the procedural one, not the real near side's map (no third-party
    imagery); Earth is visible in the sky from the near side by geometry.
