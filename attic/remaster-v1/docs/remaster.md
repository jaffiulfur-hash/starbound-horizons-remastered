# Starbound Horizons Remastered: design notes, inventory and status

The remaster is a 3D version of Starbound Horizons, built with Python 3, Pygame and ModernGL
(OpenGL 3.3 core, GLSL 330). It lives in `remastered/`, next to the untouched 2D game in
`starbound_horizons/`.

| | 2D original | 3D remaster |
| --- | --- | --- |
| Launch | `python -m starbound_horizons` | `python -m remastered` |
| Environment | `.venv` (`requirements.txt`) | `.venv-remastered` (`requirements-remastered.txt`) |
| Data | `~/.local/share/starbound-horizons` | `~/.local/share/starbound-horizons-remastered` |
| Tests | `tests/` (605) | `tests_remastered/` (44) |

## Status and resume point (2026-12-17)

* **SBH-001 to SBH-003: done.**
* **SBH-004: done.** Every scene with scenery is in 3D:
  * Flight: every system, body and entity of the flight view.
  * Landing descent (`Landing3DScene`): a fall towards the lit planet, with the original timing,
    background generation, veil, streaks and panel.
  * Planet surfaces on foot (`Surface3DScene`), added 2026-12-17 after the first report. The
    original tile map becomes relief (`remastered/gfx/terrain.py`): rock and the zone edge are
    cliffs, deep water and craters are sunk, dunes and vegetation are slightly raised. It is
    textured with the original chunk art and lit by the sun. The landed ship is the voxel model;
    the explorer, structures and deposits stand in the terrain as their original sprites. Vent
    plumes and storm streaks are 3D effects. The camera is tilted 40 degrees and follows with the
    original stiffness and lookahead. The rules are `sim/surface/session.py`, unchanged.
  * Takeoff keeps the original ascent: the 3D flight view under a fading veil.
  * Full-screen menus and panels (station, navigation map, journal, inventory, comms, rescue,
    save/load, settings) stay 2D on purpose: they are UI, not scenery.
* **SBH-005: done.** Tests, the graphics smoke test, the benchmark and the docs are in place. One
  gap: performance on the RTX 4060 has **not** been measured (see Performance).

**Resume here.** No milestone work is outstanding. Possible next steps, in order of value:
1. Measure on the RTX 4060 (`python -m remastered.smoke --bench --size 1920x1080`) with the NVIDIA
   driver loaded, and record the numbers in the Performance table.
2. A 3D ascent for `TakeoffScene` (now the original veil over the 3D flight view).
3. Interpolated relief (slopes instead of steps) and a smooth walking height on the surface; the
   explorer now stands on the height of the tile under it.

## Architecture

```
remastered/
  main.py           launcher: args, separate data dir, logging, friendly graphics errors
  app3d.py          RemasteredApp(App): the original loop with GLDisplay; scene overrides
  camera3d.py       Camera3D(Camera): the original follow/lookahead/shake, projected through 3D
  mathx.py          column-major 4x4 matrices, perspective, look_at (no NumPy)
  settings.py       remastered.json (camera, MSAA, render scale, FOV, texture filter, nebula, dust)
  legacy_import.py  read-only import of 2D saves; data-directory resolution
  smoke.py          real-GL smoke walk and benchmark (python -m remastered.smoke)
  gfx/display.py    GLDisplay(Display): GL 3.3 window, offscreen MSAA/render scale, HUD composite
  gfx/renderer.py   SpaceRenderer: draws the SpaceWorld; TitleBackdrop
  gfx/meshes.py     voxel rebuilds of sprites, rocks, spheres, station, rings (pure Python)
  gfx/shaders.py    GLSL 330 sources
  scenes/flight3d.py  Flight3DScene(GameplayScene)
  scenes/menus.py     title, pause, 3D graphics, controls, credits, import screens
```

**Separation.** The game rules are the original `starbound_horizons/sim/` package, unchanged. They
know nothing about the GPU, and they are what the tests exercise. Input (`core/input.py`), timing
(`core/timestep.py`: fixed 60 Hz step, frame time clamped to 0.25 s, at most 8 steps a frame) and
the scene stack are also the originals. Rendering is the only new layer.

**Wiring without editing the 2D code.** The original modules look up `GameplayScene` and
`MainMenuScene` by name when they need one: a new flight, loading a save, Continue, or Main Menu
from pause. In the remaster's process only, `install_scene_overrides()` points those two names at
`Flight3DScene` and `RemasteredTitleScene`. The 2D game, started on its own, never runs this code.
`tests_remastered/test_graphics_smoke.py::test_original_2d_entry_point_still_runs` checks that.

**Frame.** The scenes draw into `display.internal`, a 640x360 surface with alpha, exactly as before.
`Flight3DScene.render` clears it to transparent, submits a 3D frame, then runs the original HUD,
label and pointer code. `GLDisplay.present()` then:

1. Draws the 3D view (the window size times the render scale; MSAA in an offscreen target, then
   resolved and blitted).
2. Composites the HUD texture into the aspect-correct, optionally integer-scaled viewport. This
   pass has its own state: no depth test, straight-alpha blending, nearest sampling, and CRT
   scanlines and vignette in the shader.
3. Flips.

Opaque 2D scenes (station, map, ...) simply cover the HUD area.

**GPU resources.** Meshes, textures and VAOs are cached: LRU caches for voxel meshes, planet
textures and sprite textures, plus per-kind station meshes and per-variant instanced rocks. HUD
text uses the original font's glyph cache. When the window is reopened (fullscreen, window scale,
vsync), every GPU object is released and rebuilt on the new context. On exit, GPU objects are
released before `pygame.quit()`.

## Conventions

* **Units:** 1 world unit = 1 original pixel, so every simulation constant keeps its meaning.
* **Axes:** right-handed, +Y up. The original plane is y = 0: original `(x, y)` maps to world
  `(X = x, Y = 0, Z = y)`. Original +y (down the screen) is world +Z.
* **Headings:** the original angle (0 = +x, clockwise on screen) becomes a yaw of `-angle` about +Y
  (`mathx.heading_to_yaw`).
* **Matrices:** column-major tuples of 16 floats (GLSL layout), column vectors, `P @ V @ M`, OpenGL
  clip space. `perspective(fov, aspect, 4, 30000)`.
* **Camera-relative rendering:** the galaxy spans hundreds of thousands of units (the start
  position is around (16590, -164305)). Every position has the camera focus subtracted on the CPU
  in 64-bit floats before it reaches the GPU, so nothing jitters far from the origin.
* **Framing:** the eye distance is chosen so that the 640x360 HUD area spans 360 world units
  vertically at the focus, the same framing as the original view. With the camera straight down, it
  matches the 2D camera pixel for pixel (`test_straight_down_camera_matches_the_2d_camera_one_to_one`).
* **HUD mapping:** `Camera3D.project()` goes world -> clip -> window pixels -> HUD pixels through
  the HUD viewport rectangle, so the original labels, brackets and pointers land on the 3D objects
  at any window size or aspect ratio.

## SBH-001 inventory

The original game was run headless and traced from launch: title, then New Flight, then flight,
docking, landing and save/continue. The numbers below were measured with
`starbound_horizons/sim/ship.py` at the fixed 60 Hz step. "Source" is the code they come from.

| Feature | Source | 3D behaviour | Parity check |
| --- | --- | --- | --- |
| Fixed 60 Hz simulation, frame clamp 0.25 s, at most 8 steps a frame, no catch-up after stalls | `core/timestep.py`, `core/app.py` | Unchanged; render-time interpolation with `alpha` as before | `test_flight_is_identical_at_30_60_and_144_fps` |
| Flight model: thrust 150 px/s², reverse 70, turn 210°/s, top speed 230 px/s, brake 180 px/s², radius 6, restitution 0.45 | `sim/ship.py` `ShipSpec` | Unchanged; the ship banks visually into turns (roll only, no rule effect) | `test_original_flight_numbers` (from rest: 1 s of thrust gives 150 px/s and 76.25 px; braking stops it in 0.83 s; 0.5 s of turning gives 105°) |
| Camera: follows the ship, stiffness 7/s, velocity lookahead 0.3 s (at most 80 px), impact shake | `render/camera.py` | Same tracking (subclassed). Overhead mode keeps north up with a 24° tilt; optional chase mode (48°, yaw lag 3.2/s, V to switch, C to recentre) | `test_the_camera_never_changes_gameplay`, `test_chase_yaw_lag_is_frame_rate_independent` |
| View of objectives and hazards: 640x360 world px | `render/display.py` | The same framing at the focus; perspective shows a little more towards the top | `test_straight_down_camera_matches_the_2d_camera_one_to_one` |
| Collisions: world-space circles; bolts use ray (swept) tests | `sim/physics.py`, `sim/world.py:_collide`, `_fire` | Unchanged. Visible meshes are sized to the same radii (voxels: 1 unit per sprite pixel; rocks, planets, stars and stations scaled to their radius) | `test_collisions_happen_in_world_space` |
| Mining laser (range 120, ray cast) | `sim/mining.py` | Additive beam from the nose to the hit point; original target brackets and ore bar | `test_mining_laser_extracts_ore` |
| Docking (45 px, 40 px/s relative) opens the station | `sim/station.py`, `scenes/station.py` | Unchanged original station screen | `test_docking_opens_the_original_station_screen` |
| Landing descent and planet surfaces | `sim/surface/`, `scenes/surface.py` | 3D descent and 3D terrain (`Landing3DScene`, `Surface3DScene`); takeoff is the original veil over 3D flight | `test_surface.py` (terrain heights follow passability, mesh coverage, land, walk, take off, pause, same positions as a bare `SurfaceSession`); smoke steps 07 and 08 |
| Stars (7 classes plus white dwarfs, radius 10 to 88) | `sim/universe/objects.py` | Emissive spheres with limb darkening and a corona glow; light source for their system | Smoke screenshots |
| Planets and moons, rings, atmospheres | `render/planet_art.py`, `sim/universe/planets.py` | Spheres textured with the **original planet art**, projected from above, lit by the system's star, atmosphere rim colour; tilted ring bands | Visual (`02-flight-overhead.png`) |
| Stations (5 kinds) | `render/sprites.py` `STATION_ROWS` | Ring stations after the sprite: hub, spokes, trim in the kind's colour, blinking docking lights | Visual |
| Asteroids, belts, fragments | `render/sprites.py`, `sim/mining.py` | Instanced low-poly rocks with the sprite's tone set (same RNG sequence) | `test_asteroid_tones_follow_the_original_sprite_rng` |
| Player ship, hostiles, derelicts, beacons | `SHIP_ROWS`, `HOSTILE_ROWS`, `DERELICT_ROWS` | Voxel rebuilds of the sprites (1 unit per pixel), with faction colours | `test_ship_voxels_keep_the_sprite_silhouette` |
| Comets, anomalies, gas pockets, salvage, bolts, sparks, ore, flames, shields, brake ring | `scenes/gameplay.py` | 3D nucleus with a glowing tail; expanding rings; the original gas sprite on a plane below the ship; spinning pods; additive billboards | Visual |
| Parallax starfield and nebula | `render/parallax.py` | Direction-only starfield and nebula (they turn with the camera, never move with it); space dust fixed in world space gives the parallax | Visual |
| HUD, labels, edge pointers, scan panel, notifications, hints, touch HUD | `scenes/gameplay.py` | The original code and bitmap font at 640x360, projected through the 3D camera | `test_hud_labels_follow_the_3d_projection` |
| Menus: title, pause, settings, rebinding, save/load | `scenes/*.py` | Reused. New: 3D title backdrop, a "REMASTERED" mark, 3D Graphics, Controls and Credits screens | `test_pause_resume_and_return_to_title` |
| Audio: synthesised effects and music, volumes | `audio/` | Unchanged; runs silent without a device (the original's handling) | n/a |
| Saves: 3 slots plus autosave, versioned JSON, checksum, backups, autosave every 300 s | `core/saves.py` | Same format, in the remaster's own folder; optional read-only import of 2D saves | `test_save_round_trip_and_continue`, `test_legacy_import.py` |

**Observed, not assumed:** the numbers above, the start next to the home station ("Kryox Dock"
for seed 12345), the HUD layout, and that the simulation never reads the camera (checked in code
and by tests).

**Assumed:** "turning response" means the turn rate (rotation is direct; there is no angular
inertia). The banking roll is an addition for readability.

**Mechanics tied to pixels, frame rate or screen coordinates:**

* The simulation is in world pixels with a fixed dt, so it does not depend on the frame rate.
* The camera's `is_visible` and `world_to_screen` are used only for culling and HUD placement. Both
  are reimplemented through the projection.
* Planet lighting was quantised to 16 directions in the sprite cache. It is now real lighting.
* The touch layout and HUD stay in 640x360 HUD space.
* Nothing in the rules depends on sprite rectangles.

## Consequential changes

* No game rule or balance value was changed.
* The HUD stays at 640x360 and is scaled up (nearest sampling, optional CRT). This keeps the
  original typography and layout.
* Remaster-only keys V and C are raw keys, so they never clash with rebindable actions.
* The original has no credits screen. The remaster's credits describe the original game and the
  remaster without inventing names.

## Performance (measured, not projected)

`python -m remastered.smoke --bench --size 1920x1080 --frames 600`. The frame rate is uncapped
and vsync is off. The scene is the home-system start with scripted thrust, turning and mining
laser.

| Renderer | Resolution | MSAA | Overhead mean / p95 | Chase mean / p95 | GPU-side 3D |
| --- | --- | --- | --- | --- | --- |
| Mesa Intel Graphics (RPL-S, UHD 770 iGPU), GL 4.6 core, Mesa 25.0.7, hardware | 1920x1080 | 4x | 60.4 FPS, 16.6 / 26.3 ms | 63.0 FPS, 15.9 / 22.0 ms | ~4 ms |
| Same | 1920x1080 | off | 68.4 FPS, 14.6 / 20.9 ms | 68.3 FPS, 14.7 / 21.8 ms | ~3.5 ms |

The bench does not tick the simulation (dt = 0), so these frame times exclude it. The time that
remains is Python on the CPU: the original HUD drawing, building the frame and the buffer flip. A
cProfile of normal play (simulation running) shows about 15.7 ms a frame.

**RTX 4060: not measured.** The NVIDIA driver was not loaded on this machine (`nvidia-smi` could
not reach it), so every number here is from the Intel iGPU. On the RTX 4060 the ~4 ms of GPU work
will be smaller, but the CPU-bound part will not change. Run the same command there to get real
numbers.

## Tests

* `tests_remastered/` (headless except the GL smoke test): camera maths, meshes, settings,
  simulation at 30, 60 and 144 FPS, camera independence, collisions, mining, docking, pause, resume
  and title, save round trip and Continue, surfaces (terrain mesh, landing, walking, takeoff, pause, parity with the original session), the 2D save import (valid, malformed, foreign,
  too-new version, tampered, folder sharing), separate data directories, and the 2D entry point.
* `tests_remastered/test_graphics_smoke.py::test_opengl_smoke` runs `remastered.smoke` on the real
  display. It walks through startup, title, flight in both cameras, a resize to another aspect
  ratio, pause (simulation frozen), resume, landing (descent), walking on the surface, takeoff and
  shutdown. Each screenshot must show content, and the
  test fails on any exception. It is skipped without a display.
* The original `tests/` suite (605 tests) still passes in the original `.venv`.
