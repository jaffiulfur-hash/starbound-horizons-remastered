# Architecture

Written 2026-12-29 from an audit of version 1.15.0 (`main` at `65264e6`). It describes the code as it is.
`docs/remaster.md` is the older history of how it got here; `docs/rendering.md` has the rendering detail.

## What the project is

Starbound Horizons Remastered is a 3D space exploration game in Python 3 (3.10+; developed on 3.13), on
**Pygame 2.6** (window, input, mixer, interface drawing), **ModernGL 5** (OpenGL 3.3 core, every 3D pixel)
and **numpy**. Optional: `piper-tts` (voiced dialogue) and `vulkan` (ray-traced shadows on capable cards).

| Thing | Where |
| --- | --- |
| Entry point | `python -m starbound_remastered` → `starbound_remastered/main.py:main` (console script `starbound-horizons-remastered`) |
| Dedicated multiplayer and update server | `starbound_server/` (`starbound-server`) |
| Tests | `tests/` (76 files), headless through SDL's dummy drivers; real-GPU checks behind `SBH_GL_SMOKE=1` |
| Real-GPU smoke test and benchmark | `python -m starbound_remastered.smoke` |
| Packaging | `debian/`, `packaging/` (Debian packages, Windows installer through PyInstaller and Inno Setup) |
| A separate game, with its own CI and tags | `starbound-horizons-online/` (not covered here) |
| Retired first attempt, kept for reference | `attic/` |

Player data lives outside the repository: `~/.local/share/starbound-horizons-remastered` (or
`$SBH_REMASTERED_DATA_DIR`, or `--data-dir`) holds `config.json`, logs, `saves/` and caches.

## Layers

About 69,000 lines of Python in the game package. Dependencies point downwards only: `sim` and `content`
never import `gfx`, `scenes` or `ui`.

| Package | Size | Role |
| --- | --- | --- |
| `core/` | 16 files, 2.7k lines | App and main loop, fixed timestep, scene stack, config, saves, input map, logging, GPU detection, developer tools |
| `sim/` | 72 files, 24.7k | Every game rule: the world, ship, physics, economy, combat, missions, story, the procedural universe, and the six-axis simulation in `sim/sol/` and `sim/planet/` |
| `content/` | 18 files, 3.0k | Data tables: items, upgrades, hostiles, stations, resources, story scripts, music and sound definitions |
| `gfx/` | 35 files, 18.9k | Window and post-processing, renderer, GLSL sources, procedural meshes and textures, per-scene 3D views |
| `scenes/` | 25 files, 11.7k | One class per screen; glue between `sim`, `gfx`, `ui` and `audio` |
| `ui/` | 12 files, 3.4k | The canvas (text, panels), widgets, theme, the two HUDs |
| `audio/` | 8 files, 3.2k | Synthesised effects and music, the mixer manager, voices |
| `net/`, `platform/` | 10 files, 1.6k | Multiplayer client and update checks; per-OS behaviour |

## Main loop

`core/app.py:App.frame`, once per rendered frame:

1. The frame limiter sleeps (30 fps unfocused, `background_fps` minimised).
2. OS events become actions (`core/input.py`, rebindable) and go to the top scene.
3. **Fixed 60 Hz simulation:** `core/timestep.py` accumulates real time and runs 0 to 8 steps of
   `scene.update(1/60)`. Frames over 0.25 s are clamped and a backlog past 8 steps is dropped. `alpha`
   interpolates rendering between steps.
4. Audio: the top scene names its music and holds its loops; `AudioManager.update` fades and crossfades.
5. Render: 3D into the HDR target, the interface onto a pygame surface, post-processing, present.

**Scenes** (`core/scene.py`) form a stack with deferred push, pop, replace and reset. Only the top scene
gets input and updates. Drawing starts from the highest scene that is not an overlay, so menus show the
live scene blurred behind them.

## The two flight regimes

Both share one `SpaceWorld` (cargo, credits, gauges, journal, missions).

| | Galaxy plane | Six-axis |
| --- | --- | --- |
| Code | `sim/world.py`, `sim/ship.py`, `scenes/flight.py`, `gfx/space.py` | `sim/sol/session.py`, `sim/sol/flight.py`, `scenes/solflight.py`, `gfx/solar.py` |
| Where | The procedural galaxy | The Solar System, 13 real star systems, and **planetfall** on any procedural world below 300 km |
| Motion | 2D, semi-implicit Euler, floating origin | 3D rigid body with quaternions and an inertia tensor, leapfrog, substeps sized to the orbit |
| Gravity | Inverse square from stars, planets, moons (`sim/gravity.py`) | Real ephemerides, drag, entry heating |
| Time | 1× | Warp to 100,000× (on rails above 10×) |
| Combat and NPC ships | Yes | No |
| Travel | Warp, cruise, jump, story jump, autopilot orders | Warp trips, interstellar voyages, attitude holds, hover, autoland |

Multiplayer uses the galaxy plane and the older top-down landing zones (`scenes/surface.py`).

## Collision

- **Galaxy ship:** swept circle against each obstacle in the obstacle's own moving frame, up to four bounces
  (`sim/world.py`, primitives in `sim/physics.py`). The broad phase is a linear scan of nearby sectors with
  bounding-box and orbital-band rejection; there is no spatial index, and the object counts have not needed one.
- **Hostiles:** pushed out of rocks only (`sim/combat.py`).
- **Traffic** (`sim/traffic.py`): none, except that the player's bolts stop at its ships. Its ships are placed
  from the clock, not simulated.
- **Six-axis ground:** spring-damper contacts on the landing gear and hull (`sim/sol/landing.py`).
- **Six-axis rocks:** a numpy overlap test over at most 260 rocks at the end of each substep (not swept).

## Procedural universe

`sim/universe/`. Everything derives from one universe seed through `core/rng.py` (`splitmix64` hashing of
seed and coordinates), so nothing depends on visit order or on Python's own `hash`.

```
Universe (seed) → Galaxy (5 to 9; single player uses the first) → Sector (10 ly square, 0-3 systems, 0-4 points of interest)
  → Star system → star, planets, moons, belts, stations (generated on first visit, cached on the system)
```

- `generator.generate_sector` is a pure function of (seed, galaxy, x, y).
- `streaming.py` keeps 3×3 sectors active and 5×5 prefetched, in an LRU of 49, building about one sector a
  step inside a 2 ms budget. The map has its own 600-sector cache (`sim/navigation.py`).
- A save stores the seed and the player's **changes** only: journal, discoveries, charted sectors, mined
  and destroyed rocks, markets visited (`sim/snapshot.py`).

## Rendering

No software renderer exists: without OpenGL 3.3 the game logs the reason, shows a dialog with driver advice
and exits (`main.py`). A CPU driver such as llvmpipe is accepted if it offers 3.3. `App(headless=True)`
(tests only) creates no context and draws no 3D.

**Targets** (`gfx/window.py`): HDR colour (RGBA16F, or R11G11B10F "compact"), optional MSAA, reversed-Z
32-bit float depth with an infinite far plane, six bloom levels, quarter-resolution flare and light-shaft
buffers, a 128² luminance pyramid for eye adaptation.

**Frame order:**

1. `begin_frame`: one step of any background bake; clear the HDR scene.
2. The scene's view draws: sky cube and stars, then bodies, stations, ships and effects. Six-axis adds
   shadow cascades, terrain chunks and black-hole lensing.
3. `Renderer.finish`: queued opaque meshes (optionally ray traced), deferred transparents (rings,
   atmospheres, coronas, gas), instanced rocks, additive effects, half-resolution soft glows.
4. `end_frame`: MSAA resolve → eye adaptation → cutscene depth of field and motion blur → bloom → light
   shafts → lens flare → exposure, ACES tone mapping, grade, vignette, grain → sharpening upscale if the 3D
   resolution is below the screen's → the interface → flip.

**The interface** is drawn by pygame into an alpha surface at game resolution and uploaded in 16-row bands,
only where something was drawn, then blended over the tone-mapped picture. It is therefore independent of
the 3D render scale and takes no bloom.

**Quality.** `display.quality` is low, medium, high or ultra. Nine detail settings (shadows, terrain, star
density, textures, anisotropy, atmosphere, effects, lensing, view distance) follow it or are set one by
one, which makes the preset read *Custom*. MSAA, render scale, bloom, HDR format and ray tracing are
separate switches that presets do not touch.

**Bodies.** Planets and moons are ray-traced impostors (one quad each) textured from octahedral maps baked
on the GPU from the body's seed (`gfx/planetmaps.py`, `gfx/bake.py`), with clouds, terminator and
atmosphere. Stars are animated procedurally (`gfx/starfx.py`): granulation, spots, flares, corona,
prominences and a particle heliosphere.

## Audio

`audio/manager.py`. Every sound and track is synthesised with numpy (`audio/sfx.py`, `audio/composer.py`)
in a separate low-priority process and cached as PCM under `<data>/cache/audio`. Two music channels
crossfade; one reserved channel per ambient loop; one for dialogue, which ducks the music; the rest are
shared by effects, which can be panned. Volume is master × one of four settings: music, effects, ambience,
interface (`content/sounds.py` assigns each sound its bus). Without an audio device every call is a no-op.

## Saves and settings

- **Saves** (`core/saves.py`): three slots and an autosave every 300 s, as JSON with a format version
  (currently 2), a CRC-32 of the world, and a summary for the menus. Writes are atomic (temporary file,
  fsync, rename). The previous valid file is kept as `.bak` and loading falls back to it. Migrations run
  version by version; a file from an older format is archived for good before it is first overwritten; a
  file from a newer game is refused.
- **Settings** (`core/config.py`): dataclasses validated field by field on load (wrong types and unknown
  keys fall back to defaults, ranges are clamped). An unreadable file is moved aside, not deleted.

## Developer tools

- **F3** (or `--debug`, which also makes the log verbose): frame rate, time per phase, draw calls and
  triangles, resolutions, GPU time per frame from timer queries, and the scene's own lines.
- **`--dev`** or `SBH_DEV=1` (`core/devtools.py`): adds a frame-time graph with percentiles, memory and
  object counts, simulation pause (F6) and single step (F7). Without the flag none of it exists.
- `python -m starbound_remastered.smoke`: screenshots and blank-image checks of about 70 screens on the
  real GPU, and scripted benchmark routes with frame-time percentiles.

## Conventions

- Docstrings explain why; module docstrings describe the design. Tags such as `SH-018` and `SHR-020` in
  comments are the milestone numbers of the 2D game and of the remaster. The enhancement roadmap uses `FE-`
  numbers so the two are never confused (`docs/DEVELOPMENT_ROADMAP.md`).
- Tests are named for the behaviour they check and run headless. Anything that needs a GPU skips without one.
- Player-facing changes go in `CHANGELOG.md` and `debian/changelog`; the version is in
  `starbound_remastered/__init__.py` and `pyproject.toml`.
