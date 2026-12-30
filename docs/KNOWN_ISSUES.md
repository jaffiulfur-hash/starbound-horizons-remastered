# Known issues

From the audit of 1.15.0 on 2026-12-29. Each entry says how it is known: **reproduced** (seen in a run),
**read** (found by reading the code, not yet reproduced) or **observed** (seen once, not investigated).
Roadmap numbers (`FE-…`) refer to `docs/DEVELOPMENT_ROADMAP.md`.

## Fixed on `fable-enhancements`

| Issue | How it was known | Fix |
| --- | --- | --- |
| **The stellar wind never moved.** In `Renderer.heliosphere` the `u_time` entry sat behind a comment on the same line, so the particle shader's clock stayed at 0: wind, photons and neutrinos stood still and flare particles were normally invisible. In the code since at least 1.10.0. | Read, then the particle scanner screen compared before and after on the GPU | `gfx/renderer.py`; a test now checks that every uniform the particle shader declares is passed |
| **A graphics test failed depending on what ran before it.** `test_grade_keeps_black_dark_and_cool` read a texture it had never filled, which is undefined in OpenGL. It failed in the full run on Mesa's nouveau driver and passed alone. | Reproduced in the baseline run (1 failed, 263 passed before the run stopped) | The test fills its texture with zeros |
| **A star picked on the map looked different on every launch,** and unlike the same star in flight: its look was seeded with Python's `hash()` of a string, which changes per process. | Read | `scenes/navmap.py` uses the system's own seed |
| **Two worker failures were silent.** A failed terrain or rock worker on the Moon was absorbed without a log line (the chunk was rebuilt on the main thread; the rocks were dropped). | Read | `gfx/lunar.py` logs both with the traceback |
| **Ringed gas giants lost their rings in six-axis flight,** and in the galaxy view rings and planet cast no shadow on each other. | Read, then seen on the GPU | `sim/planet/rings.py` is the one definition for both views; the galaxy shaders draw both shadows (FE-004) |
| **Ambience and interface sounds could not be set apart from effects.** | Feature gap | Two new volume settings; older configs keep their mix |

## Open: likely defects

| # | Issue | Known by | Plan |
| --- | --- | --- | --- |
| 2 | **Rocks can paint over rings, atmospheres and coronas that are in front of them.** `Renderer.finish` draws the instanced rocks after the deferred transparents, which write no depth. | Read | FE-003 |
| 3 | **Mission markers vanish with distance.** `SpaceWorld.mission_target_position` only searches the loaded 3×3 sectors, so the HUD marker of most missions disappears until you are close. The function's own description says so, so this is a limit rather than a slip: a fix needs missions to carry their target's galactic position (only rescues do). | Read | FE-012 |
| 4 | **Fast ships can pass through small rocks in six-axis fields.** The rock test is an overlap at the end of the substep, not a sweep (rocks from 4 m, ship 6 m). | Read | FE-007 |
| 5 | **Without `GL_ARB_clip_control` the ground never draws in six-axis flight** (`gfx/moonview.py`); only the planet's disc shows. Affects old drivers and some OpenGL 3.3-only hardware. | Read | FE-003 |
| 6 | **Very large streaks cross the screen in the particle scanner view** close to a star (near-camera particles). Present before and after the wind fix. | Observed in `smoke --only scanner` | FE-005 |
| 7 | **The refinery switch has no control.** `refinery_enabled` is saved and obeyed, but nothing in the interface changes it. | Read | FE-008 |
| 8 | **A leftover type import** of `core.touch`, which no longer exists (`core/scene.py`, under `TYPE_CHECKING`, so harmless at run time), and unused `touch_*` config fields. | Read | FE-002 |
| 9 | **Unused imports and functions** in `gfx/renderer.py`, `scenes/title.py`, `sim/warp.py`, `sim/world.py`, `sim/sky.py`, `gfx/humanoid.py`; an unused `u_bloom_wide` uniform in the post shader. | Read (name search) | FE-002 |
| 10 | **`docs/rendering.md` gives the wrong texture sizes** for planet and ground maps (those are the Earth map's; baked maps cap at 2048/2048/4096/4096). | Read | FE-002 |

## Open: limits by design

- **No software renderer.** OpenGL 3.3 is required; without it the game explains and exits. A CPU OpenGL
  driver (llvmpipe) works but is slow.
- **Traffic** (`sim/traffic.py`) is seen at stations in the galaxy view only: not in six-axis flight, not on
  the maps, and not between stations. Its ships fly fixed paths: the player's ship passes through them, they
  cannot be destroyed or hailed, and raiders ignore them. A ship that was fired on and ran is back on its
  timetable after a load. Goods move only at markets the player has opened, and only while the player is
  near the station.
- **Galaxies beyond the first are unreachable** in single player, although the generator can build them.
- **No combat or NPC ships in six-axis flight.**
- **In the galaxy view** the air adds light but does not dim the ground under it (single scattering, eight
  samples a ray, drawn additively), and only one star lights a body in a binary. Moons and planets do not shadow each other there.
- **Rings are drawn as one transparent sheet,** so the part passing in front of a bright planet is faint.
- **Eclipse shadows on distant bodies were not checked by eye.** The choice of which bodies shade which is
  tested, and the shader that draws the shadow is the one the Earth and Moon already used, but at real
  scale a moon's shadow on its planet is too small to stage for a screenshot.
- **In a total eclipse the picture brightens instead of darkening:** eye adaptation lifts the exposure until
  the ground is white (observed from 300 km over a moon in its giant's shadow). Older than this branch.
- **Ship, station and rock shadows need the optional Vulkan ray tracer**, which is off by default.
- **Outposts' lights are seen from space only:** close to the ground (below about 300 km, where terrain replaces
  the planet's disc) there are no lights and nothing built at their sites. They mark worlds with a station in
  orbit; moons and worlds without a station stay dark.
- **Missions cannot fail or expire;** abandoning one deletes it.
- **Docking has no alignment step:** within 150 m and under 80 m/s, a key press docks.
- **Sound and the network keep running** while the developer tools pause the simulation.

## About this machine

On 2026-12-29 the game ran on **Mesa's nouveau driver** (`NV197`, Mesa 25.0.7), not NVIDIA's own driver
that `docs/performance.md` was measured with (620.70.10). Frame rates on the two are not comparable, and
the test in the second row above only failed on nouveau. `nvidia-smi` is not installed.

## Failing tests, on `main` too

Three tests fail on this machine, identically on `main` and on the branch (checked in a clean worktree of
`main`). All three draw on the GPU, and the driver prints `nvc0_program_upload: shader too large to fit in
code space` while they run, so the likely cause is the nouveau driver, not the game. Not yet confirmed on
NVIDIA's driver.

- `tests/test_raytrace.py::test_a_rock_shades_the_ground_under_it[copying]`: no shadow is drawn.
- `tests/test_raytrace.py::test_polished_metal_mirrors_what_is_beside_it[copying]`: no reflection is drawn.
- `tests/test_texpack.py::test_generated_sets_tile_and_have_sane_normals`: the generated hull texture comes
  back flat grey.

The last one means the texture-pack generator may produce blank textures on nouveau without saying so.

## Test status

Baseline on `main` (2026-12-29, Python 3.13, headless): the run stopped at its first failure after
**263 passed, 1 failed, 12 skipped** (11 need `SBH_GL_SMOKE=1`, 1 is Windows-only). That run stopped
about a quarter of the way through the suite. The whole suite on the branch: **877 passed, 3 failed, 22
skipped** in 6 min 10 s (the three above; the skips need `SBH_GL_SMOKE=1`, Windows, a voice model,
`glslangValidator` or memory sharing between OpenGL and Vulkan).
