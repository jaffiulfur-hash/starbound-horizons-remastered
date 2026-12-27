# Starbound Horizons Remastered: architecture, status, resume point

Last updated 2026-12-18.

## What this is

This is the 3D edition of Starbound Horizons, kept as its own project. The original 2D game in
`~/starbound-horizons` is untouched: its git status shows only the owner's own work in progress, and its
605 tests pass. This edition never imports it.

- The game rules (`sim/`, `content/`, `audio/`, `core/`, `platform/`) were copied once from the original's
  working tree (starbound-horizons 0.1.0), with the package renamed. They are otherwise unchanged:
  - the touch and Android code was dropped;
  - the 640x360 and CRT settings were dropped;
  - the 3D display settings were added;
  - the data directory is `starbound-horizons-remastered`.
- Save files keep the same format. The 2D game writes version 1; since the Lunar Frontier update (Phase 1b)
  this edition writes version 2 (real scale) and reads version 1 through the migration in `core/saves.py`,
  so 2D saves still import by copying them. A slot first written in version 1 is kept as `<slot>.v1.json`
  when it is next saved.

## Architecture

| Layer | Files | Notes |
| --- | --- | --- |
| Window, post | `gfx/window.py` | pygame `OPENGL` window, then a ModernGL 3.3 core context. Renders to an HDR RGBA16F target with MSAA at render scale. Depth is reversed-Z in a 32-bit float buffer (`gfx/depth.py`: `glClipControl` 0..1, cleared to 0, `>` test; the CPU keeps the GL projection and `depth.gpu()` converts it at upload), so thin parts don't z-fight out to the 60 km far plane; without `ARB_clip_control` it falls back to 24-bit standard depth. Post-processing: 6-level bloom (NaN-safe), ACES tonemap, vignette, dither; mip blur behind menus; fade and flash. The UI is a full-resolution pygame surface composited on top. |
| Renderer | `gfx/renderer.py`, `gfx/shaders.py` | GGX lighting with per-vertex materials. Procedural planets, stars and gas clouds. Instanced asteroids. Additive FX: glow, beam, tapered jet, ring. The nebula sky is baked once per seed into a cubemap (it used to cost about 20 ms a frame on the iGPU). Terrain detail comes from a tiling noise texture rather than hashed noise. Planets, stars, gas clouds and ring discs read their value noise from a tiling 64³ texture (`shaders.NOISE_TEX`), one fetch per sample instead of eight hashes; lava cracks use `fbm_exact`, which reads the same lattice with full-precision blending, because hardware filtering's 8-bit weights make a thin threshold band ragged. |
| Baked textures | `gfx/bake.py`, `gfx/planetmaps.py`, `gfx/materials.py` | Procedural textures rendered on the GPU and kept in VRAM. **Planets:** each world gets octahedral albedo+roughness, height-gradient+lava-mask and cloud maps, from 256² up to 4096² as it grows on screen (about 2 texels per screen pixel), under an LRU budget of 256–1280 MB by quality. **Surfaces:** each landing zone gets a texture array of tileable ground materials (regolith, rock, sand, snow, ice, grass, crust, crystal, basalt, metal; luminance, height and normal) up to 4096², picked per tile and biome and blended at tile borders by height, with triplanar rock on steep slopes. A first pass at 256/128 is baked at once; the full size is baked a 128² tile at a time by `Bakery`, which keeps baking under about 2.5 ms of GPU per frame, measured by timer queries read 4 frames late so the CPU never waits. Size caps: 2048 on low/medium and on integrated GPUs at high; 4096 on high, and on ultra everywhere. There is no disk cache: baking takes 1–2 s on the RTX 4060 and 3–6 s on the iGPU, while 4K maps would be 85 MB or more per planet to load. |
| Models | `gfx/meshes.py` | Procedural meshes: player ship, 3 hostile classes, 5 station kinds, derelicts, asteroids, explorer, landed ship, structures, crystals. Winding is verified by tests. |
| Cameras | `gfx/camera.py` | `HoverCamera` is the only flight camera: a spring chase that turns with the ship, with shake and wheel zoom. `orbit_view` and `look_view` are for menus. |
| Views | `gfx/space.py`, `gfx/hangar.py`, `gfx/terrain.py`, `gfx/starmap.py` | Each draws the 3D world of one scene. |
| UI | `ui/canvas.py`, `ui/widgets.py`, `ui/theme.py`, `ui/hud.py` | Quicksand and DejaVu fonts, frosted panels, menus with mouse support, the flight HUD with in-world labels and edge pointers. |
| Scenes | `scenes/*.py` | title, flight, pause, station (hangar), surface (landing, walking, takeoff), navmap (3D chart), inventory, journal, comms, rescue, saves (load, save, import), settings (with rebinding), info (controls, credits). |
| Import | `core/legacy_import.py` | Lists the 2D saves and copies one after validating it. Read-only on the legacy folder. |
| Checks | `smoke.py`, `tests/` | 185 tests (`tests/test_textures.py` checks bake sizes, the material table, seamless tiling and the planet-map LRU budget on a real GL context). The GPU smoke test covers 11 screens. `--bench` gives frame-time statistics. |

The flight logic (`scenes/flight.py`) is ported from the original `scenes/gameplay.py`. It has the same
actions, notices, sounds, autosave and effects. Only the drawing and the camera are new.

## Status: SBH-001 to SBH-005

All five milestones are done for this separate project. Every screen of the original exists in 3D or over
a live 3D scene.

**Verified** (on 2026-12-17, Debian 13, Mesa 25.0.7, Intel Raptor Lake-S UHD iGPU):
- `pytest`: 176 passed, including `SBH_GL_SMOKE=1` (a real window, all 11 screens rendered and checked
  as non-blank).
- Screenshots were reviewed by eye for: title, flight (cruise, thrust, mining), pause, station (five
  tabs), surfaces (rocky, volcanic, ocean, desert, storm, descent, takeoff), star map (four zooms plus the
  system view), comms (three modes), journal, inventory, rescue, load, save, import, settings,
  rebinding, controls, credits, and resize.
- Real frame times at 1920x1080 with MSAA 4x and quality High, measured on the **Intel iGPU only**:

  | Scene | Median frame |
  | --- | --- |
  | Flight, 30 s scripted benchmark | 13.6 ms (70.0 FPS mean, p95 16.8 ms, p99 31.0 ms) |
  | Star map | about 15.5 ms (was 25: the galaxy cloud is now an instanced GPU buffer drawn at half resolution) |
  | Surface | about 18.5 ms (was 26–32: terrain and model detail noise now come from a tiling noise texture) |
  | Station hangar | about 19 ms (was 27: same noise change, plus cached UI gradients) |
  | Title / settings backdrop | about 16–17 ms (was 19–28 before planets moved to texture noise) |

  One planet filling the 1080p screen, GPU time of that draw alone (timer queries):

  | Planet | Hashed noise | Texture noise |
  | --- | --- | --- |
  | Rocky, desert, oceanic, frozen, with clouds | 30–32 ms | 8.4–10.5 ms |
  | Volcanic, with clouds | 37 ms | 12.3 ms |
  | Gas giant | 16 ms | 5.5 ms |

  On the RTX 4060 the same draws went from 1.0–1.6 ms to 0.2–0.8 ms. Patterns changed (new random
  lattice) but the look did not: compared side by side for every planet kind, close up and whole-disc.

- Real frame times on the **RTX 4060 Laptop GPU** (driver 620.70.10, PRIME render offload), 1920x1080,
  MSAA 4x, quality High, vsync off. `bench.json` and the smoke report name the NVIDIA renderer, and the
  11 smoke screenshots match the iGPU ones by eye:

  | Scene | Median frame |
  | --- | --- |
  | Flight, 60 s scripted benchmark | 5.72 ms (173 FPS mean, p95 7.7 ms, p99 9.45 ms) |
  | Title | 5.7 ms |
  | Star map | 4.6 ms |
  | Surface | 6.0 ms |
  | Station hangar | 8.9 ms |
  | Pause / settings | 7.8–8.7 ms |
  | Inventory, journal, credits | 9.3–11.6 ms (UI-heavy screens, likely CPU-bound text layout) |

  Every screen runs well above 60 FPS on it. The NVIDIA module only loads because the DKMS signing key
  is enrolled in MOK: this machine boots with `lockdown=integrity` (`/etc/default/grub.d/eac.cfg`), which
  rejects unsigned modules.

**Not verified:**
- Real keyboard play and audio were not tested in a long session. All checks used scripted controls with
  sound off. Rebinding was exercised through the real event path, headless.

## Baked textures: results

| | Intel iGPU (RPL-S) | RTX 4060 |
| --- | --- | --- |
| Baked size (high) | 2048 | 4096 |
| Zone materials ready after landing | 2–5 s | 1–2 s |
| Surface frame median, materials ready | 22 ms (18–20 ms without materials) | 4–9 ms |
| Screen-filling planet, GPU | rocky 7.0 ms, volcanic 7.3–7.9, gas 3.8 (was 9.8 / 12.3 / 5.5 with texture noise, 30 / 38 / 16 hashed) | under 1 ms |
| Flight bench median | 12.7 ms (77.7 FPS) | 5.6 ms (175 FPS) |

To reach these numbers on the iGPU the terrain shader blends only two materials at a time (this tile's and its
neighbour across the nearest border) and uses one material past 220 units. On **low** quality it goes further:
one material fetch per pixel, hard borders (still shaped by the material's relief), steep ground swapped to
rock in the same fetch instead of a side projection, and no anisotropic filtering. That saves 2.5–3 ms of
terrain GPU time on the iGPU (9.1–9.7 ms against 11.5–12.9 on high; 7.3 without materials).

## Known limitations

- On the iGPU the landing surface runs at about 45 FPS (22 ms median) with the baked materials, against
  18–20 ms with them switched off in the same benchmark. Low quality takes 2–3 ms off; render scale 0.75
  brings it back to 60. Most of the remaining frame is not the ground materials.
- On the iGPU at 1080p with MSAA 4x, the title, station and credits screens run at about 58–61 FPS (16–17.5 ms median), right at the 60 FPS line. Render
  scale 0.75 or MSAA 2x brings these screens above 60.
- The terrain is smooth heightfield relief built from the 2D tile map. Cliffs are boulder clusters inside
  rock tiles, because the rules are 2D, so the explorer moves on a plane.
- Alien script uses Tifinagh glyphs in place of the rules' private-use characters, because the bundled
  fonts lack those characters.
- Import only reads `--legacy-dir` or the original game's default data directory; there is no folder picker.
- Soft glows (`Renderer.glow(..., soft=True)` and `glow_cloud`) skip the depth test. Use them only for
  backdrop puffs.

## Rework of 2026-12-18: mouse flight, new ship, human explorer, gravity, graphics

| Part | Files | Notes |
| --- | --- | --- |
| Mouse flight (EVE-style) | `sim/autopilot.py`, `ui/orders.py`, `scenes/flight.py`, `gfx/camera.py` | Orders (mine, approach, orbit, keep at range, dock, land, attack, fly here, stop) become the same `ShipControls` as the keys each step, so the rules and saves are unchanged. Obstacle avoidance tries headings in 15° steps either side of the wanted one. Mining keeps the laser between 30 and 88 % heat, follows the fragments, and circles the rock when another rock blocks the beam. The `HoverCamera` orbit mode is turned by dragging. Setting: `gameplay.flight_controls` = `mouse` (default) or `classic`. |
| Ship remaster | `gfx/meshes.py` (`player_ship`, `landed_ship`; constants `MINING_EMITTER`, `NOZZLES`, `NAV_LIGHTS`, `RCS_PORTS`), `gfx/space.py` | 3,252 triangles, about 20 units long. Plumes come from the real nozzles, with RCS puffs when turning, blinking nav lights, and the beam from the chin turret. |
| Graphics | `gfx/shaders.py`, `gfx/renderer.py`, `gfx/window.py` | Procedural hull plating (`MeshData.panels`, opt-in), sky reflection, specular AA, colour grade, soft lens ghosts and a streak (sampled from the coarse bloom level), and edge colour fringing. Scaled by quality (`QUALITY_DETAIL`, `POST_QUALITY`). |
| Human explorer | `gfx/humanoid.py`, `scenes/surface.py` | A jointed suited human of 17 parts. Its walk and run timing comes from the distance travelled. It also has idle, lean, jump and landing poses, and two-bone foot placement on the terrain. The orbit camera turns with the right mouse button, and walking is relative to the camera. |
| Planet gravity | `sim/surface/body.py`, `sim/surface/session.py` (`SurfaceControls.move/speed/grip`) | Gravity is the planet's value × 34 units/s². Jump height and airtime scale with 1/g, landings get harder with √g, and air control is 22 %. New actions `leap` and `sprint` may share keys with flight-only actions (`config.exclusive_group`). |

Verified: `pytest` gives 224 passed and 1 skipped; the GPU smoke test passes all 11 screens. Screenshots were
reviewed for the orders menu, auto-mining, the zoomed orbit view, the walk and jump frames, the hangar,
the surface and the title.

Not verified: real mouse play by hand. Clicks, drags and menus were tested through synthetic events and
scripted frames. Frame times were measured with other programs running: the ship and graphics pass
showed no change against the backup under the same conditions (iGPU 33.1 → 33.4 ms, RTX 4060 7.0 → 6.5
ms, 15 s flight). The surface frame on the RTX 4060 has not been benchmarked again since the human and
the shader changes.

## Warp drive (2026-12-18)

`sim/warp.py` covers trips from `WARP_MIN` (600 px) up to `WARP_MAX` (= `CRUISE_LIMIT`, 1.5 sectors).
Beyond that the jump drive takes over.

- **Order of events:** the ship lines up and reaches 60 % of top speed towards the destination, the
  bubble forms for 0.9 s, then the warp itself runs for 1.6 to 6.5 s.
- **Speed curve:** a quintic ease, peaking at about 1,875 × distance / duration px/s.
- **While in warp** the flight step and collisions are skipped, and the streamer processes 3 items a step.
  Combat contacts are cleared.
- **Arrival:** the ship drops out `EXIT_GAP` from the destination's surface, or the heat range + 160 for
  a star, through `exit_point`, at 6 % of top speed.
- **Refusals:** distance, a charging jump drive, a disabled ship, power or fuel. Since 1.9.0
  (`docs/easier-rules.md`) the drive turns the ship onto the destination itself, hostiles don't disrupt it,
  and the power and fuel are halved (12.5; 0.25 + 0.3 per decade of distance beyond 20 km).
- **Saving:** since 1.9.0 a save in warp is settled at the drop-out (`warp.arrival`); `start_jump` refuses.
- **Where it shows:** the autopilot order `warp` (it also takes a point in space), the key `warp` (V)
  aiming at the selection or the next route waypoint, effects in `gfx/warpfx.py` (the bubble,
  the tunnel and the rings, `docs/cinematic-style.md`, and an FOV kick through `FlightScene.warp_level`), and HUD state with a
  progress bar.
- **Picking:** stars are now targets you can pick (kind `star`). Their orders are *Warp to* and
  *Keep at range* (at least 320), never *Approach*.
- **Tests:** `tests/test_warp.py`.

## Sky and mining laser (2026-12-18)

- **Sky** (`SKY_FS` in `gfx/shaders.py`; `sky_layout`, `sky_stars` and `_bake_sky` in `gfx/renderer.py`).
  It is still baked once per seed into a cubemap:
  - a Milky-Way band on a per-seed plane, with a bulge, star clouds and dust lanes;
  - three layers of texel-sized faint stars and far galaxies;
  - nebulae marched through warped noise: hydrogen red, oxygen teal near hot stars, reflection blue, and
    dust that hides what is behind it;
  - 5,000 point stars with a realistic brightness spread and temperature colours, 55 % of them in the band.
- **Cubemap face size** (`SKY_FACE`): 512 on low, 1024 on medium and high, 1536 on ultra.
- **Bake time:** iGPU 50 / 180 / 380 ms (low / high / ultra), RTX 4060 21 / 33 / 49 ms.
- **Mining laser** (beam shape in `FX_FS`, `Renderer.mining_beam`, `SpaceView.update_beam`): a white-hot
  core in a teal sheath, travelling pulses, a lens charge-up of 0.18 s, a molten impact spot, and a 0.22 s
  fade that pulls back towards the lens. The flight scene sprays the impact sparks back towards the ship.
- **Post-processing:** edge colour-fringing was cut to 0.0035; lens ghosts sample the coarse bloom level.
- **Tests:** `tests/test_graphics_sky.py`.

## Stylised-realism shader pass (2026-12-18)

The aim: keep the physically based lighting, and nudge it towards a painted game look. Shadow sides have
colour instead of falling to black, silhouettes stay readable against space, and highlights stay soft.
It is a refinement: the sky, laser, warp and ship are unchanged.

- **`shade()` in `LIGHTING`** (`gfx/shaders.py`), shared by meshes, rocks, planets and terrain:
  - Diffuse is wrapped by `u_wrap`, which softens the terminator.
  - `u_paint` adds three things: a very faint three-band tonal step in the diffuse ramp, a warm tint just
    before the terminator, and a cool fill on the unlit side.
  - A fresnel rim in `u_rim_color` keeps silhouettes readable. It is stronger when the object is backlit.
  - GGX highlights roll off, capped near 17 times the light, so a glint never burns a hole in the hull.
  - Uniform branches skip the rim on terrain and skip the painterly terms when `u_paint` is 0.
- **Per-program style** (`STYLE` in `gfx/renderer.py`) gives wrap and rim strength:

  | Program | Wrap | Rim |
  |---|---|---|
  | Meshes | 0.18 | 1 |
  | Rocks | 0.32 | 1 |
  | Planets | 0.06 | 0.12 |
  | Terrain | 0.2 | 0 |

  Planets stay near physical because their atmosphere shell draws the limb. Terrain has no rim because
  ground seen at a grazing angle must not glow.
- **Rim colour** (`rim_color(sky)`): a cool blue pulled towards the hue of the ambient sky. It brightens
  under bright planet skies.
- **Ambient in space:** `Renderer.begin()` without `sky`/`ground` now uses deep space tinted by the
  nebula colours of the last baked sky (`space_ambient`).
- **Sky reflections:** the sky cubemap now has mipmaps. Metal and gloss reflect the real nebula sky,
  blurred by roughness (`u_env`, `ENV_REFLECT`):
  - 0 on low, up to 1 on ultra;
  - 0.45 in the hangar (`Renderer.set_env`);
  - off on surfaces, which have no cubemap.
- **Asteroids:** a bump from their colour noise (screen-derivative surface gradient, `ROCK_BUMP`, off on
  low), darker cavities, and slightly muted colour.
- **Planets:** a gentle reddened band at the terminator, stronger with thicker air, and a dim cool night
  side instead of a black hole.
- **Terrain:** aerial perspective. With distance, colour first desaturates and cools, then the haze takes
  over. Looking towards the sun the haze glows, only where there is air.
- **Post:** vibrance replaces flat saturation, lifting muted colours more than vivid ones. Otherwise the
  ACES curve and the grade are unchanged.
- **Shadows:** no shadow maps. The scenes, not the renderer, own what is drawn, so a shadow pass would
  mean drawing every caster twice from each scene. The surface keeps its contact-shadow blobs. Form
  comes from the wrap, cavity darkening and the rim.
- **Cost:**

  | Scene | Change | GPU |
  |---|---|---|
  | Flight | +0.1 ms (14.6 ms median, 600 frames, A/B in the same session) | iGPU |
  | Surface | +0.8 ms (22.4 → 23.2 ms) | iGPU |
  | Station hangar | about +1 ms (the reflection fetch on full-screen hangar meshes) | iGPU |
  | Flight bench | 6.1 → 5.8 ms median (within noise) | RTX 4060 |

- **Tests:** `tests/test_graphics_style.py`. The GPU probes check that light falls off without
  reversing, the wrap carries light past the terminator, the shade side is coloured, the rim lights the
  silhouette, highlights roll off, and the grade keeps black dark and cool.
- **Known, not touched (content, not lighting):** the landing pad's vertex colour bleeds about a tile
  into the ground around it, which reads as a dark smudge on bright ice and salt.

## Multiplayer: shared galaxy (2026-12-18)

The server is `starbound_server/` (see `docs/server.md`). The wire format is in
`starbound_remastered/net/protocol.py`, shared by both sides. The game side:

- **`net/client.py`, `Connection`:** a reader thread connects, using TCP or TLS verified against the
  system CAs or `network.ca_file`. A writer thread drains the outbox. The game loop only polls.
- **`net/session.py`, `Session`:** the login phases. It keeps the other pilots in view, smoothed by
  carrying the last state forward with its velocity and gliding, and snaps after 400 px or in warp.
  It also handles chat and slash commands, fleets, pings and save uploads. `App.frame` pumps it every
  frame, whatever scene is on top, so the connection stays alive while docked, landed or in menus.
- **`scenes/multiplayer.py`:**
  - `MultiplayerScene` covers the server, pilot and password fields, the TLS toggle, *Log in* and
    *Create pilot*. It warns when the password would travel unencrypted beyond this PC or LAN. After
    the welcome it builds the world from the server's save, or a new flight in the server's galaxy.
  - `ConnectionLostScene` appears when the server goes away.
- **The flight scene (`multiplayer=True`):**
  - It sends `ship_state` at 10 Hz and fills `world.pilots`, so the autopilot can approach, orbit,
    keep range on and warp to other pilots.
  - Autosaves go **only** to the server (`save_to_server`). The local slots are never written, even
    after a disconnect.
  - The pause menu has *Save to Server*, *Pilots Online* and *Leave Server*.
- **`ui/chat.py`, `ui/textfield.py`:** typing uses `TEXTINPUT`, which `App` now routes to scenes. The key
  that opens chat is dropped from the box. Keys are swallowed while typing.
- **`gfx/pilots.py`:** other ships are the player hull, tinted green for fleet mates and amber for
  others, with engines, mining beam, spool and warp trail. Name tags show distance and status, and
  fleet mates off screen get an arrow at the edge.
- **Config:** `network.server`, `network.pilot`, `network.tls`, `network.ca_file`. The password is never
  stored.
- **Tests:** `tests/test_net_client.py` (the real client against the real server, including the full
  screen flow and TLS), `tests/test_ui_textfield.py` and `tests/test_server.py`.

## Landing cutscene (2026-12-18)

**Where:**
- Timing is in `scenes/arrival.py`. `Timeline` is pure: beats, ship lift, jets, canopy, the jump arc and the pose weights.
- `scenes/surface.py` (`SurfaceScene._cut_*`, `_cut_shot`, `_draw_cinema`) drives the ship, canopy, explorer and camera from it.
- `gfx/humanoid.py` has a *cinematic* layer: `animator.cine` targets `hold`, `look`, `reach`, `point` and `awe`, eased in `update()`.
- `gfx/meshes.py` splits the canopy out (`ship_canopy()`, `player_ship(canopy=...)`, `landed_ship(canopy=...)`) and adds `cockpit_interior()`. Default `player_ship()` output is unchanged.
- Hinge and placement constants: `CANOPY_HINGE`, `CANOPY_OPEN`, `COCKPIT_STAND`, `HULL_STEP`, `COCKPIT_LIGHT`.
- The canopy is a clamshell hinged along its port edge. It swings up and over to port about the long
  axis (`rotate_x`, 1.95 rad), so it lies open as a low lid. Hinged at the rear it stood up as a tall dark
  cone.
- The visor-shading hand is `HumanAnimator.gesture_side`; the other hand points. The over-the-shoulder
  shot sets it to the side the camera films from, and frames a wider three-quarter view, so the backpack
  never hides the gesture.
- Sounds: `touchdown` and `hatch` are new in `content/sounds.py`; `discovery` already existed.

**Beats:**

| Beat | First landing | Revisit |
| --- | --- | --- |
| Touchdown | 2.2 s | 1.5 s |
| Spool-down | 0.9 s | 0.5 s |
| Canopy opens | 0.9 s | 0.6 s |
| Stand up on the hull | 0.75 s | 0.6 s |
| Crouch | 0.3 s | 0.2 s |
| Jump down | ballistic | ballistic |
| Absorb | 0.45 s | 0.45 s |
| Look around | 1.4 s | — |
| Step forward | 0.7 s | — |
| Shade the visor, card | 1.8 s | — |

- **Touchdown:** wide orbit; retro jets and a dust ring (tinted to the sky on worlds with air; airless worlds get only the burn glow); a settle bounce and a shake.
- **Jump down:** the arc uses the planet's real gravity. Airtime is capped at `MAX_AIRTIME` (1.6 s) by lowering the take-off speed. On the lightest moons, where even stepping off falls longer than that, the wonder beat gives the time back.
- **Look around:** over the shoulder, from the side away from the ship.
- **Card:** "NEW WORLD DISCOVERED" plus the name.
- **Total:** about 9–10.5 s on a first landing, 4–5 s on a revisit.

**First landing:** the world has no stored region change set yet. `SurfaceScene` checks this before `changes_for()` creates one: no `world.region_changes` key starts with `"<world id>:r"`. It is saved with the game, so it survives reloads.

**Controls:**
- While `SurfaceScene.cutting` is true, the session doesn't step, the HUD is replaced by letterbox bars and captions, and toasts are held and released at the handover.
- Space, Enter, Esc, E or a left/right click calls `skip_cut()`. It jumps to the end state: the explorer on the ground and the play camera behind them, facing away from the ship. A skipped discovery still leaves a "NEW WORLD DISCOVERED" toast.
- Boarding: E at the ship plays the reverse (crouch, jump onto the hull, drop into the cockpit, canopy closes), then `TakeoffScene`. Skipping it takes off at once.
- `SurfaceScene(..., cutscene=False)` turns the arrival cutscene off.

**Tests:**
- New: `tests/test_landing_cutscene.py`.
- `tests/test_scenes_surface.py::land()` skips the cutscene by default (`skip=False` keeps it).
- The take-off test steps through boarding.

## Surface texture pass (2026-12-18)

The ground looked soft after landing for two reasons, neither of them texture resolution. At full bake
the material textures were already dense: each seamless material covers 64 world units, so 4096 px is
64 texels per unit (8 m tile = 512 texels) and 2048 px is 32. But:

- **The first seconds were blurry.** Materials bake small first (128 px) and upgrade in the background.
  On the iGPU the player stood on 128 px ground for about 1 s, 512 px until about 4 s, and 2048 px only
  after that. NVIDIA reached 4096 px about 1.1 s after landing.
- **Colour was smeared.** Each tile's colour came from the vertices (an average of the four tiles around
  each one), so biome colours bled across whole tiles. That also caused the dark halo around the pad, and
  borders frayed into pixel speckle (noise sampled at a fraction of a unit per texel).

What changed (`gfx/terrain.py`, `gfx/bake.py`, `gfx/shaders.py` terrain shaders, `gfx/renderer.py`):

- **Prebake during the descent.** When a `TerrainModel` becomes ready (the landing scene prewarms it),
  `_prebake` asks the live renderer (`Renderer.current`, a weak reference) to queue the zone's materials,
  and `Bakery.boost(7 ms, 300 frames)` raises the per-frame bake budget while the cheap descent is
  showing. The ground is at full size at touchdown on every world: 4096 px on NVIDIA high/ultra, 2048 px
  on the iGPU. Scenes need no change; `painter_for(r).prebake(model)` is there to call it explicitly.
- **Per-tile colour texture.** One RGBA16F texel per tile: linear colour, and `layer * 4 + kind` (pad,
  crystal) in alpha. Colour now crosses borders with the material, through the same noisy, height-aware
  blend, so colour edges are as crisp as the texture. Slope shading is recomputed per pixel.
- **Border wobble at tile scale.** A 4-channel noise texture sampled at 24 and 4 world units per texel,
  in the vertex shader (vertices are 4 units apart), plus a 1.3-unit ripple per pixel within 70 units.
  No more speckle or staircase borders.
- **The pad is built, not grown.** The wobble fades out over the two tiles before the pad (found per
  vertex, from the tile table), so the pad's edge follows the grid exactly, with no halo.
- **iGPU register budget.** The first version pushed the terrain shader out of SIMD16 on Intel (+2 ms).
  Moving the coarse wobble and the pad search to the vertex shader brought it back.
  `INTEL_DEBUG=fs` with `MESA_SHADER_CACHE_DISABLE=true` shows the SIMD width.

Numbers (1600x900, desert world, orbit camera, 600 frames, same session A/B against the previous shader):

| | Terrain GPU, before | Terrain GPU, after | Frame, before | Frame, after |
|---|---|---|---|---|
| Intel RPL-S iGPU (high, 2048 px) | 6.83 ms | 6.74 ms | 25.1 ms | 25.0 ms |
| RTX 4060 (high, 4096 px) | 0.25 ms | 0.21 ms | 3.60 ms | 3.63 ms |

Bake to full size for a 5-material zone, uncontended:

| | Bake time | VRAM |
|---|---|---|
| NVIDIA, low/medium (2048 px) | 0.09 s | 107 MiB |
| NVIDIA, high/ultra (4096 px) | 0.37 s | 427 MiB |
| iGPU, low/medium/high (2048 px) | 0.36 s | 107 MiB |
| iGPU, ultra (4096 px) | 1.7 s | 427 MiB |

In game, with the per-frame budget, the bake finishes during the descent. The tile table adds about
0.1 MiB, and the noise texture 0.3 MiB.

Tests: `tests/test_graphics_surface.py`.

## Sound and music redesign (2026-12-19)

The original's chiptune audio (pure-Python square waves, 22 kHz mono) is replaced. Everything is still
generated in Python with no sample files, now with numpy (a new dependency) at 44.1 kHz stereo:

| Module | What it does |
| --- | --- |
| `audio/dsp.py` | Band-limited wavetable oscillators, evolving wavetables, coloured noise, zero-phase FFT filters, a time-varying STFT filter, synthetic stereo reverb impulses (6 rooms) with FFT convolution, ping-pong delay, limiter, PCM. Every operation has a circular form, so loops and music are exact cycles. |
| `audio/sfx.py` | The 36 effects and 6 ambient loops, same names as before. Design stance: no sound in vacuum, so flight sounds are heard through the hull (muffled, resonant thuds, metal plate modes, debris grains); planets get air, wind and open-air reverb; the UI is a quiet glassy console. |
| `audio/instruments.py` | Supersaw pad, string ensemble (body resonances, delayed vibrato), formant choir, brass that brightens with loudness, flute, FM electric piano, plucked strings, celesta, kalimba, basses, drum kit, toms, taiko, cinematic impacts, risers. |
| `audio/composer.py` | Writes the notes: voice-led chords, a seeded motif developed into phrases, arpeggios, ostinatos, drum patterns with fills; mixes with reverb and delay sends and kick side-chaining; masters to a target loudness. |
| `content/music.py` | Five tracks: Horizons (title, D major, 2:06), Deep Drift (space, A aeolian, 2:40), Orbital Commons (station, F major, 1:55), Alien Soil (surface, C lydian, 2:11), Hostile Contact (combat, E phrygian, 1:42). |
| `audio/render.py` | Render jobs, runnable as `python -m starbound_remastered.audio.render CACHE NAME...`. |
| `audio/manager.py` | Same API as before, plus `play(name, volume, pan)`. A niced render subprocess fills `<data>/cache/audio` (about 130 MB); stale renders are deleted at start-up. |

Flight sounds with a world position (enemy fire, hits, explosions, rocks) are panned relative to the camera.

**Verified** (2026-12-19, Intel iGPU machine): 328 tests pass, 19 of them new in `tests/test_audio.py`.
These check clean stereo renders, seamless loops, no aliasing, deterministic output, cache names stable
across hash seeds, the render process, and that every sound name the scenes use exists. A simulated first
launch: effects are ready after 1.8 s, the title theme after 14.6 s, all music after 54 s. Main-thread
audio work stayed under 10 ms in the worst frame. A second launch loads everything in 0.05 s. A real
75-second game run (dummy audio driver) started, rendered all 47 files and logged no errors. Spectrograms
and loudness of all five tracks were checked: sections, levels, no clipping, and seams below the normal
sample step.

**Not verified: nobody has listened to it yet.** Mix balance, instrument realism and effect levels
against each other need a listening pass. The levers are `MIX` in `audio/composer.py` (per-part gain and
sends), `loudness` per track in `content/music.py`, and the `peak_db` argument of `finish()` per effect in
`audio/sfx.py`. Bump `SFX_VERSION` or `COMPOSER_VERSION` after changing a design so the cache re-renders.

## Story campaign: "The Meridian Signal" (2026-12-20)

A guided ten-chapter campaign with in-engine cutscenes and voiced comms transmissions.

* **Content** (`content/story.py`): the cast (`Character`: a voice from the multi-speaker model, a voice treatment, portrait and colour), the dialogue (`SCRIPTS`, 58 lines), the cutscenes (`CUTSCENES`: shot lists) and the chapters (`CHAPTERS`: steps of kind cutscene, talk, goto, dock, hold, destroy, collect, deliver, land, contact, wait). Targets are *roles* (`signal`, `kestrel`, `haven`, `envoy`, `archive`, `backup`, `staging`, `gate`, `home`), never place names, so the voiced lines fit every galaxy.
* **Engine** (`sim/story.py`): `StoryState` lives on `SpaceWorld.story`. It is stepped with the survey checks, saved under the snapshot key `"story"` (read with `.get`: old and server saves start the campaign at chapter 1), and emits `Transmission`, `CutsceneStarted`, `ObjectiveChanged`, `ChapterStarted/Completed` and `StoryNotice` events. Roles resolve once, deterministically, by a seeded ring search outward from home. The current target becomes the nav route head. Docking and landing are reported by `start_docking` and `SurfaceScene` through `story.notify`. Destroy steps spawn their waves with `make_enemy` near the target, and a wave that escapes (by a jump, say) comes back. Chapters open after `Chapter.delay` seconds of free play. Multiplayer flights set `world.story_running = False`.
* **Voices** (`audio/voice.py`): Piper neural TTS (`piper-tts`, optional), model `en_US-libritts_r-medium` (904 speakers, CC BY 4.0, credited) downloaded once to `<data>/cache/voices`. Lines render in the audio render process like the music (`voice:<script>:<line>`, cached as `voice-*.pcm`, keyed by text and casting). Treatments are radio, distress, clean narration, ai, alien and chorus. All 58 lines take about 9 s and 48 MB. The manager has a reserved voice channel, `request_voice`/`play_voice`/`stop_voice`/`mouth()`, and ducks the music under speech. Without piper or the model, `voice_failed` is set and dialogue falls back to typed subtitles with blip chatter.
* **UI**: `ui/transmission.py` has `Dialogue` (one script, voice-synced typing) and `TransmissionPanel`, the non-blocking comms window under the location panel with hologram portraits whose mouths follow the voice. The HUD shows a chapter objective panel (top right) and a gold STORY marker. `scenes/cutscene.py` `CutsceneScene` freezes the flight and renders SpaceView from cinematic `look_view` cameras (card, wide, orbit, chase, flyby, reveal, target), with cinema bars, subtitles and title cards. Enter skips a line; Esc skips the scene.
* **Tests**: `tests/conftest.py` turns the campaign off (`story.AUTO_START`) except in tests marked `campaign` (`tests/test_story.py`, which plays the whole campaign through). The smoke tool also turns it off and has `cutscene`, `cutscene_card` and `transmission` stages.

## Texture pack 1.3: new layers, new looks, 8K where it shows (2026-12-21)

* **Sizes (the user's choice: "trade ground for detail"):** the close-up layers, which are seen from a few
  metres, went from 4K to 8K. Ground materials went from 8K to 4K, where the difference is hardest to see.
  Planet layers stay at 4K. The pack holds 10 ground sets, 8 close-up sets and 11 planet sets, about the
  same size on disk as before. The game loads the close-up layers into one array (`texpack.CLOSE_LAYERS`,
  units 2-3: 8K on ultra with a discrete GPU, 4K on high) and the planet layers into another
  (`GLOBE_LAYERS`, units 16-17: `planet_*` at layer = kind, `orbit_*` at 5 + kind).
* **New layers, each used by something in the game** (`meshes.PANELS` codes, `u_panels` in `MESH_FS`):
  * `hull_derelict` (3): burned swathes, blistered paint, ragged tears showing the frame, micrometeoroid
    pits. Used by every derelict, rescue wreck and salvage site.
  * `hull_alien` (4): chitin scales with growth lines, crystal outcrops, glassy veins and pores. Used by
    alien civilisations' patrols.
  * `hull_bastion` (5): nine regions of different plating joined by weld beads, with riveted patch plates.
    Used by whichever station the story makes the Ninefold Bastion.
  * `hull_quiet` (6): a pale faceted crystal film with a frosted growth front and branching veins. Used by
    Sable's silent wreck (`drift`), the story's silent fleet (waves at drift, hollow and heart), and seven
    new dark wrecks drifting around the dead zone and its heart in chapters 26-39 (`gfx/space.py`
    `_dead_zone`).
  * **Landing pads:** the `metal` ground material is now a deck of staggered plates: tread plate,
    drainage grating, bolts, tie-down rings and oil stains. The terrain shader adds markings centred on
    the pad (`u_pad_box`): engine scorch, a touchdown ring and target, and hazard-striped edges. These
    appear with or without the pack.
* **Reworked looks** (packgen `GENERATOR_VERSION` 2, which also changes the game's own runtime ground bakes):
  * Hulls: faint grime with runoff streaks instead of cloudy blotches; paint chipped at panel edges;
    brushed grain per panel. Station pipes are shaded tubes in pairs, with clamps and shadows.
  * Stone: warped fractures, and pits that are irregular instead of in grids.
  * Ground: rock, crust, basalt, ice, crystal and frozen-world plates use a warp at the size of one cell
    (`cell_warp`), so edges bend instead of tiling into mosaics. Sand has two wandering ripple trains and
    pebbles; snow has crossing sastrugi and a cracked wind crust; grass has soft dry patches.
  * Planets: desert dunes wander and turn with the wind; the black dots on volcanic worlds are now shallow
    craters, and calderas from orbit are shallow pits; ray craters are faint and broken.
* **Older packs:** a pack without the new layers still loads, with `texpack.FALLBACK` standing in (derelict,
  Bastion and Quiet use the station plating, alien uses the ship plating). Its 8K ground loads from the 4K
  mip level.

## Story Parts Two to Four, and side quests (2026-12-21)

* **Chapters 11-40** (`content/story.py`, after Part One): the story continues past the gate in three parts.
  Part Two, "The Deep Lanes" (11-20): Lumen, the Chorus voice that guides the player; the lost Ninefold
  colony and its Bastion; Sable asking for help; the Quiet, which silences ships. Part Three, "The Quiet"
  (21-30): the Concord Fleet, the wellspring of the first song, and the fleets united. Part Four, "Horizon's
  Song" (31-40): the heart of the Quiet, healed by the song. There are 198 voiced lines (58 before) and four
  new characters: Lumen (voice 289), Mira Tal (512), Marshal Okonkwo (233) and the Quiet (66). The new roles
  are `lantern`, `colony`, `bastion`, `drift`, `wellspring`, `picket`, `hollow` and `heart`. They are 10.5
  to 19 sectors from home (`sim/story.py` `ROLE_SEARCH`), so the story keeps heading outward. Chapter cards
  count to forty (`number_words`). `c10end`, `c20end` and `c30end` end a part; only `c40end` is the finale.
  Saves that finished the ten-chapter campaign open chapter 11 on loading.
* **Engine:** `sim/story.py` is split. `StepRunner` runs one chapter's steps (checks, waves, notify,
  objective). `StoryState(StepRunner)` adds the campaign: chapter order, waits and rewards. The save format
  is unchanged.
* **Side quest generator** (`content/sidequests.py`): eight kinds (bounty, salvage, defend, missing,
  courier, research, anomaly, intercept). A quest is fully described by its id, `sq.<kind>.<hex seed>`.
  `quest(id)` rebuilds the contact (a generated name and title, a voice from `VOICE_POOL`, which shares
  nothing with the cast, and a portrait colour), any adversary, the voiced lines (several alternatives
  per beat), the cinematic and the steps. `content.story.lines_of`, `character` and `cutscene_of` resolve
  `sq.` ids, so the voice render process, the comms panel and `CutsceneScene` need nothing else. The
  cinematic is a "Side Quest" title card plus two or three seeded shots chosen for the kind, with the
  contact's briefing voiced over them. It is the quest's first step, so it plays as soon as a quest is
  received.
* **Running them** (`sim/sidequests.py`): `SideQuest(StepRunner)` and `SideQuestLog` (`world.sidequests`,
  saved under `"sidequests"`). Offers: one to three per station per 15 minutes of game time,
  deterministic. Hails: every 4-8 minutes of quiet flight (not near enemies, in a story fight, in warp or
  with 3 quests running), waiting 45 s for an answer. Places are bound when the quest is offered: `giver` is
  the station where quests are turned in, `site` is a point of interest or open space 0.3-2.2 sectors away,
  and `site2` is a station or landable world within 3 sectors. The reward grows with distance and story
  progress. A save holding a quest this version can't rebuild drops that quest instead of failing.
* **UI:** the station's sixth tab, **Side Quests** (accept; X twice abandons). The hail key (H) answers a
  hail (`scenes/hail.py`: the caller's voiced pitch, the quest, and Accept/Decline). The HUD shows teal
  objective panels under the story panel, a hail prompt, and SIDE pointers. The journal gains **Side Quests**
  and **Story** pages (chapters reached so far, with the current objective).
* **Tests:** `tests/test_sidequests.py` covers 640 generated quests, offers, binding, a playthrough of
  every kind, hails, saving, and both screen flows. `tests/test_story.py` plays all 40 chapters.
  `conftest` turns hails off except in tests marked `hails`. New smoke stages: `side_cinematic`,
  `side_card`, `hail` and `side_station`.
* **Not done:** a listening pass on the new voices (the side-contact pool was picked without listening),
  and a playtest of the later chapters' travel distances and fuel.

## Performance at high resolution and in fullscreen (2026-12-22)

Measured on the development laptop: a 3408 x 2130, 165 Hz panel, an Intel RPL-S iGPU and an RTX 4060 by PRIME
offload. Bench: `python -m starbound_remastered.smoke --bench 12 --size WxH`, which now also reports the GPU
time per frame (timer queries) and the game and 3D sizes.

| RTX 4060, flight bench | before | after |
| --- | --- | --- |
| 1920 x 1080, high / ultra | 140 / 130 fps | 222 / 176 fps |
| 3408 x 1992 (native), high / ultra | 80 / 68 fps | about 100 / 113 fps |

The Intel iGPU at native size went from 15 to 18.6 fps, and at 2054 x 1200 from 21.5 to 28.6 fps (GPU 39 to 25 ms).
It stays slow because its 3D scene alone costs about 20 ms, so the real fix there is the RTX.

What changed:
- **Interface upload (`gfx/window.py`).** At native size, copying the whole 29 MB interface surface
  (`tobytes`) and uploading it cost about 6 ms a frame, more than the 3D scene. It now goes to the GPU
  straight from the surface's memory (B, G, R, A, swizzled by the texture), and only in 16-row bands
  that held something this frame or the last. Those are also the only bands cleared. Bands are found by
  a numpy scan (about 1.1-1.7 ms at native size), which catches every way of drawing. Recording draws
  instead would miss direct `pygame.draw` calls.
- **CPU per frame.** Space dust streaks are built with numpy (`Renderer.beams`, which matches `beam`).
  The flare schedule is cached per 30 s bucket (`stellar._bucket_flare`). Together they save about
  3 ms at any size.
- **Fullscreen resolution.** `display.fullscreen_height` (Settings → Display → Resolution while in
  fullscreen): 0 is the screen's own resolution, otherwise the game, interface included, draws at that
  height with the screen's shape and the window stretches it. High-DPI laptop panels offer only their
  native mode, so this is how a lower resolution is chosen. Mouse events and `core.pointer.pos()` map
  screen pixels to game pixels. `window.size` is the game's resolution and `window.screen_size` the
  window's.
- **Post effects at the 3D resolution.** Lens ghosts and the streak are drawn at a quarter of the 3D
  resolution (`FLARE_FS`) instead of about 30 texture reads per screen pixel; that cost the iGPU about
  10 ms at native size. Below the screen's resolution, the post pass writes an 8-bit image at the 3D
  resolution and `UPSCALE_FS` stretches it to the screen with contrast-adaptive sharpening.
- **GPU choice.** The desktop entry sets `PrefersNonDefaultGPU=true`, so GNOME and KDE start the game
  on the discrete GPU. Before this, a menu launch on this laptop ran on the iGPU.
- **Diagnostics (F3).** They show the GPU time per frame, the game, screen and 3D sizes, and the
  interface rows sent.

Not done: adaptive vsync isn't available through PRIME offload here, and vsync pacing measured with
`clock.tick` was too noisy on this laptop (thermals) to tune. At native size on the RTX the frame is
CPU-bound, at about 9-11 ms. The HUD drawing (about 2.4 ms) and the interface scan and upload (about
3.5 ms) are what still grow with resolution.

## Realism: flight, cruise, stars and particles (2026-12-21)

What the user chose: Newtonian flight with a flight-assist computer, real units with a cruise drive in
open space, every star with the Sun's detail scaled by its class, and particles drawn faintly with a
toggleable scanner that shows every kind (neutrinos only there).

**Flight (`sim/ship.py`, `sim/gravity.py`).** One world unit is a metre. `ShipSpec` gives accelerations:
the main drive is 6 g at nominal mass (dry 42 t plus full tanks), reverse 2.5 g, RCS 1.2 g sideways and
9 rad/s² angular. Mass is hull, fuel (0.12 t a unit) and cargo, and `mass_ratio` scales every thruster.
There is no drag and no cap. `max_speed` is now only the autopilot's cruise speed and the HUD's scale.
Spin is angular momentum (`Ship.turn`). Flight assist flies the stick's turn rate and stops the spin,
damps sideways drift, and holds against gravity within the RCS. It does all this relative to the **local
frame** (`gravity.local_frame`): a station first, else the closest planet or moon in reach, kept while the
ship stays near it so it doesn't flicker. Without that frame, a ship holding still would be swept up by
the station's orbit. The brake burns every thruster against the frame-relative velocity. `effort` (main
drive equivalents) sets the fuel burn. Gravity is inverse-square from stars (scaled so a Sun-like star
pulls 0.35 g at its innermost orbit; B and O stars out-pull the drive near the surface,
`escape_radius`) and from planets and moons by their surface gravity. `World._collide` now sweeps the
path in pieces shorter than the ship, because there is no speed limit.

**Autopilot.** `turn_towards` eases off the stick while the RCS can still stop the spin (and counter-steers
with assist off). `full_stop` flips the ship tail-first above 30 m/s so the brake burns the main drive. Stop
orders use the frame-relative speed. Hostile classes now accelerate at 4.5 to 7 g, in line with the player.

**Cruise drive (`sim/cruise.py`).** C engaged it in open space only: mass lock within 450 m of a system's
outermost orbit, or hostiles, a busy warp or jump drive, or dry tanks, refused it. (Since 1.9.0 it engages
anywhere and near hostiles: the system it engages in, `CruiseDrive.leaving`, locks nothing until the ship is
clear of it; see `docs/easier-rules.md`.) Rapidity rises at
0.16/s towards the throttle (thrust and reverse move it, at most 0.92 c). The bubble folds the compressed
map at `FOLD_C` = 4 km/s per unit of β, and the drive looks ahead far enough to finish dropping out
before a lock. Dropping out takes 1.5 s and restores the velocity the ship had when the drive engaged.
There are no collisions, saving, firing or mining in cruise. The sky shaders (`shaders.RELATIVITY`, used
by `SKY_CUBE_FS` and `STARS_VS`) apply aberration (cos θ' = (cos θ + β)/(1 + β cos θ)) and the Doppler
factor D = γ(1 + β cos θ'). The rgb channels are read as 610/550/465 nm samples of a spectrum with
starlike tails, shifted by D and scaled by D³.

**Stars (`sim/stellar.py`, `gfx/starfx.py`).** `ACTIVITY` sets per class the granulation contrast and
scale, sunspot slots and size, faculae, flare rate, corona, prominences, the limb darkening per channel
(stronger in blue), wind speeds (slow and fast), density, neutrino output, rotation and differential
rotation. `STAR_FS` draws evolving Worley granulation, the supergranular network, sunspot pairs (umbra,
filamentary penumbra, faculae) that grow and decay, and drift by differential rotation over their own
lives. Applied to the whole surface over hours of game time, that rotation smeared everything into
streaks. The shader also draws the per-channel limb darkening and two-ribbon flares. The disc colour is
the blackbody colour of the star's temperature, white-balanced to the Sun. `HALO_FS` (a camera-facing quad)
draws the chromosphere with spicules, prominence arches, a faint K-corona with helmet streamers and
polar plumes, and a CME front after M and X flares. Flares come from a deterministic schedule per star
(30 s buckets, C/M/X with real-shaped light curves), so every client sees the same ones. Close up, the
disc's HDR level drops (6 to 1.05) and the bloom glows fade, so the tone curve keeps its detail.

**Particles.** `PARTICLE_VS` draws about 3,200 instanced, stateless particles per star as functions of
time. The wind leaves the rotating star radially, so its streams trace the Parker spiral, with a fast
wind at high latitude. SEPs stream out along the field line rooted at the latest flare. Photons and
neutrinos travel out at a scaled light speed, the neutrinos from the core. The normal view shows the
plasma and light faintly. N toggles the **particle scanner**, which colour-codes every kind, and the HUD panel lists
fluxes at the ship (`stellar.fluxes`): photons, W/m², neutrinos, wind protons, electrons and ions with
speed and density, and SEP protons (pfu), electrons and heavy ions, with the flare class and an
S-scale radiation storm warning. These are scaled from measured values at 1 AU by insolation (`AU_PX` =
300 m), consistent with planet temperatures. SEPs arrive after the light, travelling at
`SEP_SPEED_VIS`, and only where the Parker spiral connects the ship to the flare site.

**On foot (`sim/surface/session.py`, `body.py`, `gfx/humanoid.py`).** One unit is 0.3 m. The old pace was
18.6 m/s and faster in low gravity; now a suited run is 3.8 m/s and a sprint 6.5 m/s at 1 g. Low gravity
caps speed by the Froude number (run Fr ≤ 3, sprint ≤ 5: about 2 m/s on the Moon). High gravity divides
it by √g. Acceleration is the lesser of the legs (3.6 m/s²) and friction μ·g, with μ from the tile (ice
about 0.08), and there is almost no traction in the air. A light stick touch walks under Fr 0.5.
Slopes, load and stamina (sprinting tires the explorer, faster on heavy worlds) shape the pace. Below
0.45 g a run becomes a lope (`lope_hop`, launched by the scene through `Body.hop`). The animator picks its
run blend by Froude number and uses real stride lengths. The HUD shows the gait, the speed and the
stamina.

**Tests.** `tests/test_rules_flight.py` (rewritten for Newtonian flight), `tests/test_realism.py`
(gravity, the frame, fuel and mass, the cruise drive, units, blackbody, activity, flares, fluxes, SEP
connection) and `tests/test_locomotion.py`. Smoke stages: `sun`, `scanner` and `cruise`. The resize
stage had been failing after many stages. A screenshot read leaves a GL error flagged on this driver,
and the depth buffer's allocation check saw it. The capture now clears the flag, and the depth buffer
clears stale errors before it checks.

**Not done.** A long play session to tune the feel: assist strength, the 6 g drive and the cruise ramp,
the lope, and how visible the particles are at each zoom. Particles are drawn for every star within
reach, and a few systems on screen at once have not been benchmarked.

## Debian packaging and the creator credit (2026-12-20)

* **Credits:** the creator is credited right under the title: "Created by Jafet Egill Jafetsson, Icelandic game developer · Reykjavík, Iceland", with a line on the game beginning as one individual's idea. The new credits style is `"name"`. The Piper credit line now gives its real licence (GPL-3.0-or-later).
* **Packaging:** `debian/` (dh + pybuild, `3.0 (native)`) and `packaging/build-deb.sh` produce two packages. The game is arch all, on Debian's pygame, moderngl, glcontext and numpy. `-voices` is amd64: Piper from its wheel, plus the model. Details are in `packaging/README.md`. Lintian is clean apart from two documented overrides (bundled fonts, no homepage URL in the AppStream file).
* **Voices:** `audio/voice.py` uses `/usr/share/starbound-horizons-remastered/voices` and `/usr/lib/starbound-horizons-remastered/voices` when they are installed.
* **Window:** `gfx/window.py` `create_context()` uses `_SonameLoader`, because Debian's moderngl 5.12 dlopens the `-dev` names. The window icon is `assets/icon.png`.
* **Verified:** the test suite passes on Debian's library versions (numpy 2.2.4, moderngl 5.12, glcontext 3.0, onnxruntime 1.21). The real-GPU smoke test passes from the unpacked, read-only packages.

## High-resolution texture pack (2026-12-20)

* **What:** an optional package, `starbound-horizons-remastered-hd-textures` (version 1.1.0; 1.2.0 added the orbit layers). It held 10 ground materials at 8K and 15 detail layers at 4K (see "Texture pack 1.3" for today's layout): ship and station hull plating, two asteroid rock layers, close-orbit surface detail for each kind of world (`planet_*`, layer 4 + kind), and globe-scale detail seen from space (`orbit_*`, layer 9 + kind, gas giants included). Everything comes from our own GLSL generators; no third-party art.
* **Generator:** `gfx/packgen.py`. It bakes on the GPU:
  * the ground materials use the in-game `MATERIAL_BAKE_FS`, plus `u_micro` grain;
  * the detail layers use `DETAIL_BAKE_FS`;
  * then a finishing pass adds horizon AO and edge wear (`FINISH_FS`), and Sobel normals are computed (`SOBEL_FS`).

  The output is BC5-encoded in numpy. The CLI is resumable: `python -m starbound_remastered.gfx.packgen OUT`. `packaging/build-deb.sh` runs it into `packaging/vendor/textures` (on the NVIDIA GPU when there is one).
* **Format and loading:** `gfx/texpack.py` (`.sbtx`: a JSON header, then all mips of two RGTC2 maps; plus a `manifest.json`) and `gfx/gltex.py`. moderngl cannot create compressed texture arrays, so `gltex.py` calls GL directly through ctypes.
  * A reader thread and bakery job stream about 4 MB chunks per frame.
  * Errors are checked per upload. Any failure falls back to the bake.
  * A pack is never used when it is coarser than the bake.
* **Where it is used:**
  * Terrain: `MaterialSet._load_pack`. The terrain shader's `mat_at()` reads the albedo + height array on unit 11 and the normal array on unit 14. Each zone gets its own `u_mat_shift` offset.
  * `Renderer.detail` (`DetailTextures`, units 2 and 3) feeds three shaders:
    * `MESH_FS` plating, chosen by `MeshData.panels`: 1 for ship plating (procedural without the pack), 1.25 for hostile ships (pack only), 2 for stations and derelicts (pack only);
    * `ROCK_FS` triplanar rock;
    * `PLANET_FS` triplanar detail at two scales, fading in from lod 1.5, so it shows through the landing descent;
    * `PLANET_FS` orbit layer on every world drawn with the pack: triplanar at 1.25 per radius, turned by the world's seed so worlds of a kind differ; gas giants use a longitude x latitude projection (4 x 2 tiles) so the turbulence follows the bands. Mipmaps fade it on small discs. The game `Breaks` texture packs older than 1.2.0, which lack these layers.
* **Settings:** Graphics > **HD textures** (`DisplayConfig.hd_textures`). Switching it off frees the detail layers at once. Ground materials change at the next landing.
* **Size:** 179 MB per 8K ground set, 45 MB per 4K detail set: about 2.5 GB installed. BC5 noise barely compresses (84% for rock), so the .deb is about 1.9 GB.
* **Tests:** `tests/test_texpack.py`:
  * BC5 error within the format's limits;
  * the file format and truncation;
  * finding the pack, the size tiers, and the setting;
  * on a GPU: generated sets tile seamlessly; ground and detail stream in; a broken file falls back to the bake.

## Resume point

There is nothing half-finished. Done since the first report: the cheaper low-quality terrain path; baked 4K planet and surface textures (above); the RTX 4060 benchmark and texture noise for planets; faster hangar, star map and surfaces; the
ocean descent fixed (the descent looked down on the polar cap, so the planet is now tilted); planet cloud
cover rebalanced.

Next steps, in order of value:
1. A long play session with mouse flight and on foot, to tune feel: the Newtonian flight and flight
   assist, autopilot approach speeds, the cruise drive's ramp, the on-foot pace and lope, the orbit
   camera's drag speed and zoom range, and HUD density.
2. Benchmark the surface and flight again on both GPUs, with nothing else running.
3. A listening pass on the audio, and a look at the texture pack in a long play session (the planet
   detail's strength, `PLANET_FS`, and the dune layer's regularity).

Nothing has been committed; the project has no git repository yet. If you create one, `.gitignore`
already excludes `.venv/`, caches, `.smoke/` and `.bench/`. `attic/remaster-v1/` holds the first,
abandoned in-repo remaster, for reference only; it can be deleted.
