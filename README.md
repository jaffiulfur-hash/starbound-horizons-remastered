# Starbound Horizons Remastered

The 3D edition of **Starbound Horizons**. It is a separate game, built with Python 3, Pygame and ModernGL
(OpenGL 3.3). It has its own folder, settings and saves, and does not touch the original game.

- **The original 2D game lives in `~/starbound-horizons`.** This project does not import it, change it or
  share an environment with it. It keeps its own entry point, venv and data directory.
- **The game rules are the same.** The original's simulation was copied once into `starbound_remastered/`,
  under `sim/`, `content/`, `core/` and `platform/` (the audio has since been redesigned). That covers flight, mining, economy, combat,
  missions, diplomacy and surfaces. The 2D save format is unchanged, so old flights can be imported.
- **Everything you see is new.** The game is drawn in HDR with PBR-style lighting, MSAA, bloom and ACES tone
  mapping. Planets, stars and nebulae are procedural. The UI is full resolution with smooth fonts and
  frosted-glass panels.
- **The camera hovers behind your ship.** The chase camera is the only flight camera; there is no overhead
  view. The mouse wheel zooms it.
- **The menus are 3D too.** The title screen is a cinematic shot of your ship passing a ringed gas giant.
  Stations are a hangar. The star map is a rotatable 3D map. Pause and other in-game menus blur the live
  scene behind them.

## Setup on Debian (12 / 13)

```sh
sudo apt install python3 python3-venv libgl1 libgl1-mesa-dri mesa-utils
cd ~/starbound-horizons-remastered
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt     # pygame 2.6.1, moderngl 5.13.0, numpy 2.5.5, piper-tts 1.9.2 (voices), pytest
```

The pinned Pygame is the same distribution the original uses (`pygame`, not `pygame-ce`). Do not install
both into one environment.

To check that your driver offers OpenGL 3.3 core:

```sh
glxinfo -B | grep -i "core profile"
```


### Debian package

On Debian 13 or later, `packaging/build-deb.sh` builds an installable `.deb` of the game, plus one for the story's voices and an optional high-resolution texture pack (8K ground, 4K hulls, asteroids, and planet detail from orbit and on the way down, generated on your GPU at build time). See `packaging/README.md`:

```sh
packaging/build-deb.sh
sudo apt install ./dist/starbound-horizons-remastered_*_all.deb ./dist/starbound-horizons-remastered-voices_*_amd64.deb \
    ./dist/starbound-horizons-remastered-hd-textures_*_all.deb
```

## Launch

```sh
.venv/bin/python -m starbound_remastered                 # title screen
.venv/bin/python -m starbound_remastered --quick-start   # straight into flight
.venv/bin/python -m starbound_remastered --fullscreen --size 2560x1440
.venv/bin/pip install -e . && starbound-horizons-remastered  # optional: adds a command to the venv
```

| Option | Meaning |
| --- | --- |
| `--fullscreen` / `--windowed` | start mode (F11 toggles in game) |
| `--size WxH` | window size |
| `--seed N` | universe seed for new flights |
| `--data-dir DIR` | settings, logs and saves (default `~/.local/share/starbound-horizons-remastered`, or `$SBH_REMASTERED_DATA_DIR`) |
| `--legacy-dir DIR` | where the 2D game's saves are, for **Import 2D Saves** (default: the 2D game's own data dir) |
| `--no-sound`, `--debug` | silence; verbose log plus diagnostics overlay (F3 toggles it) |
| `--dev` | developer tools: frame-time graph and memory in the overlay, simulation pause (F6) and single step (F7) |

The 2D game still starts exactly as before, from its own folder with its own command.

## The Lunar Frontier

The whole game runs at real scale. **Title → Lunar Frontier** starts a pilot in the Solar System at
today's date; from the galaxy, **G** on the galaxy map sets the course for Sol and **K** jumps.

What's there:
- **The campaign.** Thirteen missions from Earth orbit to the first town on the Moon: the Apollo sites, polar
  ice, the far side, a rescue, and Port Selene, which you order, assemble and run. **4** opens its screen; a
  tracker at the top right says what to do next. Contracts go on after the ending (`docs/lunar-frontier.md`).
- **Sol.** Six-degree-of-freedom Newtonian flight with flight assist and hold modes, time warp to
  100,000×, the real Sun, planets and Moon from published ephemerides, and the Earth with its atmosphere.
- **The Moon.** Procedural terrain you can land on and walk across: gear, radar, hover hold, vacuum dust, a
  suit with oxygen, samples and footprints.
- **Beyond.** The outer Solar System and heliosphere, 13 real star systems by interstellar drive, a
  telescope with long exposures, deep-sky objects at their real surface brightness, and black holes drawn by
  integrating light rays.
- **The look.** The Cinematic style (the default): vivid nebula skies, a film grade, light shafts, and depth
  of field and motion blur in cutscenes (`docs/cinematic-style.md`). The Astronomical Realism style shows
  the real sky by magnitude. Sound in space is realistic.

More:
- Sol's keys: `docs/controls.md`.
- The physics, sky, catalogues, rendering, exploration, accuracy, performance and licences:
  `docs/spacecraft-physics.md`, `docs/astronomical-realism.md`, `docs/stellar-catalogues.md`,
  `docs/rendering.md`, `docs/planetary-exploration.md`, `docs/scientific-accuracy.md`,
  `docs/performance.md` and `docs/asset-licenses.md`.
- The plan and checklist: `docs/lunar-frontier.md`. Changes: `CHANGELOG.md`.

**Graphics settings.**
- **Settings → Graphics** has the quality preset (Low to Ultra), the visual style (with the Cinematic
  style's switches: light shafts, film grain, depth of field, motion blur, letterbox), eye adaptation, exposure
  and adaptation speed, HDR buffers, MSAA, render scale, bloom, vsync and the frame limit.
- **Settings → Graphics detail** sets shadows, terrain, star density, textures, anisotropic filtering,
  atmospheric scattering, effects, lensing and view distance one by one; the preset then reads *Custom*.
- **Settings → Audio → Sound in space** chooses *Realistic* (nothing heard through vacuum) or *Cinematic*.

## Planetfall (1.6.0)

Fly down below **300 km** over any planet or moon that has ground and the ship goes on in six-axis flight
(Sol's keys, `docs/controls.md`) around the world you saw from space: no cutscene and no separate landing
zone. Set down anywhere: by hand on the gear and radar, or with the **autoland (N)** from orbit. Walk out
(Y) onto the whole planet. Its deposits, structures, vents, lava and seas are everywhere on it, and the
structure scanner leads you to the nearest. Climb back above **360 km** to return to the galaxy's plane, or
just press **V**, **K**, **M** or **3** from wherever you are (out of the ship's seat excepted): the ship goes
back to the galaxy's plane and the warp, jump, map or mining-site key does its work there. Multiplayer keeps the
classic landing zones. Details: `docs/planetfall.md`.

## Story jump

The campaign's sites are often tens or hundreds of light-years apart. Press **B** in the galaxy and the jump
drive charges for 6 seconds, then jumps straight to the current story objective (or, with no story objective,
your first side quest's). It costs 2.5 fuel whatever the distance, and works even inside a star system's
gravity well, at any speed and with hostiles about. You arrive beside a station ready to dock, in orbit
1,500 km above a world you must land on, or just off a signal or wreck. The trip still takes the jump's time in
transit. You can't use it in warp or cruise, or in Sol. B again cancels it while it charges.

## Asteroid belts (six-axis space)

The Solar System has its **main belt** (2.1-3.3 AU) and ε Eridani its **inner belt** and **outer ring**, at
their real emptiness: the HUD counts the bodies around you, and the nearest is usually millions of kilometres
off. **Ceres, Vesta, Pallas and Hygiea** are bodies you can warp to and land on. To mine, warp to one of the
**asteroid fields** (the map's "… Field" entries: one on each large family's orbit, and one in each of
ε Eridani's belts). Each is a clump of 260 tumbling rocks; aim the nose at a rock and hold the **mining laser
(1 or Right Ctrl)**. Rocks bounce the ship, and a hard strike damages it. Details: `docs/asteroid-belts.md`.

## Easier rules (1.9.0)

At real scale a belt is a thin ring astronomical units across and a mining company's depot a speck in it, so
the game now finds them for you, and the travel rules that made journeys a chore are gone. They are always on.

- **Mining sites on screen:** the nearest asteroid field and Vanecroft depot are marked in amber in the flight
  view, with an arrow at the screen's edge when they are off it. In Sol and ε Eridani the nearest field is
  marked, with its depot beside it.
- **3: course to the nearest mining site.** In the galaxy it sets the course to the nearest field or depot
  (press again for the next); a site in another system is a jump (K) away, then a warp (V). In Sol and
  ε Eridani it targets the nearest field: V warps there and drops out beside its depot, close enough to dock
  (2) at once.
- **Warp** turns the ship for you, and hostiles don't disrupt it. A warp to a station ends docked.
- **Cruise** engages inside a system and near hostiles. **Jumps** go at any speed and with hostiles about.
- **Planetfall:** V, K, M and 3 work from low over the world; no climb to 360 km first. Sol's warp works inside
  an atmosphere.
- **Save anywhere:** in warp, cruise, interstellar transit, a fight or while a jump charges. A drive in
  mid-trip is saved as arrived; a charging jump and the hostiles aren't saved. Only a disabled ship can't be.
- **Half the fuel and power** for every drive (warp, cruise, jump, story jump, Sol's interstellar drive and the
  intergalactic jump).
- **Docking** reaches 150 m from a station's hull at up to 80 m/s (it was 45 m and 40 m/s); a six-axis depot
  7 km at up to 20 m/s.

## Photo mode, milestones and paint (1.13.0)

- **Photo mode** (F12 or the pause menu): the flight stands still while you move a free camera round your ship, choose
  the lens, exposure, tilt and focus, and save pictures. Keys: `docs/controls.md`.
- **Milestones:** 22 long-term goals (systems entered, worlds scanned, missions, mining, fights, the story) with a page in
  the journal. Each pays credits once; an older save is paid for what it has already done.
- **Paint shop:** at every station. Ten paint jobs: three come with the ship, milestones unlock the others.

## Vanecroft Mining Company (the miner update)

Every belt now has **Vanecroft Mining Company depots**, stations built onto asteroids. In the galaxy there is
one beside each belt; in Sol and ε Eridani there is one beside each asteroid field. Depots:

- pay 20% over the market for ore and ice;
- sell mining gear;
- refuel and repair;
- post ore contracts;
- sell **mining rigs** (2,400 CR).

To use a rig, take it out to the depot's asteroid field: with a rig in the hold the HUD marks the nearest rock
that can take it (**RIG: ANCHOR HERE**), and **3** flies you there. Within 2 km, press **E** in the galaxy (**2**
in six-axis space) to anchor it. From then on the rig runs on its own schedule, even while you're light-years
away: it cuts 36 units an hour, nonstop; every game hour the company's hauler sells its ore to the depot and pays
you (about 220 CR an hour a rig, after the company's 10% royalty); and when its rock is spent, the company's tug
moves it to a fresh rock in the same field. The flight view tells you each sale. At the depot's **Rigs** tab,
Enter switches a rig between **auto-sell** and **hold for pickup** (the ore waits in its 160-unit hopper; fly to
the rig and press the same key to collect). You can run up to 5 rigs.

On the map (**M**), belts are drawn bright and their fields and depots can be selected. **B** jumps the map to
the next mining site, then Enter sets course or V warps. In six-axis space, dock at a depot with **2 /
Return**. Details: `docs/miner-update.md`.

## Controls (default; rebind in Settings → Controls)

| Action | Keys | Action | Keys |
| --- | --- | --- | --- |
| Thrust / reverse | W / S, ↑ / ↓ | Turn | A / D, ← / → |
| Brake | Left Shift, X | Evade | Q |
| Mining laser | Space, F | Cannon | G, Left Ctrl |
| Dock / interact (land: see Planetfall) | E | Hail | H |
| Star map | M | Jump drive | K |
| Cargo | I, Tab | Journal | J |
| Repair | R | Pause | Esc, P |
| Warp drive | V | Cruise drive (open space) | C |
| Flight assist on/off | Z | Particle scanner | N |
| Story jump (to the current objective) | B | Map: next mining site | B (on the map) |
| Camera zoom | mouse wheel | Fullscreen / diagnostics | F11 / F3 |
| Photo mode | F12 | | |

On foot, W/A/S/D move (a light touch on a stick walks), Shift sprints and Space jumps.

### Flight model

Flight is Newtonian. The main drive (about 6 g with full tanks), the reverse thrusters and the RCS thrusters
push the ship; nothing slows it down and nothing limits its speed. Fuel and cargo are mass, so a full
hold makes the ship sluggish and burning fuel makes it lighter. The ship turns on its RCS thrusters and
keeps spinning until they stop it. Stars, planets and moons pull on it.

**Flight assist** is on by default (Z toggles it, **FA ON/OFF** on the HUD). It flies the turn rate you
ask for and stops the turn when you let go, kills sideways drift, and holds the ship against gravity as
far as the RCS thrusters can. Near a station, planet or moon it works relative to that body: the HUD
shows **REL** and the body's name, and "stopped" means keeping pace with it. Moving round a planet or moon
faster than 300 m/s it keeps your orbit instead (**FA ORBIT**): it damps only drift towards or away from
the body and lets the orbit carry you; slower, it holds you still as near a station. The brake burns every
thruster against your motion; the autopilot flips the ship and burns the main drive when there is a lot
to lose. With assist off, every turn and every drift is yours to correct.

The HUD shows speeds in m/s and km/s and accelerations in g. Close to the heaviest stars (B and O) their
pull is stronger than the main drive.

### Cruise drive

Between star systems, press **C** for the cruise drive. Thrust raises the speed and reverse lowers it,
up to 0.92 c, shown on the HUD with γ. At those speeds the sky changes as relativity says it should. The
stars crowd towards where you are heading (aberration), and starlight turns brighter and bluer ahead and
dimmer and redder behind (Doppler shift). The drive folds space, so the compressed map goes by at a few
km/s.

It engages anywhere, inside a star system too, and with hostiles near: the system you start in doesn't hold
it, so it carries you straight out. It drops out by itself before the next star system's outer orbits (mass
lock) and when the tanks run dry. C or the brake drops out sooner. Either way you are back in normal space
with the speed you had when you engaged it. You can't fire or mine while cruising (a save made in cruise
loads back in normal space). Jumps between sectors work as before.

### Stars and the particle scanner

Every star has the Sun's detail, scaled by its class. You can see granulation, sunspots in pairs,
faculae, the limb darker and redder than the middle, the chromosphere's pink rim, prominences, flares,
and the corona with its streamers. Cool stars (M, K) are the most active, and red dwarfs flare often.
A stars barely have spots. B and O stars blow fast winds instead, and white dwarfs are quiet.

Stars send out the solar wind along the Parker spiral (protons, electrons, alphas and heavier ions),
bursts of energetic particles after flares, light and neutrinos. In the normal view the wind and light
are faint. Press **N** for the **particle scanner**. It colour-codes every kind, neutrinos included,
and lists their fluxes at the ship in real units. A big flare's particles arrive a while after its light
and only where the spiral field line connects you to the flare site. The scanner warns of a
**radiation storm** when they do.

### Mouse flight (default; Settings → Gameplay → Flight controls)

Fly by giving orders, in the style of EVE Online. The autopilot flies the ship using the same controls as the
keys, so fuel, power and collisions work exactly as in manual flight. Any flight key takes control back.

| Mouse | Does |
| --- | --- |
| Left click | select a ship, asteroid, world, station or site; the *Selected item* panel (top right) shows its range and order buttons |
| Double click | empty space: fly in that direction · asteroid: mine it · anything else: approach |
| Right click | orders menu: **Mine**, Approach, Orbit, Keep at range, Dock, Land, Attack; in empty space: Fly here, Stop ship |
| Left drag / wheel | turn the camera round the ship / zoom (much further out than the chase camera) |

**Mine** flies to the rock, steering round other asteroids on the way. It then stops in laser range,
lines up and cuts. It rests the laser before it overheats, moves on to the fragments when the rock breaks
apart, and stops when the rock is used up or the hold is full. **Dock** and **Land** approach slowly
enough to be allowed in, then dock or land for you. Choose **Classic keys** in Settings to bring back
the chase camera and keyboard-only flight.

### On foot

Walking and running follow real locomotion. A suited explorer runs at about 3.8 m/s and sprints at
6.5 m/s on a 1 g world, and takes a second or so to get up to speed. In low gravity your feet barely grip,
so you can't run fast (about 2 m/s on a Moon-like world) and you take long to stop. Running there becomes
a loping train of low hops. Heavy worlds slow you down. Ice is slippery. Slopes slow the climb, and
samples you carry slow you a little. Sprinting tires you, and you get your breath back by walking or
standing still. The HUD under the suit panel shows your gait and speed.

### Warp drive

Warp covers the distance between flying and jumping: anything 20 km to 500 AU away, such as the far
planets of a system, the next star, a station or an asteroid field. Choose **Warp to** from the right-click
menu or the Selected item panel, or press **V**. V warps to the selected object, or to the next route
waypoint if nothing is selected, so it also works with classic keys. The drive turns the ship onto the
destination itself, the warp bubble forms in about a second, and then it streaks there at a few thousand m/s.
It drops out near the target, nearly at rest and clear of anything solid. A star drops you outside its heat.
A warp to a station hands over to the autopilot, which brings you in and docks.

A warp costs some power and a little fuel. Hostiles nearby no longer disrupt it. You can't jump, mine or
fire while in warp (a save made in warp loads at the drop-out). Neither warp nor the jump drive (K) asks you
to leave a system's gravity well or to slow down: both work from anywhere, even right beside a planet or a
station.

### Multiplayer

On the title screen, choose **Multiplayer**, type the server address (`host` or `host:port`), a pilot
name and a password, then pick **Create pilot** the first time and **Log in** after that. Everyone on a
server flies in the same galaxy, and the server keeps your flight. Your local save slots are never
touched by a multiplayer flight.

- **Other pilots** appear with their name and distance. Fleet mates are green, and an arrow at the
  screen edge points to the ones out of view. Right-click another pilot for *Approach*, *Orbit*,
  *Keep at range*, *Warp to* or *Invite to fleet*.
- **Chat:** press **Enter** (or **T**), type, then press Enter to send or Esc to cancel. Up recalls what
  you sent. Plain text goes to everyone. `/l` is local (nearby), `/f` is your fleet, `/w name text`
  whispers. `/invite name`, `/accept` and `/leave` manage fleets, and `/who` lists who is online.
- **Saving:** autosaves and **Save to Server** in the pause menu go to the server. **Leave Server**
  saves, then disconnects.
- **Encryption:** without TLS the password crosses the network unencrypted. The Multiplayer screen
  warns you when that happens for a server outside your PC or LAN. To run a server, set up TLS, or
  give a player your certificate, see `docs/server.md`.

### On foot

| Action | Keys |
| --- | --- |
| Walk (relative to the camera) | W A S D |
| Sprint / jump | Left Shift / Space (rebindable as *Sprint* and *Jump (on foot)*) |
| Look around / zoom | hold right mouse and drag / wheel |
| Skip the landing / boarding cutscene | Space, Enter, Esc, E or a mouse click |

In multiplayer (single player lands by planetfall, above), each landing plays a short cutscene: the ship settles onto the pad, the canopy opens and the explorer jumps
down. On a world nobody has set foot on before, the explorer stops to take in the view and the world's
name comes up as *New world discovered*. A revisit is shorter. Walking back to the ship plays the reverse:
the explorer jumps aboard and the canopy closes before take-off.

Jumps follow each world's gravity: about half the explorer's height at 1 g, several body heights with long,
floaty arcs on small moons, and short hops with heavy landings on high-gravity worlds.

## Running a server

`python -m starbound_server` hosts a shared galaxy on port 47610 (standard library only). See
`docs/server.md` for LAN or VPS hosting, TLS, backups and the protocol.

`python -m starbound_server.updates` is a private update server: it gives your players new versions of the game. See
`docs/updates.md`.

## Importing 2D saves

Use **Title → Import 2D Saves**. It lists the original game's save slots and **copies** the one you pick
into this edition's save folder. The original files are only read; they are never moved, changed or deleted.

## Tests

```sh
.venv/bin/python -m pytest -q                                     # headless: rules, engine, scenes
SBH_GL_SMOKE=1 .venv/bin/python -m pytest -q tests/test_gl_smoke.py  # real GPU: every screen renders
.venv/bin/python -m starbound_remastered.smoke --out .smoke       # same, keeps screenshots in .smoke/
.venv/bin/python -m starbound_remastered.smoke --bench 30 --out .bench   # frame-time benchmark
.venv/bin/python -m pytest -q tests/test_route.py                  # the Lunar Frontier route, end to end
```

`tests/test_route.py` flies the whole route in one game, headless:

1. launch;
2. an Earth flyby;
3. the Moon's approach;
4. lunar orbit;
5. the descent;
6. the landing;
7. outside the ship;
8. a crater;
9. back aboard;
10. take-off;
11. the interstellar drive;
12. the galactic centre through the telescope;
13. save and restore.

`--route` picks the benchmark's route: `galaxy`, `sol` (low Earth orbit, the Moon, Saturn), `moon` (orbit,
landed, on foot) or `deep` (Cygnus X-1, Gaia BH1, the telescope). Run the GL tests on an NVIDIA laptop with
`__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia`.

The benchmark flies a fixed scripted route with vsync off. It writes the GPU name and the median, 95th and
99th percentile frame times to `.bench/bench.json`. Use `--display '{"msaa": 8}'` or
`--size 2560x1440` to compare settings.

## Troubleshooting

| Problem | Try |
| --- | --- |
| "graphics error … OpenGL 3.3" at start | `glxinfo -B`; install `libgl1-mesa-dri`; update the GPU driver |
| Black window or crash under Wayland | `SDL_VIDEODRIVER=x11 .venv/bin/python -m starbound_remastered` |
| NVIDIA laptop runs on the Intel/AMD iGPU | Since 1.5.1 the game asks for the NVIDIA GPU itself on PRIME laptops, however it is started (the log says "drawing on the NVIDIA GPU"), and falls back to the integrated GPU if the NVIDIA one can't open the window. It needs the NVIDIA driver loaded (`lsmod | grep nvidia`). To use the integrated GPU on purpose: `SBH_GPU=integrated starbound-horizons-remastered` |
| Low frame rate in fullscreen on a high-DPI screen | Settings → Display → Resolution: in fullscreen it picks the resolution the game draws at (for example 2560 × 1600 on a 3408 × 2130 panel), stretched to the screen and sharpened |
| Low frame rate | Settings → Graphics: render scale 0.75, MSAA 2×, quality Medium; or lower single items in Settings → Graphics detail. F3 shows the GPU time per frame, to tell a slow GPU from a slow CPU |
| No sound | check `pactl info`; or run with `--no-sound` |
| Anything else | the log is `~/.local/share/starbound-horizons-remastered/logs/starbound.log` |

## Layout

```
starbound_remastered/
  sim/ content/ core/ platform/   rules copied from starbound-horizons 0.1.0
  audio/     numpy DSP, sound designs, music composer, voices (Piper TTS + radio fx), render process, audio manager
  gfx/       window (HDR, bloom, post), renderer, shaders, meshes, camera, space/hangar/terrain/starmap views
  ui/        canvas (fonts, panels), widgets (menus), theme, flight HUD
  scenes/    title, flight, pause, station, surface, navmap, inventory, journal, comms, rescue, saves, settings, info
  smoke.py   GPU smoke test and benchmark
  assets/fonts/  Quicksand (SIL OFL 1.1), DejaVu Sans (Bitstream Vera licence), with licence files
  sim/sol/   the real systems: ephemeris, 6DOF flight, landing, terrain, spacewalk, interstellar systems
  assets/sky/    the bright-star catalogue (HYG v4.4, CC BY-SA 4.0)
tools/build_catalogue.py   converts the HYG database into the bundled catalogue (offline)
docs/remaster.md   architecture, status, measurements, resume point
docs/lunar-frontier.md   the Lunar Frontier: analysis, plan, checklist, blockers
```
