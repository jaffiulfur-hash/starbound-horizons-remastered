# Changelog

All notable changes to Starbound Horizons Remastered. Released versions match `debian/changelog`.

## Unreleased

### Added
- **Traffic at stations.** Freighters, shuttles, survey ships and ore haulers call at every station: they drop out
  of cruise, brake in to a berth, load and unload, and burn away again, each named and labelled with what it is doing.
  Freighters and haulers change the stock of the station's market as they come and go. Firing on one costs standing
  with whoever owns the space, and the ship leaves at once. Traffic follows from the galaxy's seed and the clock, so
  saves are unchanged.
- **Ambience and interface volume** in Settings → Audio, beside master, music and effects. Ambience is the ship's
  interior, life support, wind and the suit; interface is menu and trading sounds. Your current effects volume is
  carried over to both.
- **Developer tools** behind `--dev` (or `SBH_DEV=1`): a frame-time graph and memory figures in the F3 overlay,
  simulation pause (F6) and single step (F7).
- **Outposts' lights at night.** A world with solid ground and a station in orbit shows a few clusters of warm light on
  its night side: in the galaxy, on the system map and in six-axis flight.
- `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT_ROADMAP.md` and `docs/KNOWN_ISSUES.md`.

### Changed
- **Real air on worlds in the galaxy.** Atmospheres scatter the star's light instead of drawing an even rim: a bright
  limb on the day side, a dark one at night, a thin lit crescent when the star is behind the world, and sunsets in the
  air's complementary colour.
- **The scan panel shows a world's radius and mass.**
- **Ringed gas giants cast shadows.** In the galaxy the planet's shadow falls across its rings and the rings' shadow
  across the planet, and rings seen from their unlit side are dimmer.
- **Eclipses on every world.** In six-axis flight a planet's shadow now falls on its moons, a moon's on its planet and
  on its sister moons, in any star system. Only the Earth and the Moon did this before.
- Rings now lie in their planet's equator, parallel to its cloud bands (they were tilted on their own).

### Fixed
- **Ringed gas giants lost their rings** when seen in six-axis flight, from orbit round one of their moons or from
  its surface. They keep them now, with the same extent, colours and gaps.
- **The stellar wind stood still.** The particles streaming from every star (and the particle scanner's display) were
  frozen and flare particles did not show: their clock was never set.
- A star picked on the galaxy map looked different each time the game was started, and unlike the same star in flight.
- A failed terrain or rock worker on the Moon is now logged.

## 1.15.0 — 2026-12-28

### Added
- **The Lunar Frontier is a full game mode.** Thirteen voiced missions take a new pilot from Earth orbit to the first town
  on the Moon: walk among the Apollo landers, find ice in a crater that never sees the Sun, raise a radio telescope on
  the far side, answer a distress call, and build Port Selene. It has an ending, and goes on after it.
- **Port Selene:** nine modules to order and assemble on foot. The base refuels and repairs your ship, buys your cargo,
  sells better suits and earns credits every day.
- **A rover** to drive, with headlights and air for your suit; a garage makes it faster.
- **Thirteen real places on the Moon**, eight of them historic, with the old spacecraft still standing there. Set a course
  and the ship flies there and lands itself, or hops from one site to the next.
- **Contracts** without end: surveys, weather stations, supplies, rescues and tours.
- **The Frontier screen** (4) with missions, sites, the base and contracts; a mission tracker and markers in flight and on
  foot. **Wait for daylight** when a site is in the two-week lunar night.
- Five milestones and two paints.

### Changed
- **The Solar System's planets look like themselves:** Mercury's rays, Venus's cloud deck, Mars's dark regions and polar
  caps, Jupiter's belts and Great Red Spot, Saturn's hexagon and rings, the banded ice giants, the Moon's real seas, and
  the larger moons and dwarf planets, with winds, aurora and lightning.
- A ship lost on the Lunar Frontier is towed to Port Selene or Earth orbit, not out of the Solar System.

### Fixed
- **The autoland could dive into the ground** when it was started from rest a few kilometres up. It now slows down in time.
- The key hints on a spacewalk ran out of their panel.

## 1.14.0 — 2026-12-27

### Changed
- **A new warp drive effect.** A bubble closes round the ship as the drive spools, a ring of light bursts out as it engages,
  and you fly through a tunnel of streaking starlight and glowing plasma while the stars crowd forward. A second ring runs
  ahead when you drop out. The Solar System's warp, which showed almost nothing, has it too.

## 1.13.0 — 2026-12-26

### Added
- **Photo mode** (F12 or the pause menu): a free camera round your ship in flight, landed or on a spacewalk, with lens,
  exposure, tilt and focus. Pictures are saved without the interface.
- **Milestones:** 22 long-term goals with rewards, on their own page of the journal. Older saves are paid for what they
  have already done.
- **Paint shop** at every station: ten paint jobs for your ship, seven of them unlocked by milestones.

### Changed
- **A larger sky** in the Cinematic style: a Milky Way about twice as wide, larger dust clouds with finer threads, larger
  nebulae with open filaments, a near galaxy, and a sharper picture at every quality.

### Fixed
- **A crash in flight**, at the start of about one new flight in forty: near a star without planets the light on the ship
  could divide by zero. It could also be dimmed by the wrong star's distance.

## 1.12.0 — 2026-12-26

### Added
- **A private update server.** `python -m starbound_server.updates` gives your players the newest installer in a folder.
  They paste your link once, in Settings → Updates; from then on the title screen says when there is a new version, and
  the game downloads, checks and installs it (Windows). See `docs/updates.md`.
- **A small Windows update installer**, without the high-resolution textures; installed ones stay.

### Fixed
- **Ray tracing works on more PCs.** Where Vulkan can't share its picture with OpenGL, or the game's OpenGL runs on another
  graphics card, the picture is now copied instead (a little slower). Sharing is tested first and dropped if it fails.
  When ray tracing is still not possible, the setting says why.
- **Pasting** (Ctrl+V) into text boxes did nothing.

## 1.11.0 — 2026-12-26

### Added
- **The fast graphics card on Windows.** On a PC with two GPUs the game now asks for the NVIDIA or AMD one, as it
  already did for NVIDIA on Linux. Settings → Graphics shows the card in use, F3 adds its memory and driver, and the
  title screen says so when Windows still picked the slower one.
- **The high-resolution texture pack comes with the Windows installer** (and as a second zip for the portable version).

- **Ray tracing** for NVIDIA RTX and other cards that can: ships, stations and rocks cast real sun shadows on each other
  and mirror each other in metal and gloss. Settings → Graphics → Ray tracing; off at first. It works through Vulkan
  beside the game's OpenGL, and switches itself off if anything goes wrong.

### Changed
- **The cinematic sky looks like our own.** Instead of large pink and violet clouds everywhere: dark space crossed by
  the Milky Way as long exposures show it, with its warm core, dark dust lanes and small nebulae along the band.
- **The texture pack is much lighter.** Planets and asteroids skip the texture reads that barely show: in a software
  test the planet shader took 63% less time and the rock shader 32% less, for the same picture. The textures come
  into use almost at once and sharpen as they load, uploads no longer make the driver wait, and their sizes fit the
  card's memory (8K hulls need an 8 GB card).
- Integrated AMD and Intel GPUs are recognised by their Windows names too, and get settings that suit them.

## 1.10.1 — 2026-12-26

### Added
- **The game for Windows** (64-bit Windows 10 or later): an installer and a portable zip, built by GitHub Actions
  (`packaging/README.md`). On Windows the game now uses the precise reversed-Z depth and can load the
  high-resolution texture pack, runs its sound and terrain helpers from the packaged game, and shows a message box
  when it can't start.

### Fixed
- **The "lag" around asteroids.** In an asteroid field the ship could hit rocks it was nowhere near: it was dragged
  back up to about 300 m, or held against nothing at full thrust. Collisions are now worked out relative to each
  rock's own motion. Real hits bounce once, and leaning on a rock slides off it instead of sticking.
- **A crash on rescue** (and whenever the world's origin moved) with a rock in the mining laser's line.
- **Asteroid fields without a depot** are a frame of reference too: Stop, brake, flight assist and the speed readout
  work relative to the field instead of its orbital speed.
- **Autopilot.** Orbiting no longer rams the target, stops allow for a heavy hold, approach and keep-at-range settle
  instead of hunting to and fro, mining holds still by moving rocks, and attack steers round obstacles.
- **Fights in orbit.** Bolts start at the muzzle and hit only what they reach; enemies and aim assist aim at where
  the target is now.
- **Sparks, debris and ore** stay beside the ship and rocks in orbit instead of vanishing behind.
- The physics step in an asteroid field takes about half the time.
- **A possible crash while drawing menus**: gradients no longer go through a pygame routine that read past its input.

## 1.10.0 — 2026-12-24

### Changed
- **The Cinematic style is upgraded and is now the default** for new players. Settings files saved before
  keep their style; switch in Settings → Graphics → Visual style.
  - Vivid painted skies: more and larger nebulae across the whole sky, a brighter Milky Way band, a faint
    coloured wash so no view of space is empty, and a finer bake. In the Solar System the real catalogue
    sky is kept, with its Milky Way and deep-sky objects brought out like a long exposure.
  - Film lens and grade: a teal-and-amber grade with a filmic curve, a stronger vignette, fine film grain,
    a longer anamorphic streak, star glare spikes and fuller bloom on engines, lasers and stars.
  - Light shafts from a star, cut by planets, ships and rocks in front of it.
  - Cinematic camera: depth of field and motion blur in cutscenes and on the title screen, and an optional
    2.39:1 letterbox in flight.
  - Each effect has its own switch on the Graphics page. The Astronomical style is unchanged.

## 1.9.1 — 2026-12-24

### Added
- **Mining rigs run on their own schedule.** A rig now cuts nonstop: every game hour the Vanecroft hauler sells
  its ore to the field's depot and pays you (about 220 CR an hour a rig, after the 10% royalty), and when its
  rock is spent the company's tug moves it to a fresh rock in the same field. Sales and moves show in the flight
  view. The depot's Rigs tab switches a rig between auto-sell (the default, for rigs already out too) and hold
  for pickup, and shows what each has earned.
- **Finding a rock for a rig.** With a rig in the hold the HUD marks the nearest rock that can take it
  (**RIG: ANCHOR HERE**), and 3 flies you there. Rigs anchor from 2 km (was 600 m).

## 1.9.0 — 2026-12-24

### Added
- **Mining sites marked and one key away** (`docs/easier-rules.md`). The nearest asteroid field and Vanecroft
  depot are marked in amber in the flight view, with an arrow at the screen's edge when off screen; in Sol and
  ε Eridani the nearest field's label turns amber. The new **mining-site key (3)** sets the course to the
  nearest field or depot in the galaxy (again: the next), or targets the nearest field in six-axis space. A
  six-axis warp to a field now drops out beside its depot, close enough to dock at once, and a galaxy warp to a
  station ends with the autopilot docking.

### Changed
- **The easier rules, always on.** The warp drive turns the ship for you (no lining up). Hostiles no longer
  disrupt the warp, cruise or jump drives. The cruise drive engages inside a star system and carries you out.
  Jumps go at any speed. In planetfall, V, K, M and 3 work from low over the world (no climb above 360 km
  first). Sol's warp works inside an atmosphere.
- **Save anywhere**: in warp, cruise, interstellar transit, a fight or while a jump charges. A drive in mid-trip
  is saved as arrived; a charging jump and the hostiles aren't saved. Only a disabled ship can't be saved.
- **Half the fuel and power** for every drive, and a longer **docking reach**: 150 m at up to 80 m/s at
  stations (was 45 m, 40 m/s), 7 km at up to 20 m/s at six-axis depots (was 600 m, 6 m/s).

## 1.8.2 — 2026-12-24

### Changed
- **No gravity-well blocker on the drives.** The jump drive (K) no longer asks you to leave a star system's
  gravity well. It jumps from anywhere along the route, as the story jump already did. In six-axis space,
  the interstellar drive (K, from the star chart) and the jump home to the galaxy no longer need weak
  gravity either; they still refuse while you're landed or in warp. The warp drive (V) never had this
  blocker. Its other limits stay: hostiles nearby, too short a hop (under 20 km), power and fuel.

## 1.8.1 — 2026-12-24

### Fixed
- **Accepting a hail closed the game.** Accepting a side-quest hail cleared the hail, and the hail screen,
  updated once more before it closed, took that as the caller hanging up and closed a second time, removing
  the flight screen too. The game then shut down as if you had quit. Screen changes asked for by input now
  happen before the next update, and the hail screen closes only once.

## 1.8.0 — 2026-12-24

### Added
- **The miner update: Vanecroft Mining Company** (`docs/miner-update.md`):
  - **Depots** are company stations built onto belt asteroids: one beside field I of every galaxy belt, and
    one beside each Sol and ε Eridani field. They pay 20% over the market for ore and ice, sell mining gear,
    refuel and repair, post ore contracts, and sell mining rigs. In six-axis space they're solid, and you
    dock with the new *Dock at a depot* action (2 / Return).
  - **Mining rigs** are bought packed (2,400 CR, 4 t) and anchored to a field rock (E in the galaxy, 2 in
    six-axis space).
    - A rig cuts 36 units an hour into a 160-unit hopper while you're away.
    - Collect at the same key; the company keeps 10% royalty.
    - You can run 5 rigs at once. A rig on a spent rock packs itself back into the hold.
    - Rigs are saved, and older saves load with none.
  - **Maps:**
    - Galaxy map (M): belts are drawn bright, and fields and depots can be selected, set as a course or
      warped to. Fields are waypoints and autopilot targets. B opens the next nearest belt system with its
      depot picked.
    - Six-axis map: Sol's main belt and ε Eridani's belts are drawn as amber bands. Fields show their
      depot. B picks the next field.
  - Depots are not civil stations, so the start, the story, side quests and mission targets never pick one.

## 1.7.1 — 2026-12-24

### Added
- **Story jump (B):** one jump, any distance, straight to the current story objective, or to your first
  side quest's when there is no story objective. The campaign is no longer a long ride between its sites.
  - It charges for 6 seconds, costs 5 fuel at any distance, and works inside a system's gravity well.
  - You arrive beside a station ready to dock, in orbit 1,500 km above a world you must land on, or just off
    a point of interest.
  - The HUD offers it whenever an objective is elsewhere. It can't be used near hostiles, in warp or cruise,
    in Sol, or during planetfall.
  - It's a new rebindable action, *Story jump*, on B.

## 1.7.0 — 2026-12-23

### Added
- **Asteroid belts in six-axis space** (`docs/asteroid-belts.md`):
  - **Sol's main belt** at its real numbers (about 1.2 million bodies over 1 km, with the Kirkwood gaps)
    and **ε Eridani's** inner belt and outer ring. The HUD counts the bodies around the ship.
  - **Ceres, Vesta, Pallas and Hygiea:** you can warp to them, orbit them and land on them.
  - **Asteroid fields:** eight in the main belt, on the orbits of its large families, and one in each of
    ε Eridani's belts. Warp to one and you find 260 tumbling rocks to fly among (they bounce the ship, and a
    hard strike hurts).
  - **Mining in six axes:** the laser on a new key, 1 or Right Ctrl. The ore goes to the hold, and a
    mined-out rock stays gone in the save.

## 1.6.2 — 2026-12-23

### Fixed
- Galaxy flight no longer looks frozen above about 1.5 km/s. The space dust, the one thing near the ship that
  shows it moving, faded out completely by 1.5 km/s (since 1.5.1, to stop it strobing). After that nothing
  moved on screen and only the HUD speed kept rising. The dust now stays at every speed: its streaks are one
  frame's travel, so they join up from frame to frame instead of strobing, and they dim as you go faster
  (`gfx/space.py` `dust_look`).

## 1.6.1 — 2026-12-23

### Fixed
- Leaving a station at full thrust no longer looks like the ship locking up at about 1–2 km/s. The station's
  frame of reference ended 5 km out, and the HUD speed jumped from about 0.85 to 7 km/s (the planet's
  frame); W and the turn keys then seemed to do nothing. A station's frame now reaches 1000 km. The ship
  stays in the frame it moves with, and a change of frame fades in over 3 s instead of jumping.
- A rescue tow (or the switch to multiplayer) during planetfall ended the descent properly: it no longer
  overwrote the Solar System's saved state or left the planetfall session behind.

## 1.6.0 — 2026-12-23

### Planetfall: land anywhere and walk the whole planet
- Below 300 km over a planet or moon with ground the ship flies on in six axes around the world drawn from
  space, with the same keys as in Sol. It can set down anywhere on it, and the pilot can walk anywhere.
  Climbing above 360 km returns to the galaxy's plane. The descent cutscene and the 1.5 km landing zones
  are gone from single player; multiplayer keeps them.
- Autoland (N): from orbit to standing on the ground, braking the orbit on the main engine, gear down
  below 4 km, the hover hold for the last 450 m. Any flight key takes over. It needs the RCS to hover, so
  it is unavailable above about 1.08 g. An autopilot Land order hands over to it at planetfall height.
- Each world's deposits, structures, vents, lava and seas are spread over the whole sphere. Hazards drain
  the suit's integrity, which recharges near the ship. The structure scanner points to the nearest
  unsurveyed structure within 25 km, and E surveys it. Deep water can't be waded.
- Story and side-quest "land on" steps complete on touchdown. The first landing on a world goes in the
  journal, and samples and surveys count as before. Saves keep the descent, the walker and the suit.
- The world's air is drawn from inside: its sky, the star through it and the haze over the ground.
- Measured at 1080p High (RTX 4060 laptop): in the air 160 fps, landed 121, on foot 108 (p99 23.6 ms).

### Fixes
- A ship standing on a fast-turning world no longer slides along the ground at long frames: each physics
  substep uses the body's orientation at its own time.
- Walking with the third-person camera no longer rebuilds the ground under the walker twice a frame (on the
  Moon too).
- Planets in the galaxy view turn about a fixed, tilted pole (a real obliquity), so the ice caps stay on
  the poles.

## 1.5.2 — 2026-12-23

- Flight assist keeps your orbit near planets and moons: moving round one faster than 300 m/s it damps
  only drift towards or away from it and lets gravity carry the ship (**FA ORBIT** on the HUD); slower, it
  holds the ship still as before. Stopping dead beside a planet meant fighting its whole gravity with the
  RCS thrusters and bled the orbital speed away. Stations are unchanged.

## 1.5.1 — 2026-12-23

### Fixes
- New Flight (and loading a save) no longer opens with full-screen warp-like streaks and a speed of 11 km/s:
  the ship's frame of reference is set when the world is made or restored, not only after the first physics
  step. Space dust fades out at high relative speeds and its tails are capped, so it can't paint the screen.
- Cutscenes keep the scene alive: engines, beacons, station spin and other effects no longer freeze under
  them, and a warp effect showing as a cutscene starts fades out instead of staying stuck.
- Story, mission, side-quest and route markers no longer jump about while flying: they are placed where the
  objects are drawn (between physics steps) rather than where they were at the last step, which differed by
  up to ~200 m on a 165 Hz screen. Edge arrows turn smoothly instead of flipping sides, and selection
  brackets, the order line and click picking match the drawn objects too.
- Planets turn like real ones: a day of 16 to 40 hours (gas giants 9 to 17, some slow and backwards like
  Venus), moons and close-in planets tidally locked, on the game clock. They spun once every 1.5 to 2.5
  minutes, on the wall clock.
- The warp key with a station, world or point of interest at the head of the route (where the story puts its
  targets) warps to the object and drops out a safe distance from it; it used to warp to the centre and
  drop the ship inside the planet.
- Cruise drop-out keeps the speed the ship had relative to where it left, now relative to where it arrives,
  instead of leaving it tens of km/s adrift.
- The chase camera stays within 30 m of the ship at real-scale speeds, and no longer gets thrown away after
  a rescue tow, a jump or undocking.
- The warp tunnel's speed uses the speed relative to the local frame, not the orbital speed round the star.
- On NVIDIA PRIME laptops the game draws on the NVIDIA GPU however it is started (not only from the menu),
  and falls back to the integrated GPU if that fails; `SBH_GPU=integrated` chooses the integrated one.
- Solar System:
  - Closed-loop life support: the ship recycles 98% of the cabin air (as the ISS recovers its water), so a
    full tank lasts about 12.5 hours instead of 15 minutes, for 0.4 power per second. Without power the
    recycler stops, the tank drains at the full rate and the HUD says so. The galaxy keeps its 15-minute
    tank.
  - Arriving from the galaxy puts the ship in a circular orbit about the Earth; at rest it fell straight in
    and, on high time warp, through the planet with its speed blowing up.
  - Time warp slows before a path that dips into a planet's surface or air, and the integrator's steps are
    sized for the closest approach.
  - No saving during an interstellar voyage (the save lost the voyage and the fuel spent on it).
  - No time warp while the warp drive aligns or spools (the drive could stay stuck aligning).
  - Footprints, landings, systems visited and boundaries crossed are kept between visits and saved.
  - On foot, the helmet-lamp key no longer also cycles the target.
  - After leaving Sol, the galaxy ship comes back at rest in its local frame.

## 1.5.0 — 2026-12-23 — The Lunar Frontier Update

The design, plan and checklist are in `docs/lunar-frontier.md`.

### Real scale and foundations
- The whole game runs at real scale: real star radii and masses by class, orbits in AU, real planet radii
  and masses, moons inside their Hill spheres, stations in low orbit, sectors about 10 light years across.
- High-precision positions (integer cells of 2^40 m plus a local offset) and a floating origin that follows
  the ship; an infinite reversed-Z projection, so planets and stars are drawn at their real size and distance.
- Units and constants in one place (`core/units.py`); HUD distances in m, km, AU and ly.
- Warp is the in-system faster-than-light drive; cruise and jumps cross interstellar space. Faster-than-light
  travel is gameplay and stays outside the physics.
- Saves: format 2 (real scale). Format 1 saves, including the 2D game's, are upgraded when read and the
  format 1 file is kept for good as `<slot>.v1.json`. Multiplayer protocol 2.

### The sky
- The Astronomical Realism style (the default) and the Cinematic style (the painted 1.4 skies), independent
  of the quality preset.
- 8,920 naked-eye stars from the HYG database v4.4 (CC BY-SA 4.0), plus procedural fainter stars to
  magnitude 8.5; magnitude-correct flux, blackbody colour, no twinkling.
- A Milky Way integrated from a galaxy model with dust and reddening, calibrated to measured sky brightness,
  baked to an HDR cube map; every game galaxy gets its own.
- Eye adaptation measured on the GPU, a dark-adapted mode, exposure compensation and adaptation speed.

### The Solar System (Lunar Frontier on the title menu, or G then K from the galaxy map)
- The Sun, eight planets, Pluto, eight trans-Neptunian objects and the Moon from published elements and
  series, rotating on the IAU models, at the real date; time warp to 100,000×.
- Six-degree-of-freedom flight in Sol: quaternions, rigid-body rotation, RCS, main engine, assist and hold
  modes (prograde, retrograde, normal, radial, target, hover).
- Earth with continents from the game's own map, oceans, clouds, ice, city lights and Rayleigh and Mie
  scattering; the Sun at real size; eclipses.
- The Moon: procedural cube-sphere terrain down to 0.65 m with maria, Pike-law craters, rocks and streaming
  without loading screens; landing gear, radar, warnings, hover hold, vacuum dust.
- Spacewalks on the Moon: walk, lope and jump in a sixth of a gee, suit oxygen and battery, helmet lamp,
  rock samples, footprints and a helmet view.
- The outer Solar System: the heliosphere's regions, the Kuiper belt, the scattered disk and the Oort cloud
  at realistic densities.
- Thirteen real star systems (Alpha Centauri, Sirius, TRAPPIST-1, Betelgeuse, Cygnus X-1, the Vela pulsar
  and more) reached by an interstellar drive from the star chart.
- A telescope (H): 1× to 4096×, long exposures, identification, tracking, a catalogue, PNG captures and a
  pulsar light curve. Eight deep-sky objects drawn at their catalogue surface brightness.
- Black holes drawn by integrating light rays per pixel; the Cygnus X-1 accretion disk with Doppler beaming
  and gravitational redshift.

### Sound (SHR-019)
- Realistic sound in space (the default): nothing outside the ship is heard. Shots, hits and explosions
  outside reach the cockpit as sensor tones. Settings → Audio → Sound in space: Cinematic brings the old
  sounds back.
- In the ship in Sol: the main engine as vibration through the structure, thruster valve pops, structural
  creaks under load, electrical hum and life support.
- In the suit: the suit fan, breathing that grows heavy after exertion, footsteps felt through the boots,
  suit warnings and a radio squelch at the end of each transmission.
- A sixth music track, "Long Descent", for planetary approaches, with slow crossfades between space,
  approach and surface.

### Graphics settings (SHR-020)
- Settings → Graphics detail: Shadow resolution, Terrain detail, Star density, Texture resolution,
  Anisotropic filtering, Atmospheric scattering, Volumetric effects, Gravitational lensing and View distance.
  Each follows the quality preset (Auto) or is set on its own; the preset then shows as Custom.
- Settings → Graphics: Adaptation speed and HDR buffers (full 16-bit or compact 11-bit).

### Fixes
- A ship parked on the Moon no longer slides against the ground (the ephemeris velocities are now exact derivatives of the positions).
- A crash when the mouse hover ring grew larger than the screen in interstellar space.
- Suit warnings already given are no longer repeated after a save is loaded.

## 1.4.1 — 2026-12-22

- Faster at high resolutions: the interface layer is cleared and uploaded only where it holds something, straight from memory.
- Fullscreen resolution setting: draw below the screen's resolution and stretch to fit, with contrast-adaptive sharpening (high-DPI panels).
- Post effects at the 3D resolution; lens flare at a quarter of it.
- Less CPU work per frame (space dust, flare schedule).
- The menu entry asks for the discrete GPU (PrefersNonDefaultGPU).
- Diagnostics (F3) show GPU time per frame and the game and screen sizes.

## 1.4.0 — 2026-12-21

- Newtonian flight: thrust, mass (hull, fuel, cargo), angular momentum, no speed cap, gravity from stars, planets and moons. Flight assist (Z) holds heading, kills drift and keeps station relative to the nearest station or world; the autopilot flips and burns to stop.
- Real units on the HUD (m/s, km/s, fractions of c, g).
- Cruise drive (C) in open space up to 0.92 c, with relativistic aberration and Doppler-shifted starlight; mass lock near systems.
- Stars with the Sun's detail by class: granulation, sunspots, faculae, limb darkening, chromosphere, prominences, flares and the corona.
- Solar wind, flare particles, photons and neutrinos; the particle scanner (N) colour-codes them and reads their fluxes.
- On foot: real walking and running speeds, gait by Froude number, traction from friction and gravity, the lunar lope, slopes, stamina.

## 1.3.1 — 2026-12-21

- HD texture pack: 8K hull plating and asteroid rock (from 4K); ground materials at 4K (from 8K), so the pack stays about 2.3 GB.
- New hull plating for derelict wrecks, alien civilisations' patrols, the Ninefold Bastion and ships touched by the Quiet; silenced wrecks drift around the dead zone in chapters 27-40.
- Landing pads: a new deck texture (tread plate, grating, tie-downs) and markings centred on the pad (touchdown ring, target, hazard edges, engine scorch), with or without the pack.
- Reworked looks: hulls (less blotchy grime, chipped edges, shaded pipes), stone, rock, sand, snow, crust, crystal, basalt and ice ground, desert dunes, volcanic vents and calderas, ray craters.
- Planet detail moves to its own texture array; older packs still load.

## 1.3.0 — 2026-12-21

- Story: chapters 11-40 of The Meridian Signal, in three new parts (The Deep Lanes, The Quiet, Horizon's Song), with four new voiced characters and 140 new voiced lines.
- Side quests: eight procedurally generated kinds, offered by station contacts (new Side Quests tab) and by hails in flight (H answers), each with a procedural cinematic when received.
- Journal: new Side Quests and Story pages.

## 1.2.1 — 2026-12-21

- Fix texture flickering: texture-pack and terrain lookups take explicit gradients, so the GPU no longer picks random mip levels at hull, tile and slope borders.
- Fix z-fighting at range: reversed-Z with a 32-bit float depth buffer (falls back to 24-bit depth without GL_ARB_clip_control).

## 1.2.0 — 2026-12-20

- hd-textures: six 4K globe-scale layers for planets seen from space (airless, desert, living, volcanic and frozen worlds, and gas giants), so worlds show the pack's detail from orbit, not only when landing.
- The game Breaks older texture packs, which lack these layers.

## 1.1.0 — 2026-12-20

- New package starbound-horizons-remastered-hd-textures: a high-resolution texture pack generated by the game's own procedural generators (8K ground materials, 4K hull plating for ships and stations, 4K asteroid rock and 4K planet surface detail for close orbit and the landing descent), block-compressed and streamed in the background.
- Settings > Graphics: "HD textures" switches the pack on and off.
- Raider, gunship and patrol hulls, stations and derelicts show plating when the pack is installed.

## 1.0.1 — 2026-12-20

- Fix a crash at the end of the opening cutscene of chapter 1, when the narration outlasts the shots and the closing chapter card holds.
- New icon: a lit, ringed planet with proper day and night shading, and the ship's exhaust flowing from its tail.

## 1.0.0 — 2026-12-20

- First Debian package.
- The Meridian Signal: a ten-chapter story campaign with cutscenes and voiced comms transmissions (voices in the -voices package).
- Procedural music and sound, composed in Python.

