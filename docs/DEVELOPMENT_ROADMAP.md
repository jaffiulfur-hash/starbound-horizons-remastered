# Development roadmap

Written 2026-12-29 against version 1.15.0. Work happens on the local branch `fable-enhancements`; nothing
is pushed without the lead developer's say.

## Reading this

The master directive numbers its milestones SH-001 to SH-017. Those numbers are already used in this
code's comments for the 2D game's milestones (`SH-018` is its audio, `SH-019` its saves), so this roadmap
calls the directive's milestones **FE-001 to FE-017** in the same order.

The directive was written for a Pygame game that still needed a 3D renderer. This repository already has
one: an HDR ModernGL pipeline, procedural planets and stars, a seeded streaming universe, an economy,
missions, a story and versioned saves. Most milestones are therefore a **gap list**, not a build list. Each
entry says what exists, what is missing, and what to do, most valuable first. "Exists" claims were checked
in the code; see `docs/ARCHITECTURE.md`.

## Order of work

1. **FE-001, FE-002** (this session): audit, baseline, first fixes. Done or under way.
2. **FE-004, FE-005, FE-003:** the visible gaps between the galaxy view and six-axis flight: rings that
   vanish on approach, ring and planet shadows, eclipses for every body, draw order of rocks.
3. **FE-012, FE-011:** traffic. Civilian, trader and explorer ships are the largest missing piece of the
   world. Traffic at stations is in (`sim/traffic.py`); ships that fly between systems, and that can be met
   in open space, are not.
4. **FE-007:** power distribution and a docking approach, which give the existing gauges decisions.
5. **FE-010:** points of interest you can do something with (salvage, scanning, anomalies).
6. **FE-015:** the HUD text cost, measured as the largest CPU item.
7. The rest as below.

## Milestones

### FE-001 Repository audit and architecture: done

- **Delivered:** `docs/ARCHITECTURE.md`, this file, `docs/KNOWN_ISSUES.md`, and an audit section in
  `docs/performance.md`.
- **Baseline:** on `main`, the first run stopped at a failure a quarter of the way in (263 passed). The
  whole suite on the branch: 877 passed, 3 failed, 22 skipped. The three fail identically on `main` and
  point at the nouveau graphics driver (`docs/KNOWN_ISSUES.md`).
  The game launched on the real GPU (title, flight, settings, a star close up, the particle scanner, low
  Earth orbit: six of six smoke stages passed).
- **Note:** the directive asks for `docs/PERFORMANCE.md`. `docs/performance.md` already exists, and two
  names that differ only by case cannot both be checked out on Windows, so the audit went into the
  existing file.

### FE-002 Stability and bug fixes: started

- **Fixed:** the five items at the top of `docs/KNOWN_ISSUES.md`.
- **Next:** open defects 8 to 10 (dead code, the leftover touch import, the wrong sizes in
  `docs/rendering.md`); then each "read" defect needs a reproduction before its fix.

### FE-003 Rendering architecture

- **Exists:** HDR targets, MSAA, reversed-Z depth, bloom, ACES tone mapping, eye adaptation, lens flare,
  light shafts, depth of field and motion blur in cutscenes, render scale with sharpening, presets Low to
  Ultra with nine individual settings and *Custom*, optional Vulkan ray tracing.
- **Missing:** a software fallback (not planned: llvmpipe already serves, and a second renderer would
  double the drawing code); post-process anti-aliasing for machines that turn MSAA off; shadows from ships
  and stations without the ray tracer.
- **Do:** fix the draw order of rocks against transparents (defect 2); make ground rendering work without
  `clip_control` or say so at start-up (defect 5); an FXAA pass as an MSAA alternative, kept only if it
  measures cheaper.

### FE-004 Planetary graphics

- **Exists:** six procedural kinds (rocky, desert, oceanic, volcanic, frozen, gaseous) baked from the seed,
  with clouds and their shadows, rotation, a terminator, rings on some gas giants, and scattering
  atmospheres in six-axis flight. Each world has a name, radius, gravity, temperature, atmosphere, rotation
  and orbital period, deposits, hazards, habitability and a seed. The Solar System's bodies have their real
  features. All deterministic.
- **Done on this branch:** procedural ringed giants keep their rings in six-axis flight; in the galaxy view
  the planet shades its rings and the rings shade the planet; rings lie in the equator in both views
  (`sim/planet/rings.py`).
- **Also done:** eclipse shadows between any planet and its moons in six-axis flight
  (`sim.sol.system.shadow_casters`).
- **Also done:** night lights of outposts on solid worlds with a station in orbit, in both views (the lead
  developer's rule: lights only where there is a station to dock at).
- **Also done:** single scattering for atmospheres in the galaxy view (`shaders.ATMO_FS`), and every
  world's mass (`WorldReading.mass`, shown with the radius in the scan panel).
- **Missing:** a toxic kind and a dwarf kind of their own (toxic is an atmosphere today, dwarfs exist only
  in Sol). **This needs a decision first:** adding kinds to the generator changes which worlds existing
  seeds and saves contain.
- **Do:** in that order. Lunar Frontier content is not to be changed.

### FE-005 Stellar graphics

- **Exists:** classes M, K, G, F, A, B, O and white dwarfs, coloured by temperature, with animated
  granulation, spots, flares, corona, prominences, mass ejections, glow and a particle wind.
- **Missing:** procedural red giants and neutron stars (they exist only as real systems: Arcturus,
  Betelgeuse, the Vela Pulsar); inverse-square light in the galaxy view (it fades linearly to a floor).
- **Do:** add giants and neutron stars to the generator **without changing any existing system** (new
  classes may only appear where the seed's existing draws leave room, or saves would point at different
  stars); look at the oversized scanner streaks (defect 6).

### FE-006 Deep-space environments

- **Exists:** a baked HDR sky with layered stars, nebulae, dust lanes and distant galaxies; belts; rings;
  gas pockets; derelicts; five station kinds; rogue planets; the real sky in Sol.
- **Missing:** comets that behave (tails are randomly oriented, not away from the star, and there are none
  in Sol); a visible edge to charted space on the map; parallax in the near sky.
- **Do:** comet tails first (small and visible), then the map's uncharted regions.

### FE-007 Spacecraft simulation

- **Exists:** mass-dependent thrust, momentum, rotation, RCS, fuel, one energy pool, shields, hull, cargo
  by mass, seven upgrade tracks of four tiers, fitted modules, an autopilot with ten orders, a route
  planner, flight assist on or off, ten hold modes in six-axis flight, hover and autoland, a reserve tank,
  field repair and a tug.
- **Missing:** power distribution between engines, shields and weapons; a docking approach; a distress
  call; tunable assist strength; swept rock collision in six-axis flight (defect 4).
- **Do:** power distribution (three levels each, shown on the HUD, with defaults that leave today's
  balance unchanged); then docking alignment as an optional manual mode beside the current key press.

### FE-008 User interface

- **Exists:** title, pause, settings, both HUDs, 3D galaxy and system maps, inventory, journal, station
  with six tabs, notifications, UI scale from 0.75 to 1.5, any resolution.
- **Missing:** a ship-management screen away from stations; a loading screen where a load is long (fades
  cover the short ones); numeric heading in the six-axis HUD; a control for the refinery (defect 7).
- **Do:** small items first. A wholesale redesign is not planned: the interface is consistent and recent.

### FE-009 Procedural universe: complete for single player

- **Exists:** seeded hierarchy, pure sector generation, streaming with prefetch and an LRU, saves that
  store only the player's changes.
- **Missing:** travel to the other galaxies the generator can already build.
- **Do:** intergalactic travel only once there is a reason to go (FE-010, FE-012).

### FE-010 Exploration gameplay

- **Exists:** passive planet scans, deposits, discovery payouts with a research-station bonus, a
  telescope, milestones, sample missions.
- **Missing:** an active scan; anomalies as more than a journal line; derelicts, comets and signals you can
  act on outside quests; research as a system.
- **Do:** salvage at derelicts and a timed scan at anomalies, each paying through the existing journal.

### FE-011 Economy and mining: mostly complete

- **Exists:** per-station stock, regional price factors, drift, shortages and gluts, price impact of your
  own trades, three lasers, automated rigs, depots, equipment and upgrades to buy.
- **Also exists:** freighters and ore haulers that deliver to and load from a station's market while the
  player is there (`sim/traffic.py`).
- **Missing:** mining contracts as their own kind (they are supply orders).

### FE-012 Missions and NPC systems

- **Exists:** six mission kinds, a voiced story, eight side-quest kinds, Lunar Frontier contracts,
  civilisations with reputation that spreads; three hostile ship classes with cruise, approach, attack and
  flee behaviour.
- **Also exists:** traffic at stations (`sim/traffic.py`): freighters, shuttles, survey ships and ore
  haulers on timetables that follow from the seed and the clock, moving goods at markets the player has
  opened.
- **Missing:** ships met away from stations (convoys, explorers at worlds); traffic in six-axis flight;
  hailing, escorting or robbing a ship; deadlines and failure; markers for distant targets (defect 3).
- **Do:** fix the markers; then traffic between stations, generated from the seed and the clock so it needs
  no save data; then optional deadlines on new contracts only.

### FE-013 Audio

- **Exists:** synthesised effects and score, crossfades by place, panned effects, realistic or cinematic
  sound in vacuum, voices with ducking, and (new) separate ambience and interface volumes beside master,
  music and effects.
- **Missing:** distance attenuation as a shared helper (scenes pan and scale by hand); a docking sequence
  sound beyond the single cue.
- **Do:** low priority.

### FE-014 Save system: complete

- **Exists:** everything the directive lists: versioned format, atomic writes, backups, checksum,
  fallback to the backup, migrations, archived old formats.
- **Do:** nothing now. Any new saved state (power settings, traffic) must load from saves without it.

### FE-015 Performance

- **Exists:** see `docs/performance.md`: the frame is CPU-bound; instancing, impostors, baked skies,
  worker processes for terrain, banded interface upload.
- **Missing:** cached HUD text lines (the largest single CPU cost measured there).
- **Do:** that, measured before and after on the same driver.

### FE-016 Developer tools: started

- **Exists:** F3 overlay; `--debug`; the smoke test and benchmark; and (new) `--dev` with a frame-time
  graph, memory, pause and single step.
- **Missing:** an entity inspector, a view of the generator's output for a sector, shader compile
  diagnostics on screen (they go to the log).
- **Do:** the inspector, on the same flag.

### FE-017 Testing and release

- **Exists:** 76 test files covering saves, generation, flight, economy, missions, config and scenes;
  Windows and Debian packaging; CI for Windows.
- **Missing:** the GPU tests in any automatic run; a Linux CI job for this game (only the online game has
  one).
- **Do:** at the end; version and changelog entries are held until the lead developer decides the release.

## Rules kept throughout

- Existing saves and settings keep loading; tests use temporary data directories only.
- New generation never changes what an existing seed produces.
- No new dependency without a measured reason.
- Every change comes with a test, and with a real-GPU check where it draws.
