# Planetary exploration

The Moon can be flown down to, landed on and walked on, with no loading screen from orbit to the ground.
The galaxy's worlds keep the tile-map surfaces of 1.4, reached through the landing cutscene. Every other
solid body in Sol is a smooth ellipsoid with shaded detail.

## The Moon's terrain (`sim/sol/terrain.py`)

The terrain is procedural, generated in code, and deterministic: the same everywhere on every machine
(`tests/test_lunar.py::test_terrain_is_deterministic`). It uses no imagery. It combines:

- relief from a fractal spectrum;
- maria with flooded, smoother ground;
- named basins and fresh rayed craters;
- procedural craters from 0.4 m to 50 km across. Their depth and rim height follow Pike (1980). Craters
  above 15 km have flat floors and central peaks, and ejecta blankets and wear come with age
  (`test_crater_shapes_follow_pike`);
- albedo from maria, highlands and fresh ejecta;
- boulders scattered by freshness. Rocks over 25 cm block a walker.

**Structure.** A cube sphere of 6 faces. Each face is a quadtree down to level 16, in chunks of 64 × 64
quads, with 0.65 m between vertices at the finest level.

**Seamless edges.** Coarse features are evaluated on an aligned sparse grid and interpolated. Neighbouring
chunks and faces therefore meet exactly on their shared edges (`test_neighbouring_chunks_share_their_edge`,
`test_faces_meet_without_a_seam`), and skirts hide the cracks between levels.

**Physics.** Collision and walking read local height patches (`HeightCache`). These match the exact ground
(`test_height_cache_matches_the_exact_ground`).

## Streaming (`gfx/lunar.py`, `sim/sol/terrain_jobs.py`)

**Choosing chunks.** Chunks are chosen by their projected vertex spacing, scaled by **Terrain detail**.
Nodes below the horizon are culled.

**Building them.** A pool of worker processes builds chunks at a lower priority. The workers exit if the
game dies.

**Uploading.** Up to 6 chunks are uploaded per frame. The least recently used are evicted past a cap that
follows **View distance**: 600, 900, 1,200 or 2,000 chunks.

**Handover from orbit.**
- The terrain takes over from the orbital impostor when the Moon is 80 pixels across.
- Until the chunks near the eye are built, the impostor is drawn lowered beneath them, so there is never a
  hole and never a loading screen.
- Nothing else changes along the way (SHR-010). The floating origin follows the ship, the far plane is
  infinite, and the same lighting lights both.

**Lighting.**
- The surface is lit by a Lommel–Seeliger and Lambert mix with the opposition surge.
- Earthshine follows the Earth's phase.
- Up to 4 spot lamps light the ground: the ship's two landing lights and the helmet lamp.
- Sun shadows come in 1 to 3 cascades, set by **Shadow resolution**. They are cast by the terrain, the ship,
  its gear and the astronaut.
- Night is computed against the real ground below the ship, so it is right inside craters too.

## Landing

See `docs/spacecraft-physics.md` for:
- the gear and its ratings;
- the instruments;
- the warnings;
- the hover hold.

The first landing on each body goes in the journal.

**Dust** (`gfx/dust.py`). There is no air, so every grain flies a clean ballistic arc and falls back; there
are no clouds and no drifting haze (`test_dust_flies_ballistic_arcs`).
- The plume blasts a thin, fast sheet of grains outward below 45 m, as in the Apollo descent films.
- Boots, hops and touchdowns kick up their own sprays.
- **Volumetric effects** sets how many grains are raised and the cap: 2,000 / 4,000 / 6,000 / 9,000.

## The spacewalk (`sim/sol/eva.py`, `gfx/astronaut.py`)

**Going out and back.** **Y** goes outside once the ship has landed. At the ladder, **Y** or **E** boards
(within 4 m of the hatch, standing on the ground).

**Moving.**
- Walking is 1 m/s, loping (**Shift**) about 2.2 m/s in low hops, and a jump (**Space**) rises 0.5 m in
  the Moon's 1.62 m/s².
- Boot grip limits acceleration, slopes over 32° can't be climbed, and the ship's hull is in the way.

**The suit.**
- Oxygen lasts 30 minutes and the battery 40 (the lamp uses more).
- Warnings come at 25% and 10% and are not repeated after a load.
- When the oxygen runs out, an emergency recall brings the walker back, and the samples are lost.

**Samples.**
- **E** takes a sample at least 12 m from the last one.
- The rock is named by its geology: mare basalt gives titanium, the highlands give silicates, and a quarter
  of mare sites give helium-3.
- Samples go into the hold and the journal on boarding.

**Footprints.** Boot prints are decals. Up to 800 are kept and saved.

**Cameras.**
- The third-person suit camera turns with a right-drag and zooms with the wheel.
- **F** switches to the helmet view.
- The HUD shows the ship's marker, its distance and its bearing.

**Sound** (SHR-019). On an airless world the walker hears only the suit:
- the fan;
- the breathing, heavier after exertion;
- footsteps carried through the boots;
- the suit's warnings;
- the radio.

## Other worlds

- **The galaxy's worlds** keep the 1.4 tile-map surfaces behind the landing cutscene: biomes, weather,
  walking and running by Froude number, and samples. Their footsteps are suit footsteps on worlds with
  under 1% of an atmosphere of pressure, and crunch in air.
- **Every other solid body in Sol** can be landed on but not walked on: Mercury, Venus, the Earth, Mars,
  Pluto and the trans-Neptunian objects. Their surface is the smooth ellipsoid (see the blockers in
  `docs/lunar-frontier.md`). The giants' moons are not modelled; the giants themselves have no surface,
  and their atmospheres crush a ship that sinks too deep.
