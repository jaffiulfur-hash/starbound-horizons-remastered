# Asteroid belts in six-axis space (SHR-020)

Status: released in 1.7.0 (asked for on 2026-12-23, after 1.6.2). The user asked for asteroid belts in the six-axis ("deep space")
systems: both Sol and the other real systems, and the galaxy's systems flown in six axes. They chose real
belts at their real emptiness, plus denser fields to see and mine up close.

## What is there

| Place | What | Where in the code |
| --- | --- | --- |
| Sol | **Main belt** 2.06-3.30 AU: about 1.2 million bodies over 1 km, Kirkwood gaps at 2.50, 2.82, 2.96, 3.28 AU | `sim/sol/belts.py` `MAIN_BELT` |
| Sol | **Ceres** (dwarf planet), **Vesta**, **Pallas**, **Hygiea** | `sim/sol/bodies.py` `ASTEROIDS` |
| Sol | Eight **asteroid fields** on the orbits of the Flora, Vesta, Nysa-Polana, Eunomia, Koronis, Eos, Themis and Hygiea families | `sim/sol/bodies.py` `FIELDS` |
| ε Eridani | **Inner belt** 2.4-3.0 AU and **outer ring** 60-78 AU, with a field in each | `belts.py` `EPS_INNER`, `EPS_OUTER`; `sim/sol/systems.py` |

### The populations

The populations are built the way the Kuiper belt is (`sim/sol/outer.py`): deterministic cells of a ring,
made around the ship, with the measured numbers. The HUD shows the census: the population, how many bodies
over the smallest size are within its counting radius, and the nearest one.

- **Main belt sizes:** a broken power law, N(>D) ∝ D^-2.1 from 1 to 10 km and D^-1.6 above. That gives
  about 9,500 bodies over 10 km and 240 over 100 km (Tedesco & Desert 2002; Bottke et al. 2005).
- **Main belt orbits:** inclinations scatter by about 9°. Bodies over 2 km are generated, about 280,000 in
  all. The nearest one is usually around a million kilometres away, so the belt is as empty to the eye as the
  real one.
- **ε Eridani's belts:** the outer ring's place is from ALMA (Booth et al. 2017) and the warm inner belt's
  from Backman et al. (2009). Their numbers are not measured. The outer ring is given the Kuiper belt's
  numbers and the inner belt a tenth of the main belt's. The fields' facts say this.

### The four largest asteroids

Ordinary Sol bodies: you can target them, warp to them, orbit them and land on their ellipsoid, as on Mars
or Pluto (only the Moon and galaxy worlds have generated terrain).

- **Orbits:** rounded osculating elements and times of perihelion from the JPL Small-Body Database. Ceres
  2022 Dec 7, Vesta 2021 Dec 26, Pallas 2023 Mar 7, Hygiea 2022 Jul 15. They are turned into J2000 mean
  elements as for the TNOs, so positions are good to a few degrees.
- **Sizes and masses:** Ceres and Vesta from Dawn, Pallas from Marsset et al. 2020, Hygiea from Vernazza
  et al. 2020.
- **Poles:** Ceres's and Vesta's are from the IAU 2015 report; Pallas's and Hygiea's are drawn at the
  ecliptic pole.

### The fields

A real belt has nothing to mine within a ship's reach. The fields are the game's concession.

- **Contents:** each is a clump of 260 rocks, 4-120 m in radius (N(>r) ∝ r^-1.7), within 6 km of a centre.
  The rocks are denser towards the middle, flattened along the orbit, and at least 25 m apart.
- **Orbits:** each centre is on the proper a, e and i of a real collisional family (Nesvorný et al. 2015).
  Its node, perihelion and phase come from its name.
- **Movement:** the rocks keep still relative to the centre and tumble in place. Their mutual pull and drift
  over a visit are far below anything a pilot would notice.
- **Persistence:** the rocks are built from the field's id, so every visit finds the same ones. Rocks mined
  out stay gone: they are kept in `world.mining`, the planar game's mining state, which is saved.
- **As a place:** a field is a body of kind `asteroid field`. It has no mass, no surface and no
  atmosphere, and is never drawn as a sphere. It is a place you can target, warp to (the drive drops out
  15 km from the centre) and find on the map. It never becomes the reference body or the body the altitude
  is measured from.

### Flying in a field

- **Collisions:** within 24 km of a field's centre its rocks are simulated every substep. The ship is kept
  out of them and bounces off (restitution 0.3; the rocks are far heavier). A strike over 3 m/s does
  (speed - 3) × 2.5 damage, the shield first, as a hard touchdown does.
- **Mining laser:** the planar game's laser, with its range, rate, heat and overheating, the hold and the
  rocks' make-up (`sim.mining.composition_for`, by the field's temperature). It fires from the chin turret
  along the nose, hits the first rock in reach, and puts the ore in the hold.
  - Ore is reckoned on at most a 30 m radius, so a big rock is a hold or two, not hundreds.
  - A mined-out rock is gone. Unlike the planar game it leaves no fragments: they would need
    three-dimensional drift of their own.
  - The laser doesn't fire at time warp.
- **The key:** a new rebindable action, *Six-axis flight: mining laser*, on **1** and **Right Ctrl**. The
  planar mining keys, Space and F, are RCS up and the camera in six axes.
- **HUD:** the field you're in or near and its rocks left; the rock under the beam (its class, size and
  units left); and the laser's heat. The key hint bar shows LASER near a field.

## The galaxy's systems in six axes (planetfall)

Planetfall's six-axis flight covers only 360 km around one planet. Above that the game returns to the
galaxy's plane, which is where the galaxy's belts already are: rock fields of 40 rocks you can mine
(`sim/universe/starsystem.py`). A belt lies between planets' orbits, millions of kilometres from any of
them, so no planetfall session reaches one. The galaxy's belts were therefore not copied into the six-axis
view. Doing so would mean extending planetfall beyond a planet's neighbourhood: a larger change, not done
here.

## Tests and checks

- `tests/test_asteroid_belts.py` (11 tests):
  - the belt numbers and Kirkwood gaps; the census;
  - the four asteroids' orbits; ε Eridani's belts and fields;
  - fields are places, not bodies; their rocks are deterministic and never overlap;
  - a warp from Earth to a field; bouncing off a rock and the strike's damage;
  - mining a rock out, and it staying gone after a load;
  - the laser's heat and time warp; the key binding.
- Smoke stages: `sol_field` (beside the Koronis field's biggest rock with the laser cutting) and `sol_vesta`.

## Not done / open

- [ ] A hand play-through: warp to a field, mine, land on Ceres.
- [ ] Generated terrain for Ceres and Vesta (they are ellipsoids, like the other Sol bodies besides the Moon).
- [ ] Fragments from mined-out rocks in six axes.
- [ ] Belts in planetfall's six-axis galaxy systems (see above).
