# Scientific accuracy

What is simulated from physics, what is approximated and how, and what is gameplay. Each claim that can be
checked is checked by a test, named in brackets (files under `tests/`).

## Simulated

**Ephemeris and time**
- **The planets and Pluto** come from the JPL J2000 mean elements and rates (Standish; valid 1800–2050, and
  the clock is clamped to that window), with Kepler's equation solved by Newton's method. Checked against
  the J2000 Earth, the 2024–2025 eclipses and the 2025 Mars opposition (`test_sol.py`).
- **The Moon** comes from the Meeus chapter 47 series, main terms, precessed to J2000 (`test_sol.py`, Meeus
  example 47.a).
- **Rotation** follows the IAU WGCCRE pole and prime-meridian models. The Moon is tidally locked, with
  libration.
- **Velocities** are the exact time derivatives of the positions
  (`test_lunar.py::test_body_velocities_are_the_derivatives_of_their_positions`).
- **The clock** is TT seconds since J2000, starting at the real date.

**Gravity and motion**
- **Gravity** is point masses with the bodies' published GM. A walker on the Moon feels 1.625 m/s², a
  sixth of the Earth's (`test_physics_checks.py`).
- **Orbits** coast with constant angular momentum apart from the other bodies' tides
  (`test_physics_checks.py::test_a_coasting_orbit_keeps_its_angular_momentum`). A low Earth orbit at 1000×
  keeps its apsides to 50 m over a revolution (`test_sol.py`).
- **Rigid-body rotation** is Euler's equations, integrated symplectically, and conserves angular momentum
  and energy (`test_sol.py::test_free_rotation_conserves_energy_and_momentum`).
- **Hyperbolic flybys** come out of the same integrator. The Earth bends a 4 km/s flyby aimed 30,000 km
  off its centre by more than 45° (`test_route.py`).
- **Near compact objects**, gravity is the Paczyński–Wiita potential, tides are computed across the ship's
  length, and the gravitational clock rate is shown.

**Light and the sky**
- **Light:** inverse-square illumination, eclipses as the overlap of the true discs (umbra, penumbra and
  annular; `test_physics_checks.py::test_eclipse_geometry_uses_the_true_discs`), and Rayleigh and Mie
  single scattering with the Chapman function in atmospheres.
- **Apparent sizes:** the Sun and Moon are about half a degree across from the Earth, the Sun 32.5′ near
  perihelion, scaling with distance (`test_physics_checks.py`).
- **Photometry:** magnitudes, flux, distance modulus, surface brightness, B−V to temperature (Ballesteros
  2012), and extinction along the line of sight (`test_astro.py`, `test_interstellar.py`).
- **Star positions:** HYG J2000 positions. They are re-projected with parallax from other systems, and
  binaries follow their published visual orbits (Sirius B 11.2″ at 68° in 2020.0; `test_interstellar.py`).
- **The Milky Way:** a line-of-sight integration with dust and reddening, calibrated
  (`docs/astronomical-realism.md`).

**Black holes and the heliosphere**
- **Black holes:** light rays are integrated per pixel through the Schwarzschild orbit equation
  u″ = −u + 1.5u². The shadow, the photon ring and the lensed images come out of that integration.
- **Cygnus X-1's disk:** a Shakura–Sunyaev temperature profile (peak 4.6 million K), Planck colour at the
  shifted temperature, Doppler beaming and gravitational redshift.
- **The heliosphere:** the termination shock at 90 AU and the heliopause at 114 AU towards the nose, which
  fits Voyager 1's crossings (`test_interstellar.py`).

**The Moon's surface and the spacewalk**
- **Terrain:** craters with Pike's (1980) depth and rim laws (`test_lunar.py::test_crater_shapes_follow_pike`).
- **Dust:** ballistic flight in vacuum (`test_lunar.py::test_dust_flies_ballistic_arcs`).
- **Spacewalk:** a jump of about 0.5 m in a sixth of a gee
  (`test_lunar.py::test_a_jump_in_a_sixth_of_a_gee`).

**Sound in vacuum**
- Nothing outside the ship is heard. Sounds reach the pilot through the hull, the suit, the boots or the
  radio (`test_settings_audio.py`).

## Approximated (and how)

**Simplified models**
- **Gravity has no J2 term**, so low orbits do not precess.
- **The Moon's orbit** uses the main terms of the series, which puts it tens of kilometres from the full
  theory.
- **The heliosphere is axisymmetric.** Voyager 2's crossings come out a little too far (about 13 and 8 AU).
- **Black holes are Schwarzschild.** Cygnus X-1 spins near-maximally but is drawn non-rotating; the HUD
  says so.
- **Lensing bends only what is already in the frame or the sky cube.** Far from the hole the first-order
  deflection is used. The disk's weak-field edge can show faint stair steps.
- **Winds and plasma around other stars** use the Sun's profile, scaled.

**Brightness**
- **Two brightness ratios are compressed**: the dark sky against sunlight, and the naked-eye limit; see
  `docs/astronomical-realism.md`.
- **Accretion disks are drawn at gain × (L / 380)^⅓**, which keeps the gradient and the beaming visible.
- **Long exposures** do not saturate stars and show nothing fainter than the catalogue and the generated
  field.

**Procedural content**
- **Procedural, not imaged:** the Moon's terrain and albedo (its near side is not the real near side), the
  Earth's continents (the game's own map), the deep-sky objects' shapes (their positions, sizes, orientations
  and surface brightness are real), and the fainter stars.

**The ship and other worlds**
- **Ship consumables** (cabin oxygen, power, fuel) follow the game's survival rules, tuned for minutes: in
  the galaxy a full cabin tank lasts 15 minutes. In the Solar System, where flights run on the real clock,
  the ship has closed-loop life support: like the ISS's, it recovers about 98% of what the crew breathes
  (scrubbing and reducing carbon dioxide, recovering water and splitting it into oxygen), so a tank lasts
  about 12.5 hours while there is power. The amounts and power draw are game balance, not life-support
  engineering.
- **Only the Moon has walkable terrain.** The other solid bodies are smooth ellipsoids with shaded detail.

## Gameplay, outside the physics

These features never alter a physical property, and the HUD labels them:

- **Faster-than-light travel:** warp, the interstellar drive and the intergalactic jump.
- **Time warp:** it changes the clock, not the physics. Above 10× the ship is on rails.
- **The planar galaxy** (combat, missions, multiplayer). It runs at real scale with real gravity, but in
  two dimensions.
