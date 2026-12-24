# Spacecraft physics

The game has two flight models.

- **The galaxy (planar).** This is the 1.4 model on the game plane, used for combat, AI, the autopilot and
  multiplayer. At real scale since the Lunar Frontier.
- **The Solar System and the other real systems (6DOF).** Six degrees of freedom, used in single player.

Both use SI units and real gravity, and neither has a speed limit.

## Six degrees of freedom (`sim/sol/flight.py`, `sim/sol/session.py`)

- **State.** Position and velocity in float64 metres from a floating origin; attitude as a unit quaternion;
  body rates (roll, pitch, yaw) in rad/s.
- **Rotation.** Euler's rigid-body equations with an inertia shape for the hull, integrated by a symplectic
  splitting. Torque-free spin keeps its angular momentum exactly and its energy without drift
  (`tests/test_sol.py::test_free_rotation_conserves_energy_and_momentum`).
- **Thrust.** The main engine, the reverse thrusters, and RCS translation on three axes, all scaled by the
  current mass (hull, fuel and cargo, from the planar ship's spec). RCS torque on three axes. The brake
  fires every thruster against the motion. Fuel use follows the burns' effort (RCS 0.6 of the main
  engine's rate per unit of effort).
- **Translation.** Velocity Verlet (leapfrog) in substeps of 1/400 of the reference orbit's timescale
  2π√(r³/GM), up to 240 per frame, never over 1/60 s at normal speed.
- **Gravity.** Point masses from every body, evaluated at Hermite-interpolated positions within the step
  (`sim/sol/system.py`). Near black holes it is the Paczyński–Wiita potential. Tides past 50 m/s² across
  the ship damage the hull.
- **Time warp.** 1×, 5×, 10×, 50×, 100×, 1,000×, 10,000× and 100,000×. Up to 10× the ship is fully
  simulated and can thrust. Above that it coasts on rails, and a burn drops the warp. Near the ground the
  warp is capped, and at a sphere-of-influence change it is slowed to 50×.
- **Flight assist** (Z). On, the computer holds the asked-for rates and points the ship for the hold mode
  (O):
  - stability;
  - hover;
  - prograde and retrograde;
  - normal and anti-normal;
  - radial out and in;
  - target and anti-target.

  Off, the flight is Newtonian.
- **Orbits.** The HUD shows the osculating orbit about the reference body (apoapsis, periapsis, period,
  inclination, eccentricity). The reference body is chosen by sphere of influence.
- **Atmospheres.**
  - Drag with a coefficient of 1.1.
  - Stagnation heating (Sutton–Graves, 3 m nose radius). Over 400 kW/m² it damages the hull.
  - Fuel scooping in gas giants.
  - Crushing deep in a giant.

## Landing (`sim/sol/landing.py`)

- **Gear.** Four legs with a 0.6 m stroke, stiffness 4×10⁵ N/m and overdamped struts, plus contact points
  on the hull. Friction is 0.7 on the pads and 0.45 on the hull. **U** deploys or stows the gear in 3.5 s.
- **Ratings.** The struts take 4 m/s and the hull 1 m/s. Above that, damage is 2.5 hull per m/s over the
  rating; scraping costs hull too. Past 65° of tilt the ship has tipped.
- **Coming to rest.** Below 0.12 m/s and 0.02 rad/s for a second, the ship is held in the body's rotating
  frame (also at time warp) until the engines lift it.
- **Instruments.**
  - Below 5 km: radar altitude, vertical and horizontal speed, slope, tilt and time to contact.
  - Callouts from 2,000 m down to 10 m.
  - Warnings, most urgent first: PULL UP, SINK RATE, GEAR UP, SLOPE, DRIFT, BANK ANGLE.
- **Hover hold.** Within 50 km of solid ground: levels the ship, holds a vertical speed of up to 4 m/s, and
  kills drift with the RCS.

## Faster than light (gameplay, outside the physics)

- **Warp (V)** crosses a planetary system, from inside an atmosphere too (since 1.9.0). The ship aligns,
  spools for 0.9 s, crosses, and drops into a circular orbit at a safe height; to an asteroid field it drops
  out on the side of the field's Vanecroft depot, within docking reach. Cost: 12.5 energy, and fuel by
  distance (halved in 1.9.0).
- **The interstellar drive (K, from the star chart)** charges for 6 s. It works in any gravity well (since
  1.8.2) and needs 20 energy. The trip takes 8 + 3·log₁₀(1 + d/ly) seconds; fuel is 4 + 3·log₁₀(1 + d/ly). The ship arrives
  where gravity is low enough to leave again.
- **The intergalactic jump (K, to and from the galaxy)** works in any gravity well (since 1.8.2). It needs
  an 8 s charge and 20 fuel.

The HUD says when a trip is outside the physics. Physical properties never change to make travel faster.

## Precision

- Galaxy positions are integer cells of 2^40 m plus a float offset (`sim/frames.py`). The simulation runs in
  metres from a floating origin that moves in exact steps.
- In the real systems the origin rebases past 10¹³ m, in multiples of 2^24 m (`REBASE_DISTANCE`,
  `REBASE_STEP`), so double precision is never asked to hold more than about 10¹³ m. That keeps
  millimetres at Neptune's distance.
- Rendering subtracts the camera in float64 before converting to float32.

## The planar model (`sim/ship.py`, `sim/physics.py`)

- Newtonian flight on the game plane: force over mass, RCS angular acceleration, inverse-square gravity with
  real GM, and swept-circle collisions.
- Flight assist relative to the local frame (the station or body whose sphere of influence the ship is in).
  Near a planet or moon it keeps the ship's orbit (since 1.5.1's follow-up): it damps only radial drift and
  holds only against the gravity the ship's speed round the body (v²/r) doesn't balance, so at orbital
  speed the orbit is circularised and left alone. Below 50 m/s round the body it station-keeps as near a
  station, blending to orbit keeping by 300 m/s (`ORBIT_KEEP_FROM`, `ORBIT_KEEP_FULL`).
- Choosing the frame (`gravity.local_frame`, since the fix after 1.6.0): a station reaches 1000 km
  (`STATION_REACH`), a planet or moon 6 radii (at least 5 km). Of the frames in reach the ship works in the
  one it moves with (the lowest relative speed), changing only for one clearly slower (under 0.7 times the
  speed and at least 30 m/s less). A change during flight fades in over 3 s (`world.FRAME_BLEND`,
  smoothstep), with orbit keeping off until it settles. A ship that was moved (warp, cruise, jump, tow, load)
  drops straight into its new frame. Before, the station's frame ended 5 km out: a full burn crossed that in
  15 s, and the speed jumped from 0.85 to 7.1 km/s (the planet's frame). Thrust then barely changed the
  reading and the dust and camera froze, so the ship looked locked.
- The space dust (`gfx/space.py`, `dust_look`) is what shows the ship's motion in open space. It stays at every
  speed relative to the frame. Below about 500 m/s its tails are 0.05 s of travel (at most 25 m); faster, they
  are one frame's travel (at most 160 m), so they join up from frame to frame. It dims to 40 % by 3 km/s.
  Until the fix after 1.6.1 it faded out completely by 1.5 km/s, and the screen looked frozen at speed.
- The cruise drive with relativistic aberration and Doppler shift, mass-locked near systems.
