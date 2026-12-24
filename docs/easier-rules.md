# The easier rules (1.9.0)

At real scale a belt is a thin ring astronomical units across and a Vanecroft depot a speck in it, and the
travel rules written for the compressed game (line up before warping, leave the system before cruising, slow
down and shake off hostiles before jumping, climb out of planetfall before any drive, no saving on the move)
made every trip a chore. 1.9.0 finds the mining sites for the pilot and drops those gates. The rules are always
on; there is no setting.

## What changed

**Finding somewhere to mine** (`sim/mining_sites.py`):

* *Markers.* The galaxy's flight HUD (`ui/hud.py`) marks the nearest asteroid field and the nearest Vanecroft
  depot of the loaded systems in amber, on screen or as an arrow at the edge. A far belt (field and depot in
  one place) gets one marker; a depot already labelled in the scene (within 0.5 AU) gets only the edge arrow.
  The list is refreshed twice a second (`FlightScene.mining_sites`). The six-axis HUD (`ui/solhud.py`)
  colours the nearest field's label amber ("MINE: … / VANECROFT DEPOT") and points to it from the edge.
* *The mining-site key* (`mining_site`, **3**, rebindable). In the galaxy it sets the course to the nearest
  field or depot, then the next on each press (`galaxy_sites`: the loaded systems' sites by distance, then the
  depot of each charted belt system within 12 sectors). In six axes it targets the nearest field
  (`sol_sites`). The galaxy map's B uses the same search (`charted_belt_systems`).
* *Arrival.* A six-axis warp to a field swings round (a quadratic Bézier of directions, `WarpTrip.heading`)
  to drop out on its depot's side, about 6.3 km from it; the depot's docking reach is now 7 km, so 2 docks
  at once. In the galaxy, a warp to a station hands over to the autopilot's dock order.

**The drives:**

| Gate | Before | Since 1.9.0 |
| --- | --- | --- |
| Warp alignment (galaxy) | nose within 0.14 rad and 60 % of top speed towards it | the drive turns the ship (`warp.start`) |
| Hostiles | disrupted warp, cruise and jumps within 1.5 km | no effect on any drive |
| Cruise mass lock | refused inside a system's lock | engages; the departure system (`CruiseDrive.leaving`) locks nothing until the ship is clear of it |
| Jump speed | below 80 m/s | any speed |
| Planetfall | V, K, M only above 360 km | V, K, M and 3 leave for the galaxy's plane where the ship is and act there (`SolFlightScene.galaxy_drive`); planetfall then waits 6 s (`PLANETFALL_HOLD`) before it can begin again |
| Sol warp in air | "climb out of the atmosphere" | allowed |

Still refused: a disabled ship, a busy drive, no destination, not enough fuel or power, a landed ship or one
on foot (planetfall's keys), and warp range (20 km to 500 AU).

**Saving anywhere** (`SpaceWorld.save_blocker`, `sim/snapshot.py`, `SolSession.save_dict`). The snapshot
settles what is in motion without touching the live game:

* galaxy warp, spooling or under way: the ship at the drop-out point with the drop-out velocity
  (`warp.arrival`, which the drive itself now uses);
* cruise: where the ship is, at the engagement velocity plus the local frame's (as dropping out leaves it);
* Sol warp trip: at the drop-out point, in circular orbit (`_circular_velocity`, shared with `_drop_out`);
* interstellar voyage: at the destination's arrival point, facing its centre;
* charging drives and hostiles are not saved (story and side-quest waves already respawn on load).

Only a disabled ship can't be saved: the save would load straight into the rescue.

**Costs** (halved): warp 12.5 power and 0.25 + 0.3 fuel per decade of distance; jumps 2.5 + 2 per sector;
the story jump 2.5; cruise 0.025 + 0.15 β fuel a second; Sol's interstellar drive 20 power and
4 + 3·log₁₀(1 + d/ly) fuel; the intergalactic jump 20 fuel.

**Docking:** galaxy stations 150 m from the hull at up to 80 m/s (was 45 m, 40 m/s; the undock point, 40 m
out, is now well inside the reach); six-axis depots 7 km at up to 20 m/s (was 600 m, 6 m/s).

## Saves

The save format is unchanged and older saves load as before. Where a drive was moving, the snapshot writes
settled values (the arrival point) in the existing fields; nothing new is stored.

## Checklist

- [x] Mining sites: galaxy and six-axis searches, nearest first (`tests/test_easier_rules.py`)
- [x] Markers on both HUDs; key 3 in both flights, cycling; default binding without clashes
- [x] Six-axis field warp drops out within the depot's docking reach; galaxy station warp ends docked
- [x] Warp without lining up (sim and autopilot); no hostile gates; cruise from inside a system; jumps at speed
- [x] Planetfall: V/K/M/3 hand over to the galaxy and act; the 6 s hold
- [x] Save in warp, cruise and interstellar transit; loads at the arrival; disabled ship still refused
- [x] Halved costs; docking reach and speed
- [x] README, `docs/controls.md`, `docs/spacecraft-physics.md`, `docs/remaster.md`
- [ ] A play-through: belt to belt by the 3 key, galaxy and Sol, for feel and the new fuel numbers
