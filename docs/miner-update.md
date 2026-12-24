# The miner update: Vanecroft Mining Company (SHR-021)

Status: released in 1.8.0 (2026-12-24). The user asked for three things:

- asteroid belts visible on the map (M), so they are easy to find and set as a destination or warp to;
- structural asteroid-mining buildings;
- an asteroid mining company.

Their choices were:

- **both kinds of building:** company depots to dock at, and rigs of the player's own;
- **both maps:** the galaxy map and the six-axis Sol / ε Eridani map;
- **a company name of my choosing.**

## The company

**Vanecroft Mining Company** (short: Vanecroft) is original and fictional. Its livery is amber on charcoal
and its motto is "We cut the sky down to size." Its constants live in `content/company.py`.

## Depots

A depot is a station of its own kind, `mining_depot`, built onto an asteroid.

| Where | Placement | Code |
| --- | --- | --- |
| Every galaxy system with a belt | One depot, 7.2 km ahead of belt field I on its orbit | `starsystem._add_depots` |
| Sol and ε Eridani | One beside each asteroid field, 8.5 km from the field's centre, clear of its rocks | `sol/belts.depot_for` |

Depot names come from the field ("Koronis Claimhouse", "Ceitriarr Deepcut"). Docking works as at any other
station: in the galaxy with E, and in six-axis space with **2 / Return** (*Dock at a depot*). In six-axis
space you need to be within 600 m of the depot and under 6 m/s relative to it.

The depot screen has five tabs:

1. **Services:** refuel, repair, oxygen and energy, at 4 / 4 / 1.2 / 0.5 credits.
2. **Ore market:** the depot pays **20% over its market's price** for ore and ice (`DEPOT_ORE_PREMIUM`).
   Bulk sales get the premium too. Even with the premium, the depot always pays less than it charges
   (0.80 × 1.20 = 0.96, against a 1.15 sell margin), so buying and selling back can't make money.
3. **Mining gear:** mining lasers Mk I and II, the deep-core laser, heat sinks and cargo pods.
4. **Rigs:** buy a packed rig, or sell one back at the used-equipment rate. Also lists your rigs, their
   state and the ore waiting at each.
5. **Ore contracts:** supply missions that deliver a resource to the depot.

Depots are not *civil* stations (`SystemContents.civil_stations`). The start, side quests, the story, mission
targets and the "nearest station" helpers never pick one, so the 1.7.x campaign and saves are unchanged.
Systems with belts do gain one station on the map.

## Rigs

A rig is a packed item (category `kit`, 4 t) bought from a depot for **2,400 CR**, adjusted by your
standing.

- **Anchoring:** fly within 2 km (600 m before 1.9.1) of a belt-field rock at least 6 m in radius and press
  **E** (galaxy) or **2** (six-axis). The HUD offers it. With a rig in the hold, the HUD marks the nearest free
  rock (**RIG: ANCHOR HERE**: `SpaceWorld.nearest_rig_rock`, the six-axis field's live rocks) and the galaxy's
  3 key flies the autopilot there.
- **Cutting:** the rig cuts **36 units an hour** of game time into a 160-unit hopper. On hold it stops when the
  hopper is full. Time that passes while the rig is stopped doesn't bank up.
- **The scheduler (1.9.1, `RigLog.update`):** each rig's `schedule` is `sell` (the default, old saves' rigs
  too) or `hold`. On `sell` the company's hauler calls every `HAUL_INTERVAL` (one game hour), takes the hopper
  less the royalty and sells it to the field's depot at the depot's own price (`depot_visit`, `haul`: the
  depot's market takes the ore into stock, so prices respond), paying the pilot; ore the depot doesn't buy
  stays for pickup. A long jump in time is worked out haul by haul (up to 400 days). The flight scenes run the
  scheduler every 5 s and announce sales (`RigsSold`) and moves (`RigMoved`). The depot's Rigs tab switches the
  schedule (Enter) and shows each rig's earnings. About 220 CR a game hour a rig on the first two galaxies
  tried.
- **The tug:** when a rig's rock is spent, it is re-anchored on the next free rock of its field, nearest the
  spent one (`next_rock`; works without the sector loaded). When none is left the rig reports the field worked
  out once and waits to be packed up.
- **Rock size:** a rig digs the whole rock, 20× the ore the laser can skim from its surface (`RIG_DEPTH`).
- **Clock:** production is lazy (`sim/rigs.py` `produce`) and runs on `world.elapsed`. That clock advances
  in Sol and in time warp too.
- **Collecting:** come back and press the same key beside the rig. Ore goes into the hold, less the company's
  **royalty: 10% of the units**, split across the resources by largest remainder.
- **Spent rocks:** a rock cut out counts as destroyed, like one the laser finishes. Collecting from a rig whose
  field is worked out packs the rig back into the hold, ready for another field.
- **Claim limit:** 5 rigs at once, and one rig per rock.
- **Shared ore:** a rig and the laser cut from the same tally (`MiningState.mined`). You can laser a rigged
  rock, but that ends the rig's work.

Rigs are saved under `"rigs"` in the world snapshot. Saves from before the update load with no rigs.

## The maps

- **Galaxy map (M):**
  - Belts are drawn as bright umber/amber rings with sand rocks.
  - Every field is a selectable ring and the depot is labelled.
  - At the wider zooms, belt systems wear an amber ring.
  - **B** opens the next nearest charted belt system with its depot picked. Enter then sets the course, or
    you can add a waypoint.
  - Fields are waypoints (`kind "field"`) and autopilot targets. Warping to one drops you out moving with it.
- **Six-axis map (M):**
  - The main belt (and ε Eridani's two belts) is drawn as an amber band, and fields are amber rings.
  - The panel names each field's depot and how many of your rigs are there.
  - **B** picks the next field. V warps there.

## Rendering

- **Depot model:** `gfx/meshes.mining_depot()`, a rock with a lattice headframe, ore silos, a conveyor
  and chute, a solar wing, and amber beacons.
- **Rig model:** `mining_rig()`, a tripod, drill and hopper standing on the rock's surface.
- **Where they're drawn:** both appear in the galaxy (`gfx/space.py`) and in six-axis fields
  (`gfx/solar.py` `_draw_company`).

## Checklist

- [x] Fields and depots generated in every belt system, deterministic; depots kept out of the civil pickers
- [x] Depot trade: ore premium, gear, services, ore contracts, rigs tab
- [x] Rigs: buy, sell back, anchor, produce over time, hopper cap, royalty, spent rocks packed back, claim limit
- [x] Saves: rigs round-trip; old saves load
- [x] Galaxy map: belts, fields and depots drawn and selectable; B to the next mining site; field waypoints
- [x] Six-axis map: belt bands, field markers, depot in the panel, B to the next field
- [x] Six-axis docking at depots (2 / Return), collision with the depot, undock beside it
- [x] HUD hints for docking, anchoring and collecting in both kinds of flight
- [x] Tests: `tests/test_miner_update.py`; smoke stages `depot`, `depot_station`, `navmap_belt`, `sol_depot`
- [x] Rig scheduler (1.9.1): auto-sell hauls, hold, the tug, worked-out fields, saves, Sol rigs, the depot's
  schedule switch, the anchor marker and the 3 key with a rig aboard (`tests/test_rig_scheduler.py`)
- [ ] A play-through by the user (prices and rig numbers are first guesses, easy to tune in `content/company.py`)
