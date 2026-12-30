# Performance

## Target and result (SHR-021)

**Target:** 60 fps at 1920 × 1080, quality High, on an Intel Core i5-13450HX with an NVIDIA GeForce RTX
4060 Laptop GPU, on Debian.

**Result: met on every benchmark route.** The slowest route averages 130.6 fps. The worst 99th-percentile
frame at High is 13.3 ms (75 fps). These are real measurements, listed below.

## How it was measured

```sh
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia \
  .venv/bin/python -m starbound_remastered.smoke --bench 20 --route ROUTE --size 1920x1080 \
  --display '{"quality": "high"}' --out .bench
```

- **The test machine.** The development laptop on 2026-12-23: i5-13450HX, RTX 4060 Laptop GPU (driver
  620.70.10, PRIME offload), Debian 13, Python 3.13.5.
- **Conditions.** Vsync off, 20 seconds of scripted flight per route or leg. Power and thermal state were
  not controlled; repeated runs differ by a few percent.
- **What is reported.** Frame times come from the CPU clock. The GPU time per frame comes from timer
  queries.
- **The routes.**
  - `galaxy`: flight with mining and turns.
  - `sol`: low Earth orbit, low over the Moon, Saturn, with turns and burns.
  - `moon`: three legs, in a 40 km orbit, landed, and on foot.
  - `deep`: three legs, by the Cygnus X-1 disk (lensing over the whole screen), close to Gaia BH1 (strong
    field), and the telescope on M42.

## Results at 1080p High

| Route / leg | Mean fps | Median ms | p95 ms | p99 ms | GPU ms (median) |
| --- | --- | --- | --- | --- | --- |
| Galaxy | 181.5 | 5.47 | 6.62 | 7.03 | 1.94 |
| Sol | 233.7 | 3.68 | 7.01 | 8.24 | 1.59 |
| Moon: orbit at 40 km | 198.0 | 5.03 | 6.09 | 6.54 | 1.76 |
| Moon: landed | 135.9 | 7.28 | 8.87 | 9.63 | 2.78 |
| Moon: on foot | 130.6 | 7.51 | 9.13 | 9.69 | 3.29 |
| Deep: Cygnus X-1 disk | 249.0 | 3.69 | 5.00 | 13.26 | 2.98 |
| Deep: Gaia BH1, strong field | 253.8 | 3.80 | 4.95 | 5.91 | 3.01 |
| Deep: telescope on M42 | 275.6 | 3.10 | 5.38 | 5.86 | 1.30 |
| Planetfall: in the air, 8 km (1.6.0) | 159.9 | 5.93 | 7.46 | 14.15 | 2.91 |
| Planetfall: landed (1.6.0) | 120.8 | 8.21 | 9.58 | 10.43 | 3.57 |
| Planetfall: on foot (1.6.0) | 107.7 | 8.64 | 10.98 | 23.55 | 3.47 |

The planetfall rows (`--route planetfall`, 30 s, measured 2026-12-23 after 1.5.2, see `docs/planetfall.md`)
are a galaxy world flown down to in six axes. Its on-foot p99 is a new terrain shape tile or feature lookup
landing in one frame. The Moon route measured in the same session: 193 / 129 / 130 fps.

The deep route was measured before the deep-sky geometry cache (below), so its numbers are conservative.
The 13.26 ms p99 by Cygnus X-1 is the lensing pass's ray integration over the whole screen when the disk
fills it. Its median stays at 3.7 ms.

**Other settings on the Moon route** (measured before the deep-sky cache, so about 0.3 ms slower than the
High rows above):

| Moon leg | High, full HDR | High, compact HDR | Ultra |
| --- | --- | --- | --- |
| Orbit at 40 km | 184.8 fps | 183.2 fps | 143.6 fps (p99 16.8 ms) |
| Landed | 128.1 fps | 126.0 fps | 115.1 fps (p99 12.4 ms) |
| On foot | 126.6 fps | 123.9 fps | 103.8 fps (p99 12.3 ms, GPU 4.4 ms) |

Compact HDR buffers make no measurable difference here, because the frame is CPU-bound (the GPU works for
1.3–3.3 ms of a 3–8 ms frame). They are meant for GPUs short of memory bandwidth. Ultra holds 60 fps on
average everywhere; its worst p99 is 16.8 ms in orbit (59 fps), while chunks stream in at its finer
terrain split.

## Where the time goes

The frame is limited by the CPU (Python), not the GPU. From a profile of the Sol route:

| Cost per frame | What |
| --- | --- |
| About 2.2 ms | The Sol HUD, mostly text drawing |
| About 4.3 ms, during 534 frames | Uploading the HD texture pack's ground layers: a one-time load, about 2.3 s in all, spread over frames by the bake budget |
| About 0.8 ms | The interface upload |
| About 0.9 ms | The 6DOF step and the ephemeris |
| About 0.4 ms | The Moon's chunk selection, when near it |

## Techniques used

**Rendering**
- **Reversed-Z float depth with an infinite far plane.** One depth buffer for everything from the cockpit
  to the stars, with no second pass for distant bodies.
- **Ray-traced impostors** for planets and moons: one screen-space quad per body, scissored to its strip,
  instead of meshes.
- **Instanced rendering** for stars, dust, particles and terrain chunks. Stars are sorted brightest first,
  so every level of detail is a prefix of the same list.
- **Baked skies.** The Milky Way is baked into an HDR cube map, one face per frame into a back buffer.
  Skies of game galaxies are built on a worker thread.
- **Post effects at the 3D resolution**, lens effects at a quarter of it, and contrast-adaptive sharpening
  when the 3D resolution is below the screen's.
- **The interface** is uploaded in 16-row bands, only where something was drawn.

**Streaming and caching**
- **Terrain streaming off the main thread.** Chunks are built in worker processes at lower priority.
  Uploads are capped at 6 per frame, the least recently used are evicted past a cap, and nodes below the
  horizon are culled.
- **numpy for bulk work:** dust (up to 9,000 grains), space-dust streaks, the terrain's height patches and
  the sky's populations.
- **Caching across frames.** The flare schedule per 30 s bucket, the Earth map per quality, each deep-sky
  object's brightness normalisation (measured once on the GPU), and their geometry (redone only when the
  observer moves 10⁻⁵ pc).
- **Physics substeps sized to the orbit** (1/400 of its timescale, at most 240 a frame). At high time warp
  the ship coasts on rails.

**Settings for slower machines**
- Each expensive feature has its own level (Settings → Graphics detail), so one costly feature can be
  lowered without lowering everything.
- **GPU timing on screen:** F3 shows the GPU time per frame, to tell a slow GPU from a slow CPU.

## Fixed in Phase 6

**The deep-sky objects** (Phase 5) worked out their sky geometry with numpy every frame: about 1.3 ms of
CPU per frame wherever they were drawn. Their geometry is now cached, and redone only when the observer
moves by 10⁻⁵ pc (2 AU). That is under 0.02″ of parallax for the nearest object, so nothing visible
changes. It took the Sol route from 218 to 234 fps and the Moon route from 128 to 136 fps landed.

## Not done

- **The Sol HUD's text** is the largest single CPU cost. Caching rendered text lines between frames would
  save most of it.
- **The remaining gap to earlier phases.** The Sol route ran at 270 fps in Phase 3 and the Moon at
  140.5 fps landed in Phase 4. They are now 234 and 136. The difference is the per-frame work added since
  then: the HUD rows of Phase 5, the deep-sky objects, and the heliosphere and population census.
- **Not measured:** the Intel iGPU, and resolutions above 1080p in Phase 6. The 1.4.1 measurements at
  native panel resolution are in `docs/remaster.md`.

## Audit of 1.15.0 (2026-12-29)

Measured for the enhancement roadmap (`docs/DEVELOPMENT_ROADMAP.md`, FE-001) on the same laptop, but on
**Mesa's open nouveau driver** (`NV197`, Mesa 25.0.7), which is what the desktop session was using that
day, not NVIDIA's driver as above. **These rows cannot be compared with the tables above**; they are a
baseline for later work measured on nouveau. Same command, 1920 × 1080, High, vsync off, 20 s a route.

| Route | Mean fps | Median ms | p95 ms | p99 ms | GPU ms (median) |
| --- | --- | --- | --- | --- | --- |
| Galaxy | 142.7 | 7.00 | 8.75 | 13.0 | 6.66 |
| Sol | 96.7 | 5.48 | 29.72 | 43.3 | 4.42 |

- **On nouveau the GPU is the limit in the galaxy,** not Python: 6.7 ms of a 7.0 ms frame, against 1.9 ms
  of 5.5 ms on NVIDIA's driver.
- **Sol has long frames on nouveau** (p95 29.7 ms against 7.0 ms). The cause was not investigated; the
  driver also prints `nvc0_program_upload: shader too large to fit in code space` during the run.
- Nothing in the code was profiled or optimised in this audit. The open item is unchanged: the Sol HUD's
  text, under "Not done" above.
- With `--dev`, the F3 overlay now draws a frame-time graph with the median, 95th and 99th percentiles and
  memory, which shows hitches that an averaged frame rate hides.
