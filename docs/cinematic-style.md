# The cinematic style

**Settings → Graphics → Visual style → Cinematic** is the default look for new players. A settings file
saved before the upgrade keeps the style it holds; existing players can switch on the same page.
**Astronomical** (`docs/astronomical-realism.md`) stays available and doesn't change.

Everything below happens only in the Cinematic style. Each effect except the sky has its own switch on the
Graphics page: Light shafts, Film grain, Depth of field, Motion blur and Letterbox.

## Skies (`gfx/renderer.py`, `gfx/shaders.py` `SKY_FS`)

- **Our own sky, in a long exposure** (since 1.11; before, large painted nebulae and a coloured wash). `u_real` turns
  on `milky_way()`: a warm oval bulge, blue-white star clouds fading towards the anticentre with brighter
  stretches where Cygnus and Carina are, and the Great Rift, dark dust that splits the band and reddens the
  light behind it. Off the band, space is dark, with many faint stars and barely visible wisps of dust.
- **A larger sky** (since 1.13). The band is about twice as wide as from Earth, the bulge one and a half times, and the
  dust clouds larger with finer threads, so the galaxy fills much of the view.
- **Nebulae along the band.** `sky_layout(seed, dramatic=True)` places 6 to 8: hydrogen red with open gaps between the
  filaments, mostly towards the centre, and one great one off the plane, up to 28 degrees in radius. One near galaxy is
  much larger than the others. A scene's two nebula colours only nudge them.
- Each seed turns its band another way. All lean 15 to 32 degrees from the flight plane with the core on the low side,
  where the flight camera looks, so most headings show it.
- **Finer bake:** cube faces of 1024 / 1536 / 2048 / 3072 px for Low to Ultra (the plain sky uses 512 /
  1024 / 1024 / 1536). They are packed in 32 bits a pixel (`R11F_G11F_B10F`), half of what 16-bit floats take on most cards:
  about 130 MB on High and 300 MB on Ultra.
- **The real sky in the Solar System and the real star systems.** The catalogue stars are kept exactly. The
  Milky Way's diffuse light is drawn 2.5× brighter (`u_sky_gain`). Deep-sky objects are drawn 12× brighter,
  in full colour, like a long exposure (the telescope still multiplies its own exposure on top).

## Warp drive (`gfx/warpfx.py`)

Both styles, and both kinds of flight (before 1.14 the Solar System's warp only widened the camera's view).

- **One full-screen pass** (`WARP_FS`) works out where each line of sight meets three walls round the flight line, so it is
  right from every camera: starlight drawn into streaks on each wall and plasma filaments on the outer two, bluer ahead
  and violet behind. Lanes narrower than a pixel fade into the glow at the far end instead of flickering.
- **The bubble** closes in on the ship while the drive spools (its rim and veins), and stays round it in warp.
- **Rings of light** sweep back along the ship as the drive engages and run ahead as it drops out.
- **The sky's starlight crowds forward**, with the cruise drive's optics at up to 0.62 c.
- The tunnel's movement is added up each frame at a pace that follows the speed's order of magnitude, so it never jumps.
- The eye adaptation holds still in warp, or the dark of space around the tunnel would make it glare.
- **Effects** on Low and Medium use fewer noise layers.

## Film lens and grade (`gfx/window.py`, `POST_FS`, `FLARE_FS`)

- **Bloom** at 1.25× its base strength (the Astronomical style uses 0.55×). Engines, lasers and stars glow
  more.
- **Anamorphic streak:** long and tapering, with 20 taps closer than the coarse bloom's texel, so it is a
  smooth line and not a row of dots.
- **Star glare:** four diffraction spikes from the brightest points.
- **Grade:**
  - vibrance;
  - a teal-and-amber split tone;
  - a filmic S-curve;
  - a lifted blue toe, so space reads as deep blue-black.
- **Vignette** 0.7 (0.45 in Astronomical).
- **Film grain:** applied to the displayed values. It is animated, strongest in the mid-tones and barely
  there in the black of space.

## Light shafts (`SHAFTS_FS`)

`Renderer.star` records each star it draws on screen (`Renderer.lights`). The window picks the brightest one
on or near the screen. At a quarter of the 3D resolution, each pixel marches 48 steps towards that star
through the bright part of the image near it (bloom level 0). Whatever stands in front of the star (a
planet's limb, a ship, a rock) cuts dark lanes through the rays. The shafts fade as the star leaves the
screen. A star behind the camera casts none.

## The cinematic camera (`CINE_FS`)

Cutscenes, the title screen, the info pages and the multiplayer screen call
`GLWindow.cinema_shot(view, focus)` each frame.
- **Motion blur:** each pixel's view direction is seen through the last frame's camera. This is exact for
  a turning camera and for everything far away, which in space is nearly everything. Shutter: half a frame,
  8 taps.
- **Depth of field:** the scene's depth is blitted into a readable depth texture (`depth.DepthCopy`, which
  also resolves multisampled depth). The circle of confusion is `|1 − focus/distance| × 0.006` of the
  height, gathered from a 24-tap golden-angle disc. A tap nearer than the pixel and sharp doesn't bleed into
  it. Cutscenes focus on the ship, or on what a "target" or late "reveal" shot looks out at. The title
  screen focuses on its ship.

## Letterbox

When the setting is on, the galaxy and six-axis flight views draw 2.39:1 bars over the 3D image (not over
the telescope). The HUD stays on top.

## Cost

Measured with `python -m starbound_remastered.smoke --bench 20` at 1920×1080, High, vsync off (RTX 4060
laptop, 2026-12-24):

| Route | Style | Median frame | GPU median |
|---|---|---|---|
| Galaxy | Cinematic | 7.74 ms | 3.04 ms |
| Galaxy | Astronomical | 9.73 ms | 3.03 ms |
| Sol | Cinematic | 6.46 ms | 2.62 ms |
| Sol | Astronomical | 7.25 ms | 2.66 ms |

On these routes Cinematic costs no more than Astronomical. The galaxy's astronomical sky rebuilds itself as
the ship moves, and the painted one is baked once. The cinematic camera's pass (cutscenes and the title only)
isn't in these routes and hasn't been measured on its own.

## Checklist

- [x] Cinematic is the default style; old settings files keep theirs; five switches, saved and repaired
- [x] Dramatic painted skies, sky-wide wash, finer bake; brighter Milky Way and deep sky in the real sky
- [x] Film grade, vignette, grain, longer anamorphic streak, star glare, stronger bloom
- [x] Light shafts from the brightest star on screen, occluded by what's in front of it
- [x] Motion blur and depth of field in cutscenes and on the title screen; letterbox in flight
- [x] Tests: `tests/test_cinematic_style.py`; GPU checks `tests/test_gl_cinematic.py` (shafts, depth copy,
  depth of field, motion blur, letterbox, sky)
- [x] Benchmarks of both styles on the galaxy and Sol routes
- [ ] A look by the user in play (strengths are constants at the top of `gfx/window.py` and in
  `gfx/renderer.py`)
