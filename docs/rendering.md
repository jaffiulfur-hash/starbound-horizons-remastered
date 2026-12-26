# Rendering

OpenGL 3.3 core through moderngl, in a window owned by pygame (SDL2). Everything is drawn by the game's own
shaders; there is no engine underneath.

## The frame (`gfx/window.py`)

1. **The scene** is drawn into an HDR target with MSAA (Off, 2×, 4× or 8×). The target is RGBA16F, or
   R11F_G11F_B10F with **HDR buffers: Compact**, which uses half the memory and bandwidth. If the driver
   refuses the compact format, the full one is used.
2. **Depth** is reversed-Z with a 32-bit float buffer and an infinite far plane (`gfx/depth.py`,
   `gfx/mathx.perspective(far=inf)`). Under reversed-Z the stored value is exactly near / distance, so a
   ship 3 m away and a star 10¹⁶ m away share one buffer. Without float depth, bodies beyond a third of
   the far plane are drawn in scaled space instead (same size on screen, same depth order).
3. **Camera-relative geometry.** Positions are float64 metres from a floating origin. Each object's offset
   from the camera is taken in float64, then sent as float32, so nothing jitters at any distance.
4. **Eye adaptation** (the Astronomical style).
   - A 128² pyramid measures a centre-weighted mean of the scene's luminance on the GPU.
   - The exposure moves towards 0.03 / mean, within the scene's range, at the eye's speed times
     **Adaptation speed**.
5. **Bloom.** Six levels. In the Cinematic style only (`docs/cinematic-style.md`):
   - the cinematic camera's motion blur and depth of field run first, in cutscenes and on the title
     screen;
   - lens ghosts, the anamorphic streak, star glare and light shafts are drawn at a quarter resolution.
6. **Tone map and post.** ACES tone map and exposure compensation. In the Cinematic style also the film
   grade, fringing, vignette, film grain and the letterbox.
   - Below the screen's resolution (**Render scale**, or a lower fullscreen resolution), post runs at the 3D
     resolution. A last pass stretches the image to the screen with contrast-adaptive sharpening.
7. **The interface.** A pygame surface at the game's resolution, uploaded in bands of rows: only the bands
   that changed.

The rendering is always HDR. A display's own HDR output (HDR10 or scRGB) is not used: SDL2's OpenGL path
offers no HDR swap chain on Linux.

## The real systems (`gfx/solar.py`, `gfx/solshaders.py`)

- **Bodies at real size.**
  - Each body is a ray-traced impostor in a scissored strip of the screen: an exact sphere or ellipsoid,
    writing true depth.
  - Far bodies are point sprites at their apparent magnitude, cross-fading into discs as they grow.
- **Materials.**
  - Cratered rock with named features.
  - Venus's cloud tops.
  - Mars's polar caps.
  - Banded gas giants (Jupiter's Great Red Spot, Saturn's hexagon).
  - Ice giants.
  - The Earth: continents from the game's own map, ice, ocean glint, clouds and their shadows, and city
    lights on the night side. The map is 1024 px wide on Low and 2048 px otherwise (**Texture
    resolution**), built on a worker thread; the shader adds the finer coastline.
- **Atmospheres.**
  - Rayleigh and Mie single scattering, with the Chapman function for the optical depth towards the Sun.
  - **Atmospheric scattering** sets the samples along each view ray: 8, 10, 12 or 20. Fewer than 8 leaves
    a red band at the limb.
- **Lighting.** Inverse-square light, eclipses by disc overlap, and Saturn's rings with the planet's
  shadow.
- **Stars by class.** Each star has the Sun's surface detail scaled to its class: granulation, spots,
  faculae, limb darkening, the chromosphere, prominences, flares and the corona. The star's glows fade out
  as the eye comes inside them.
- **The Moon** is quadtree terrain near the ground (`docs/planetary-exploration.md`).
  - Sun shadows come in cascades fitted around the eye. **Shadow resolution** sets the count and size: 1 ×
    1024², 2 × 1536², 3 × 2048² or 3 × 4096².
  - Up to 4 spot lamps; earthshine; footprints as decals.
  - Vacuum dust as streaks.

## The sky (`gfx/astrosky.py`, `gfx/renderer.py`)

- **The Milky Way.** The galaxy model is baked on the GPU into an HDR cube map, one face per frame into a
  back buffer while the old sky shows. A GL test compares the bake with numpy to 0.1%. **Star density**
  sets the face size: 256, 384, 512 or 768 px.
- **Stars.** Instanced point sprites that conserve energy, with the faintest magnitude set by **Star
  density**. Skies of game galaxies are rebuilt on a worker thread every 20 light years of travel.
- **Deep-sky objects** (`gfx/dsoview.py`). Procedural shapes, each normalised to its catalogue surface
  brightness, with parallax.
- **Black holes** (`gfx/blackhole.py`). A lensing pass runs over the finished frame. Each pixel's ray is
  integrated through u″ = −u + 1.5u² near the hole; far from it the first-order deflection is used.
  **Gravitational lensing** sets the integration:
  - Low: first-order bending only, with rays inside the critical impact parameter captured;
  - Medium: up to 250 steps at 2.2× the step length;
  - High and Ultra: up to 700 steps.

  The Cygnus X-1 disk is drawn with Doppler beaming and gravitational redshift.

## Settings that change the rendering

| Setting | Low | Medium | High | Ultra |
| --- | --- | --- | --- | --- |
| Shadow resolution (cascades × size) | 1 × 1024 | 2 × 1536 | 3 × 2048 | 3 × 4096 |
| Terrain detail (chunk split at, in projected pixels) | 18, simple materials | 13 | 10 | 7 |
| Star density (faintest magnitude) | 6.5 | 7.5 | 8.5 | 8.5 |
| Star density (sky cube face) | 256 | 384 | 512 | 768 |
| Texture resolution (Earth map; also planet and ground textures) | 1024 | 2048 | 2048 | 2048 |
| Anisotropic filtering (ground) | off | 8× (4× on integrated GPUs) | 8× (4×) | 8× (4×) |
| Atmospheric scattering (view samples) | 8 | 10 | 12 | 20 |
| Volumetric effects (Moon dust cap) | 2,000 | 4,000 | 6,000 | 9,000 |
| Volumetric effects (particles) | half the stellar-wind particles, no space dust | space dust in 5 × 5 cells | 7 × 7 cells | 7 × 7 cells |
| Gravitational lensing | first order | 250 steps | 700 steps | 700 steps |
| View distance (Moon chunk cap) | 600 | 900 | 1,200 | 2,000 |
| View distance (rock and prop reach) | 0.7× | 0.85× | 1× | 1.3× |
| View distance (footprints drawn within) | 120 m | 170 m | 220 m | 400 m |

Each row follows the quality preset (Auto) unless it is set on its own (Settings → Graphics detail). The
Graphics page also has:
- the visual style, and the Cinematic style's light shafts, film grain, depth of field, motion blur and
  letterbox;
- eye adaptation, exposure and adaptation speed;
- HDR buffers;
- anti-aliasing;
- render scale;
- bloom and its strength;
- field of view;
- vsync and the frame limit;
- the fullscreen resolution;
- HD textures.
- Ray tracing (see below).

The window and display options are on the Display page. Everything is saved in `config.json`.

## Ray tracing

`gfx/raytrace.py`, Settings > Graphics > **Ray tracing** (`DisplayConfig.ray_tracing`, off by default). OpenGL has no way to
a card's ray-tracing cores, so a small Vulkan part traces one picture per frame and the mesh and rock shaders read it:

1. While it is on, `Renderer.model()` queues its draws. `finish()` hands them and the rocks to `RayTracer.trace()`.
2. `assets/shaders/trace.comp` finds what each pixel sees, traces 4 rays to the sun (its disc: slightly soft shadows) and
   one mirror ray, and writes two RGBA16F images: sunlight and distance; reflected colour.
3. Vulkan and OpenGL share those images' memory (`VK_KHR_external_memory_*`, `GL_EXT_memory_object_*`).
   A small test picture is sent this way first. If it doesn't arrive, a driver lacks this, or OpenGL runs on another GPU,
   the images are copied through main memory instead: slower (about 16 bytes a pixel each way), same picture.
4. `finish()` draws the queue. `shaders.RAY_TRACED` looks each pixel up, and uses a neighbour at the right distance on
   edges, where MSAA mixes surfaces.

It needs a Vulkan 1.2 driver with `VK_KHR_ray_query` on any GPU, and the Python package `vulkan`. Otherwise the
setting shows "Not on this computer" and why. An error while playing first changes sharing to copying; another one switches it off
until the setting is switched off and on.

Limits: planets, terrain, stars and effects are neither shaded nor mirrored. Reflections show plain vertex colours,
without the texture pack. A view whose light comes from inside something sets `Renderer.trace_shadows = False` after
`begin()` (the hangar).

After changing `trace.comp`, compile it (the command is at its top; Debian: `glslang-tools`). Mesa's software Vulkan
(`mesa-vulkan-drivers`) runs `tests/test_raytrace.py` without a graphics card.
