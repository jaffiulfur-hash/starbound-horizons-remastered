# Astronomical realism

**Settings → Graphics → Visual style** has two looks, independent of the quality preset:

- **Cinematic** (the default for new players since the cinematic upgrade): vivid painted skies, film lens
  and grade, light shafts, and depth of field and motion blur in cutscenes (`docs/cinematic-style.md`).
- **Astronomical:** the real sky as an eye in space would see it. A settings file saved before the upgrade
  keeps this style.

Maps, menus, the hangar and comms keep their painted backdrops in both styles; they are interface, not a
view of the sky.

## What the Astronomical style does

- **Stars are points of light whose brightness follows their magnitude.** Flux is 10^(−0.4 m). Each star
  is an energy-conserving point sprite (a GL test checks the summed energy) that widens from magnitude 3
  up. Star colour is the blackbody colour of its B−V temperature (Ballesteros 2012), at unit luminance.
- **No twinkling.** There is no atmosphere in space.
- **Level of detail by magnitude.** Stars are sorted brightest first, so every level of detail is a prefix
  of the same list.
- **The Milky Way is computed, not painted** (`sim/sky.py` `DiskModel`). Each line of sight is integrated
  in 96 steps through a model of:
  - stellar emission: an exponential disk, logarithmic spiral arms, the local Orion Spur, a flattened
    bulge, and the Magellanic Clouds;
  - dust: an exponential layer, thicker in the arms, with dark clouds;
  - reddening per colour channel (Cardelli et al. 1989).

  One emission constant is calibrated to 21.9 mag/arcsec² at l = 90° in the plane. Against the measured
  sky brightness (Leinert et al. 1998), the model gives:

  | Where | Model (mag/arcsec²) | Measured |
  | --- | --- | --- |
  | The Sagittarius clouds | 20.3 | about 20.3 |
  | The anticentre | 22.6 | about 22.3 |
  | The poles | 23.3–23.4 | 23–24 |

  The Great Rift, the Coalsack and the other dark clouds come from the dust model.
- **Eye adaptation** (SHR-018).
  - The exposure follows a centre-weighted mean of the scene's luminance, measured on the GPU.
  - It adapts in about 0.35 s towards light and 2.2 s towards dark. **Adaptation speed** scales both
    (0.25× to 4×).
  - **Eye adaptation: Dark-adapted** holds the eye fully adjusted to the dark.
  - **Exposure** (−3 to +3 EV) offsets it.
- **Light falls off as the inverse square of the distance.** A planet's brightness follows its geometric
  albedo, phase and distance (`gfx/solar.apparent_magnitude`). A body smaller than a few pixels becomes a
  point at its apparent magnitude and cross-fades into a disc as it grows. The Sun is drawn at its real
  angular size: 32.5′ from the Earth in late December.
- **Bloom** is restrained: 0.55 of the cinematic strength. Lens flares, ghosts and fringing are off.

## The two compressions (documented, deliberate)

A screen cannot show the real range of brightness, so two ratios are compressed and everything else is
kept exact.

1. **The dark-adapted sky sits 4 stops below a sunlit scene.** The real ratio, about 10⁸, is beyond both
   the eye's range and half-float render targets.
2. **A magnitude 6.5 star peaks at 1.5 times the 21.9 mag/arcsec² sky.** Both sit at the eye's threshold,
   and that is what makes 6.5 the naked-eye limit.

Star-to-star and Milky-Way-to-Milky-Way ratios are exact. The diffuse light keeps 40% of its colour,
because rod vision is nearly colourless.

## What the eye can and cannot see

- **Visible to the eye, as in reality:** the Andromeda Galaxy's core, the Orion Nebula, the Pleiades' stars
  (their reflection nebulosity needs the telescope) and both Magellanic Clouds (part of the galaxy model).
- **Needs the telescope's long exposures:** the Horsehead (23.8 mag/arcsec²), the Eagle, the Crab, M33 and
  M51. Long exposures subtract the sky background as astronomers' processing does, and every telescope view
  is labelled **SIMULATED IMAGE**.

## Accretion disks and other extremes

These are approximated; see `docs/scientific-accuracy.md`.

- **Disk brightness is compressed.** A black hole's accretion disk is hundreds of times brighter than the
  Sun's surface, so it is drawn compressed.
- **Disk exposure.** The eye may stop down to 0.2 while a disk is in view; the telescope's camera may stop
  down to 0.01.

## Where this lives

| Part | Files |
| --- | --- |
| Frames and photometry | `sim/astro.py` |
| Bright-star catalogue | `sim/catalogue.py` |
| Galaxy model and skies | `sim/sky.py` |
| Sky rendering | `gfx/astrosky.py` (the Milky Way baked to an HDR cube map, one face a frame) |
| Adaptation pass | `gfx/window.py` |
| Telescope | `sim/telescope.py`, `ui/telescopehud.py` |
