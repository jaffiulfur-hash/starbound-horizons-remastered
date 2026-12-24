# Stellar catalogues

## The bundled bright stars (SHR-005)

The sky contains every star of V magnitude 6.5 or brighter (the naked-eye limit) except the Sun:

- 8,920 stars, 440 of them with proper names, in 288 KB;
- from the **HYG database v4.4** (David Nash, astronexus; CC BY-SA 4.0);
- licence and attribution: `docs/asset-licenses.md`.

**Pipeline.**
1. On a developer's machine, download `hyg_v44.csv.gz` from `codeberg.org/astronexus/hyg`. The repository
   stores it with Git LFS, so use the `media` URL; the converter refuses an LFS pointer file.
2. Convert it with `python tools/build_catalogue.py hyg_v44.csv.gz`. This writes
   `starbound_remastered/assets/sky/bright_stars.sbc`.
3. The packages ship that file. The game reads it from its own package and never downloads anything.

**Fields kept:**
- Hipparcos number;
- J2000 right ascension and declination;
- V magnitude;
- B−V colour index;
- distance in parsecs (HYG's 100,000 pc "unknown" becomes 0);
- proper name, Bayer and Flamsteed designations.

**File format** (`sim/catalogue.py`).
- The magic `SBHSTARS` and a format version (1).
- A JSON header: the source, the SHA-256 of the source file, the licence, the attribution, and the names
  and designations.
- Packed records (`<u4 hip, <f4 ra, dec, mag, ci, dist`).
- An index of the sky in 10-degree cells for fast lookups.

A newer format version is refused with a clear message rather than misread.

## Fainter stars (procedural)

Fainter stars are generated from magnitude 6.5 down to the **Star density** limit: 6.5 on Low, 7.5 on
Medium, 8.5 on High and Ultra, which is about 67,700 stars on High.

- They are placed by the galaxy model's light along each line of sight (`sim/sky.py`). They therefore
  crowd the Milky Way and thin towards the poles.
- They are counted by the observed star-count slope.
- They are deterministic, from a fixed seed.

## Other catalogues in the game

- **The real star systems** (`sim/sol/systems.py`): 13 systems at their measured positions and distances,
  with spectral classes, masses, radii and luminosities from the literature. They include the binaries'
  visual orbits (Sirius, α Centauri, Procyon) and the planets of Proxima, Barnard's Star, ε Eridani and
  TRAPPIST-1. Systems the HYG list lacks (they are fainter than 6.5, or dark) are added to the sky from
  wherever the ship is.
- **Deep-sky objects** (`sim/dso.py`): M31, M42, the Horsehead (B33), M16, M45, M1, M33 and M51 are drawn.
  The LMC, SMC and Sgr A* are catalogue entries. Positions, distances, sizes and V magnitudes come from
  SIMBAD.
- **The trans-Neptunian objects** (`sim/sol/bodies.py`): Eris, Haumea, Makemake, Gonggong, Quaoar, Orcus,
  Sedna and Arrokoth, with JPL elements.

## The sky from somewhere else

From another system the sky is rebuilt (`sim/sky.py`):
- the catalogue is re-projected from the new position;
- each magnitude is recomputed from the star's true distance (where the catalogue gives one) plus dust
  extinction along the way.

For example:
- from α Centauri the Sun is a magnitude 0.4 star in Cassiopeia;
- from Proxima, α Centauri A shines at −6.9;
- HDE 226868 (Cygnus X-1's companion) is V 8.9 from the Earth, 3.3 magnitudes of it dust.

Stars without a catalogue distance keep their direction and magnitude.

## Updating the catalogue

To update, run the converter on a newer HYG release, then update the SHA-256, the version and the
attribution in `debian/copyright` and the credits. The runtime format stays the same unless its version is
raised.
