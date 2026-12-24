"""The bundled bright-star catalogue (SHR-005): its file format, the reader the game uses, and the writer
the offline converter (``tools/build_catalogue.py``) uses.

The game ships the naked-eye stars of the HYG database (v4.4, about 8,900 stars to magnitude 6.5), which
is licensed CC BY-SA 4.0 (David Nash, astronexus; https://codeberg.org/astronexus/hyg). The converted
file is a derived work under the same licence; its header carries the attribution, the source's
SHA-256 and the licence, and ``debian/copyright`` repeats them. Nothing is downloaded at run time: the
game reads the file from its own package.

File format (little-endian):

* ``b"SBHSTARS"``, then ``u16`` format version, ``u16`` reserved, ``u32`` header length;
* the header, UTF-8 JSON: ``source``, ``source_sha256``, ``licence``, ``attribution``, ``count``,
  ``limit_mag``, ``names`` (record index -> proper name), ``designations`` (record index -> Bayer or
  Flamsteed designation with the constellation), ``index`` (the sky grid, below);
* ``count`` records of 24 bytes, brightest first: ``u32`` Hipparcos number (0 if none), ``f32`` right
  ascension and ``f32`` declination (radians, J2000), ``f32`` V magnitude, ``f32`` B-V colour index (NaN if
  unknown), ``f32`` distance in parsecs (0 if unknown);
* the sky grid: ``u16`` record indices grouped by cell (cells of ``cell_deg`` degrees in RA and Dec,
  row-major from the south pole), with ``offsets`` (one more than the cells) in the header.

Sorting brightest-first lets the renderer draw the first *n* records for a magnitude limit; the grid
finds the stars near a direction (identification in the telescope) without scanning them all.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from starbound_remastered.sim import astro

MAGIC = b"SBHSTARS"
FORMAT_VERSION = 1
RECORD = np.dtype([("hip", "<u4"), ("ra", "<f4"), ("dec", "<f4"), ("mag", "<f4"), ("ci", "<f4"), ("dist", "<f4")])
CELL_DEG = 10
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "assets" / "sky" / "bright_stars.sbc"


class CatalogueError(Exception):
    """The catalogue file is missing, damaged or of an unknown version."""


@dataclass(frozen=True)
class StarEntry:
    """One star, as an input row for the writer."""

    hip: int
    ra: float          # radians
    dec: float         # radians
    mag: float
    ci: float | None   # B-V
    dist_pc: float     # 0 if unknown
    name: str = ""
    designation: str = ""


@dataclass
class StarCatalogue:
    header: dict[str, Any]
    records: np.ndarray                    # RECORD, brightest first
    grid: np.ndarray                       # u16 record indices grouped by cell
    names: dict[int, str] = field(default_factory=dict)
    designations: dict[int, str] = field(default_factory=dict)

    # Basic facts ---------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    @property
    def attribution(self) -> str:
        return str(self.header.get("attribution", ""))

    @property
    def licence(self) -> str:
        return str(self.header.get("licence", ""))

    def count_brighter(self, limit: float) -> int:
        """How many stars are at magnitude ``limit`` or brighter (the first that many records)."""
        return int(np.searchsorted(self.records["mag"], limit, side="right"))

    def label(self, index: int) -> str:
        """The proper name, else the designation, else the Hipparcos number."""
        if index in self.names:
            return self.names[index]
        if index in self.designations:
            return self.designations[index]
        hip = int(self.records["hip"][index])
        return f"HIP {hip}" if hip else f"Star {index}"

    def find(self, name: str) -> int | None:
        wanted = name.strip().lower()
        for index, proper in self.names.items():
            if proper.lower() == wanted:
                return index
        for index, desig in self.designations.items():
            if desig.lower() == wanted:
                return index
        return None

    # Geometry --------------------------------------------------------------------------------------------
    def equatorial_vectors(self) -> np.ndarray:
        """Unit vectors (n, 3), equatorial frame, as float64."""
        ra = self.records["ra"].astype(np.float64)
        dec = self.records["dec"].astype(np.float64)
        cd = np.cos(dec)
        return np.stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)], axis=1)

    def positions_pc(self) -> np.ndarray:
        """Heliocentric positions in parsecs (n, 3), equatorial frame; NaN rows for unknown distances."""
        d = self.records["dist"].astype(np.float64)
        v = self.equatorial_vectors() * d[:, None]
        v[d <= 0] = np.nan
        return v

    def seen_from(self, observer_pc: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Directions (equatorial unit vectors) and apparent magnitudes of every star seen from a point
        ``observer_pc`` parsecs from the Sun (equatorial frame). Stars of unknown distance stay where
        they are, at their catalogue magnitude (they are far enough that a few parsecs change nothing)."""
        o = np.asarray(observer_pc, dtype=np.float64)
        dirs = self.equatorial_vectors()
        mags = self.records["mag"].astype(np.float64).copy()
        if not np.any(o):
            return dirs, mags
        d = self.records["dist"].astype(np.float64)
        known = d > 0
        rel = dirs[known] * d[known, None] - o
        dist = np.linalg.norm(rel, axis=1)
        dist = np.maximum(dist, 1e-9)
        dirs[known] = rel / dist[:, None]
        mags[known] = mags[known] + 5.0 * np.log10(dist / d[known])
        return dirs, mags

    def near(self, direction: Sequence[float], radius: float, limit: float = 99.0) -> list[tuple[int, float]]:
        """``(record index, separation)`` of the stars within ``radius`` radians of an equatorial unit
        vector, brighter than ``limit``, nearest first. Uses the sky grid."""
        ra, dec = astro.vector_to_radec(direction)
        rows, cols = 180 // CELL_DEG, 360 // CELL_DEG
        reach = math.degrees(radius)
        d0 = math.degrees(dec)
        lo_row = max(0, int((d0 - reach + 90) // CELL_DEG))
        hi_row = min(rows - 1, int((d0 + reach + 90) // CELL_DEG))
        offsets = self.header["index"]["offsets"]
        cos_dec = max(1e-3, min(math.cos(math.radians(max(abs(d0) - reach, 0.0))), 1.0))
        ra_reach = 180.0 if abs(d0) + reach >= 89.0 else min(180.0, reach / cos_dec)
        r0 = math.degrees(ra)
        candidates: list[int] = []
        for row in range(lo_row, hi_row + 1):
            span = range(cols) if ra_reach >= 180.0 else \
                {int(((r0 + k) % 360) // CELL_DEG) for k in np.linspace(-ra_reach, ra_reach, 2 + int(ra_reach))}
            for col in span:
                cell = row * cols + col
                candidates.extend(int(i) for i in self.grid[offsets[cell]:offsets[cell + 1]])
        out = []
        dirs = self.records
        for i in candidates:
            if dirs["mag"][i] > limit:
                continue
            v = astro.radec_to_vector(float(dirs["ra"][i]), float(dirs["dec"][i]))
            sep = astro.angular_separation(direction, v)
            if sep <= radius:
                out.append((i, sep))
        out.sort(key=lambda item: item[1])
        return out


# Reading ------------------------------------------------------------------------------------------------------
def read(path: Path) -> StarCatalogue:
    try:
        blob = Path(path).read_bytes()
    except OSError as error:
        raise CatalogueError(f"cannot read the star catalogue {path}: {error.strerror or error}") from error
    if len(blob) < 16 or blob[:8] != MAGIC:
        raise CatalogueError(f"{path} is not a star catalogue")
    version, _reserved, header_len = struct.unpack_from("<HHI", blob, 8)
    if version != FORMAT_VERSION:
        raise CatalogueError(f"{path} is star catalogue format {version}; this game reads {FORMAT_VERSION}")
    start = 16
    try:
        header = json.loads(blob[start:start + header_len].decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise CatalogueError(f"{path} has a damaged header") from error
    count = int(header["count"])
    rec_start = start + header_len
    rec_end = rec_start + count * RECORD.itemsize
    offsets = header["index"]["offsets"]
    grid_end = rec_end + int(offsets[-1]) * 2
    if len(blob) != grid_end:
        raise CatalogueError(f"{path} is truncated or padded ({len(blob)} bytes, expected {grid_end})")
    records = np.frombuffer(blob, dtype=RECORD, count=count, offset=rec_start).copy()
    grid = np.frombuffer(blob, dtype="<u2", count=int(offsets[-1]), offset=rec_end).copy()
    names = {int(k): str(v) for k, v in header.get("names", {}).items()}
    desig = {int(k): str(v) for k, v in header.get("designations", {}).items()}
    return StarCatalogue(header, records, grid, names, desig)


@lru_cache(maxsize=1)
def bundled() -> StarCatalogue:
    """The catalogue shipped with the game (read once)."""
    return read(DEFAULT_PATH)


# Writing (the offline converter) -------------------------------------------------------------------------------
def write(path: Path, stars: Iterable[StarEntry], source: dict[str, Any], limit_mag: float) -> dict[str, Any]:
    """Write ``stars`` (any order) as a catalogue file. ``source`` adds ``source``, ``source_sha256``,
    ``licence`` and ``attribution`` to the header. Returns the header."""
    entries = sorted(stars, key=lambda s: (s.mag, s.hip, s.ra))
    if len(entries) > 65535:
        raise ValueError("the sky grid indexes records with 16 bits: at most 65,535 stars")
    records = np.zeros(len(entries), dtype=RECORD)
    for i, s in enumerate(entries):
        records[i] = (s.hip, s.ra, s.dec, s.mag, math.nan if s.ci is None else s.ci, max(0.0, s.dist_pc))
    rows, cols = 180 // CELL_DEG, 360 // CELL_DEG
    cells: list[list[int]] = [[] for _ in range(rows * cols)]
    for i, s in enumerate(entries):
        row = min(rows - 1, int((math.degrees(s.dec) + 90.0) // CELL_DEG))
        col = int((math.degrees(s.ra) % 360.0) // CELL_DEG) % cols
        cells[row * cols + col].append(i)
    offsets = [0]
    for cell in cells:
        offsets.append(offsets[-1] + len(cell))
    grid = np.array([i for cell in cells for i in cell], dtype="<u2")
    header = {
        **source,
        "count": len(entries), "limit_mag": limit_mag,
        "names": {str(i): s.name for i, s in enumerate(entries) if s.name},
        "designations": {str(i): s.designation for i, s in enumerate(entries) if s.designation},
        "index": {"cell_deg": CELL_DEG, "rows": rows, "cols": cols, "offsets": offsets},
    }
    head = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    blob = MAGIC + struct.pack("<HHI", FORMAT_VERSION, 0, len(head)) + head + records.tobytes() + grid.tobytes()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(blob)
    return header
