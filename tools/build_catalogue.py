#!/usr/bin/env python3
"""Convert the HYG star database into the game's bundled bright-star catalogue (SHR-005).

Offline, on a developer machine: the game never downloads anything. Get the source from
https://codeberg.org/astronexus/hyg (``data/hyg/CURRENT/hyg_v44.csv.gz``; it is stored with Git LFS, so
fetch it through the repository's ``media`` URL or a clone with LFS), then run::

    python tools/build_catalogue.py hyg_v44.csv.gz

which writes ``starbound_remastered/assets/sky/bright_stars.sbc``. The HYG database is licensed
CC BY-SA 4.0; the output is a derived work under the same licence and carries the attribution in its
header (see ``starbound_remastered/sim/catalogue.py`` for the format and ``debian/copyright``).

What is kept: every star of V magnitude ``--limit`` (6.5) or brighter except the Sun, with its
Hipparcos number, J2000 position, magnitude, B-V colour and distance; proper names; Bayer and Flamsteed
designations. HYG marks unknown distances as 100,000 pc or more; those become 0 (unknown).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from starbound_remastered.sim import catalogue  # noqa: E402

LICENCE = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"
ATTRIBUTION = ("Star data from the HYG database v4.4 by David Nash (astronexus), "
               "https://codeberg.org/astronexus/hyg, licensed CC BY-SA 4.0; converted (bright stars only, "
               "reformatted) for Starbound Horizons Remastered.")
UNKNOWN_DISTANCE_PC = 100_000.0

GREEK = {"Alp": "Alpha", "Bet": "Beta", "Gam": "Gamma", "Del": "Delta", "Eps": "Epsilon", "Zet": "Zeta",
         "Eta": "Eta", "The": "Theta", "Iot": "Iota", "Kap": "Kappa", "Lam": "Lambda", "Mu": "Mu", "Nu": "Nu",
         "Xi": "Xi", "Omi": "Omicron", "Pi": "Pi", "Rho": "Rho", "Sig": "Sigma", "Tau": "Tau", "Ups": "Upsilon",
         "Phi": "Phi", "Chi": "Chi", "Psi": "Psi", "Ome": "Omega"}

REQUIRED = ("hip", "proper", "ra", "dec", "dist", "mag", "ci", "bayer", "flam", "con")


def designation(bayer: str, flam: str, con: str) -> str:
    """'Alpha Cen', 'Alpha-1 Cen' (HYG writes 'Alp-1'), '61 Cyg'; empty when there is none."""
    if not con:
        return ""
    if bayer:
        letter, _, number = bayer.partition("-")
        name = GREEK.get(letter, letter)
        return f"{name}-{number} {con}" if number else f"{name} {con}"
    if flam:
        return f"{flam} {con}"
    return ""


def _float(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def read_hyg(raw: bytes, limit: float) -> list[catalogue.StarEntry]:
    text = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    reader = csv.DictReader(io.StringIO(text.decode("utf-8")))
    missing = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
    if missing:
        raise SystemExit(f"not an HYG v4 file: missing columns {missing}")
    stars = []
    for row in reader:
        if row["proper"] == "Sol":
            continue
        mag = _float(row["mag"])
        ra_h, dec_d = _float(row["ra"]), _float(row["dec"])
        if mag is None or mag > limit or ra_h is None or dec_d is None:
            continue
        dist = _float(row["dist"]) or 0.0
        if dist >= UNKNOWN_DISTANCE_PC:
            dist = 0.0
        hip = row["hip"].strip()
        stars.append(catalogue.StarEntry(
            hip=int(hip) if hip else 0,
            ra=math.radians(ra_h * 15.0) % (2 * math.pi),
            dec=math.radians(dec_d),
            mag=mag,
            ci=_float(row["ci"]),
            dist_pc=dist,
            name=row["proper"].strip(),
            designation=designation(row["bayer"].strip(), row["flam"].strip(), row["con"].strip()),
        ))
    return stars


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="hyg_v44.csv or hyg_v44.csv.gz")
    parser.add_argument("--out", type=Path, default=catalogue.DEFAULT_PATH)
    parser.add_argument("--limit", type=float, default=6.5, help="faintest V magnitude kept (default 6.5)")
    args = parser.parse_args(argv)
    raw = args.source.read_bytes()
    if raw.startswith(b"version https://git-lfs"):
        raise SystemExit(f"{args.source} is a Git LFS pointer, not the data: fetch the real file")
    stars = read_hyg(raw, args.limit)
    header = catalogue.write(args.out, stars, {
        "source": f"HYG database v4.4 ({args.source.name})",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "licence": LICENCE,
        "attribution": ATTRIBUTION,
    }, args.limit)
    print(f"wrote {header['count']} stars ({len(header['names'])} named) to {args.out} "
          f"({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
