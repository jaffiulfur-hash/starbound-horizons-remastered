"""The bundled bright-star catalogue, its file format and the offline converter."""

from __future__ import annotations

import gzip
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from starbound_remastered.sim import astro, catalogue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_catalogue  # noqa: E402


@pytest.fixture(scope="module")
def cat() -> catalogue.StarCatalogue:
    return catalogue.bundled()


def test_bundled_catalogue_is_the_naked_eye_sky(cat: catalogue.StarCatalogue) -> None:
    assert len(cat) == 8920
    mags = cat.records["mag"]
    assert np.all(np.diff(mags) >= 0)  # brightest first
    assert mags[0] == pytest.approx(-1.44, abs=0.01) and cat.label(0) == "Sirius"
    assert mags[-1] <= 6.5
    assert cat.count_brighter(6.5) == len(cat) and cat.count_brighter(2.0) == 50


def test_attribution_and_licence_travel_with_the_data(cat: catalogue.StarCatalogue) -> None:
    assert "HYG" in cat.attribution and "David Nash" in cat.attribution and "CC BY-SA 4.0" in cat.attribution
    assert cat.licence.startswith("CC BY-SA 4.0")
    assert cat.header["source_sha256"] == "00b349893b9a53106dd488d8371e8d2fa586043e500bb3cdb8bff3931682197d"
    copyright_text = (ROOT / "debian" / "copyright").read_text()
    assert "bright_stars.sbc" in copyright_text and "CC-BY-SA-4.0" in copyright_text
    assert cat.header["source_sha256"] in copyright_text


@pytest.mark.parametrize("name, ra_deg, dec_deg, mag, dist_pc", [
    ("Polaris", 37.95, 89.26, 1.97, 132.6),
    ("Betelgeuse", 88.79, 7.41, 0.45, 152.7),
    ("Vega", 279.23, 38.78, 0.03, 7.68),
    ("Rigil Kentaurus", 219.90, -60.83, -0.01, 1.32),
])
def test_known_stars(cat: catalogue.StarCatalogue, name: str, ra_deg: float, dec_deg: float, mag: float,
                     dist_pc: float) -> None:
    i = cat.find(name)
    assert i is not None
    rec = cat.records[i]
    assert close(math.degrees(float(rec["ra"])), ra_deg, 0.05) and abs(math.degrees(float(rec["dec"])) - dec_deg) < 0.05
    assert float(rec["mag"]) == pytest.approx(mag, abs=0.03)
    assert float(rec["dist"]) == pytest.approx(dist_pc, rel=0.03)


def close(a: float, b: float, tol: float) -> bool:
    return abs((a - b + 180.0) % 360.0 - 180.0) <= tol


def test_sky_grid_finds_orions_belt(cat: catalogue.StarCatalogue) -> None:
    alnilam = cat.find("Alnilam")
    assert alnilam is not None
    rec = cat.records[alnilam]
    centre = astro.radec_to_vector(float(rec["ra"]), float(rec["dec"]))
    found = {cat.label(i) for i, _ in cat.near(centre, math.radians(2.0), limit=2.5)}
    assert {"Alnitak", "Alnilam", "Mintaka"} <= found
    # The grid gives exactly what a full scan gives.
    full = {i for i in range(len(cat)) if astro.angular_separation(
        centre, astro.radec_to_vector(float(cat.records["ra"][i]), float(cat.records["dec"][i]))) <= math.radians(2.0)}
    assert {i for i, _ in cat.near(centre, math.radians(2.0))} == full


def test_grid_near_the_poles(cat: catalogue.StarCatalogue) -> None:
    found = [cat.label(i) for i, _ in cat.near((0.0, 0.0, 1.0), math.radians(2.0))]
    assert "Polaris" in found


def test_parallax_from_another_place(cat: catalogue.StarCatalogue) -> None:
    sirius = cat.records[0]
    d = float(sirius["dist"])
    toward = astro.radec_to_vector(float(sirius["ra"]), float(sirius["dec"]))
    dirs, mags = cat.seen_from(tuple(c * 1.0 for c in toward))  # one parsec closer
    assert mags[0] == pytest.approx(float(sirius["mag"]) + 5 * math.log10((d - 1.0) / d), abs=1e-4)
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)
    same_dirs, same_mags = cat.seen_from((0.0, 0.0, 0.0))
    assert np.allclose(same_mags, cat.records["mag"])


def _entries() -> list[catalogue.StarEntry]:
    return [catalogue.StarEntry(7, 1.0, 0.2, 3.0, 0.5, 20.0, "Bright", "Alpha Tst"),
            catalogue.StarEntry(0, 4.0, -1.2, 5.5, None, 0.0, "", "12 Tst"),
            catalogue.StarEntry(9, 6.2, 1.5, -0.5, -0.1, 300.0, "Brightest", "")]


def test_write_read_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "stars.sbc"
    catalogue.write(path, _entries(), {"source": "test", "licence": "x", "attribution": "y"}, 6.5)
    cat = catalogue.read(path)
    assert [cat.label(i) for i in range(3)] == ["Brightest", "Bright", "12 Tst"]
    assert cat.records["hip"].tolist() == [9, 7, 0]
    assert math.isnan(float(cat.records["ci"][2])) and float(cat.records["dist"][2]) == 0.0
    assert cat.find("alpha tst") == 1
    assert len(cat.positions_pc()) == 3 and np.isnan(cat.positions_pc()[2]).all()


@pytest.mark.parametrize("damage", ["magic", "version", "truncated", "header"])
def test_damaged_files_are_refused(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "stars.sbc"
    catalogue.write(path, _entries(), {"source": "test"}, 6.5)
    blob = bytearray(path.read_bytes())
    if damage == "magic":
        blob[:8] = b"NOTSTARS"
    elif damage == "version":
        struct.pack_into("<H", blob, 8, 99)
    elif damage == "truncated":
        del blob[-5:]
    else:
        blob[20:24] = b"\xff\xfe\xfd\xfc"
    path.write_bytes(bytes(blob))
    with pytest.raises(catalogue.CatalogueError):
        catalogue.read(path)
    with pytest.raises(catalogue.CatalogueError):
        catalogue.read(tmp_path / "missing.sbc")


HYG_HEADER = ('"id","hip","hd","hr","gl","bf","proper","ra","dec","dist","pmra","pmdec","rv","mag","absmag",'
              '"spect","ci","x","y","z","vx","vy","vz","rarad","decrad","pmrarad","pmdecrad","bayer","flam","con",'
              '"comp","comp_primary","base","lum","var","var_min","var_max"')


def _hyg_row(**f: str) -> str:
    cols = [c.strip('"') for c in HYG_HEADER.split(",")]
    return ",".join(f.get(c, "") for c in cols)


def test_converter_reads_hyg(tmp_path: Path) -> None:
    rows = [
        _hyg_row(id="0", proper="Sol", ra="0", dec="0", dist="0", mag="-26.7", ci="0.656"),
        _hyg_row(id="1", hip="32349", proper="Sirius", ra="6.752481", dec="-16.716116", dist="2.6371", mag="-1.44",
                 ci="0.009", bayer="Alp", con="CMa"),
        _hyg_row(id="2", hip="1", ra="0.00006", dec="1.089", dist="219.78", mag="9.1", ci="0.482"),
        _hyg_row(id="3", ra="12.0", dec="-30.0", dist="100000", mag="5.9", flam="61", con="Cyg"),
        _hyg_row(id="4", ra="3.0", dec="45.0", dist="50", mag="4.0", bayer="Alp-1", con="Cen"),
    ]
    src = tmp_path / "hyg.csv.gz"
    src.write_bytes(gzip.compress(("\n".join([HYG_HEADER] + rows) + "\n").encode()))
    out = tmp_path / "out.sbc"
    assert build_catalogue.main([str(src), "--out", str(out)]) == 0
    cat = catalogue.read(out)
    assert len(cat) == 3  # no Sun, nothing fainter than 6.5
    assert cat.label(0) == "Sirius" and float(cat.records["dist"][2]) == 0.0  # 100,000 pc: unknown
    assert cat.designations[0] == "Alpha CMa" and cat.designations[1] == "Alpha-1 Cen"
    assert cat.designations[2] == "61 Cyg"
    assert math.degrees(float(cat.records["ra"][0])) == pytest.approx(6.752481 * 15.0, abs=1e-4)
    pointer = tmp_path / "pointer.csv.gz"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    with pytest.raises(SystemExit):
        build_catalogue.main([str(pointer), "--out", str(out)])


def test_designations() -> None:
    assert build_catalogue.designation("Bet", "", "Ori") == "Beta Ori"
    assert build_catalogue.designation("", "", "Ori") == ""
    assert build_catalogue.designation("Alp", "1", "") == ""
