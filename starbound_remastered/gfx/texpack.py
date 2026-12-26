"""The high-resolution texture pack: pre-generated, GPU-compressed texture sets on disk.

The pack is optional (Debian: ``starbound-horizons-remastered-hd-textures``). It holds the same kind of
procedural textures the game bakes at runtime, generated offline by ``gfx/packgen.py`` at sizes and with
effects too slow for the game (8K, erosion, baked ambient occlusion, micro detail):

* ``ground``: the ten surface materials of ``gfx/materials.py`` (the landing pad's deck among them), 4096 px;
* ``detail``: tileable detail layers, loaded into two arrays:

  * close-up (``CLOSE_LAYERS``, 8192 px): ship, station, derelict, alien, Bastion and Quiet-touched hull
    plating, and asteroid rock. These are seen from a few metres, so they get the pixels;
  * globe (``GLOBE_LAYERS``, 4096 px): close-orbit surface detail for each kind of planet (layer = kind)
    and globe-scale detail for planets seen from space (layer 5 + kind).

  A pack made before a layer existed still works: the missing layer is filled from ``FALLBACK``.

Every texture set is two maps, both RGTC2 (BC5: two channels, 16 bytes per 4x4 block, sampled straight
from the compressed data by the GPU):

* ``lh``: R = albedo (0.5 = the surface's own colour), G = height;
* ``n``: the tangent-space normal's x and y (0.5 = flat).

That matches the baked ground materials' RGBA layout (R albedo, G height, BA normal), so the terrain shader
reads either. A smaller GPU uses the same files from a lower mip level: 4096 or 2048 instead of 8192.

Files (``<name>.sbtx``): an 8-byte magic, a little-endian u32 header length, a JSON header
``{"size", "levels", "maps": ["lh", "n"], "format": "rgtc2"}``, then for each map each mip level from the
largest down to 4x4 as rows of blocks. ``manifest.json`` lists the sets.

The pack is looked for in ``$SBH_TEXTURE_PACK``, ``<data dir>/textures`` and
``/usr/share/starbound-horizons-remastered/textures`` (on Windows: ``textures`` beside the game's program file).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import struct
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

MAGIC = b"SBTXPK1\n"
PACK_VERSION = 1
FORMAT = "rgtc2"
MAPS = ("lh", "n")
SYSTEM_DIR = Path("/usr/share/starbound-horizons-remastered/textures")
GROUND_SIZE = 4096
DETAIL_SIZE = 8192  # the close-up layers
GLOBE_SIZE = 4096
#: Every detail set the generator makes; the number is its generator layer (``packgen.DETAIL_BAKE_FS``).
DETAIL_LAYERS = ("hull_ship", "hull_station", "rock_stone", "rock_pitted",
                 "planet_rocky", "planet_desert", "planet_oceanic", "planet_volcanic", "planet_frozen",
                 "orbit_rocky", "orbit_desert", "orbit_oceanic", "orbit_volcanic", "orbit_frozen", "orbit_gaseous",
                 "hull_derelict", "hull_alien", "hull_bastion", "hull_quiet")
DETAIL_INDEX = {name: i for i, name in enumerate(DETAIL_LAYERS)}
#: The close-up array, in order: MESH_FS and ROCK_FS index it with these numbers.
CLOSE_LAYERS = ("hull_ship", "hull_station", "rock_stone", "rock_pitted",
                "hull_derelict", "hull_alien", "hull_bastion", "hull_quiet")
CLOSE_INDEX = {name: i for i, name in enumerate(CLOSE_LAYERS)}
#: The globe array, in order: PLANET_FS reads ``planet_*`` at layer kind and ``orbit_*`` at 5 + kind.
GLOBE_LAYERS = ("planet_rocky", "planet_desert", "planet_oceanic", "planet_volcanic", "planet_frozen",
                "orbit_rocky", "orbit_desert", "orbit_oceanic", "orbit_volcanic", "orbit_frozen", "orbit_gaseous")
GLOBE_INDEX = {name: i for i, name in enumerate(GLOBE_LAYERS)}
#: Layers added after the first packs shipped, and what stands in for them in an older pack.
FALLBACK = {"hull_derelict": "hull_station", "hull_alien": "hull_ship", "hull_bastion": "hull_station",
            "hull_quiet": "hull_station"}
CHUNK = 4 << 20  # bytes uploaded per step
FIRST_SIZE = 1024  # a stream's textures come into use at this size, then sharpen as the larger levels arrive


# Block compression (numpy) -------------------------------------------------------------------------------
_CODE = np.array([1, 7, 6, 5, 4, 3, 2, 0], np.uint64)  # linear step 0 (min) .. 7 (max) -> BC4 index


def bc4_encode(channel: np.ndarray) -> np.ndarray:
    """One channel (float 0-1, H x W, multiples of 4) -> BC4 blocks, (H/4 * W/4, 8) uint8, row-major.

    Endpoints are the block's max and min (the 8-value mode), indices the nearest of the 8 levels."""
    h, w = channel.shape
    v = np.clip(channel, 0.0, 1.0).astype(np.float32) * 255.0
    blocks = v.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16)
    hi = np.round(blocks.max(axis=1)).astype(np.uint8)
    lo = np.round(blocks.min(axis=1)).astype(np.uint8)
    flat = hi == lo
    lo = np.where(flat & (lo > 0), lo - 1, lo)  # keep r0 > r1 (the 8-value mode)
    hi = np.where(flat & (lo == hi), np.minimum(hi.astype(np.int16) + 1, 255).astype(np.uint8), hi)
    span = np.maximum(hi.astype(np.float32) - lo.astype(np.float32), 1e-6)
    steps = np.clip(np.round((blocks - lo[:, None]) / span[:, None] * 7.0), 0, 7).astype(np.int64)
    codes = _CODE[steps]
    bits = np.zeros(len(blocks), np.uint64)
    for i in range(16):
        bits |= codes[:, i] << np.uint64(3 * i)
    out = np.empty((len(blocks), 8), np.uint8)
    out[:, 0] = hi
    out[:, 1] = lo
    for b in range(6):
        out[:, 2 + b] = ((bits >> np.uint64(8 * b)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def bc5_encode(r: np.ndarray, g: np.ndarray) -> bytes:
    """Two channels (float 0-1, same shape) -> RGTC2 data, blocks in row-major order."""
    return np.concatenate([bc4_encode(r), bc4_encode(g)], axis=1).tobytes()


def bc4_decode(blocks: np.ndarray, h: int, w: int) -> np.ndarray:
    """BC4 blocks (N, 8) uint8 -> H x W uint8 (the GPU's 8-value and 6-value modes)."""
    r0 = blocks[:, 0].astype(np.int32)
    r1 = blocks[:, 1].astype(np.int32)
    bits = np.zeros(len(blocks), np.uint64)
    for b in range(6):
        bits |= blocks[:, 2 + b].astype(np.uint64) << np.uint64(8 * b)
    idx = np.stack([((bits >> np.uint64(3 * i)) & np.uint64(7)).astype(np.int32) for i in range(16)], axis=1)
    pal = np.zeros((len(blocks), 8), np.int32)
    pal[:, 0], pal[:, 1] = r0, r1
    eight = r0 > r1
    for k in range(1, 7):
        pal[:, k + 1] = np.where(eight, ((7 - k) * r0 + k * r1) // 7, 0)
    for k in range(1, 5):
        pal[:, k + 1] = np.where(eight, pal[:, k + 1], ((5 - k) * r0 + k * r1) // 5)
    pal[:, 6] = np.where(eight, pal[:, 6], 0)
    pal[:, 7] = np.where(eight, pal[:, 7], 255)
    texels = np.take_along_axis(pal, idx, axis=1).astype(np.uint8)
    return texels.reshape(h // 4, w // 4, 4, 4).transpose(0, 2, 1, 3).reshape(h, w)


def bc5_decode(data: bytes, size: int) -> tuple[np.ndarray, np.ndarray]:
    blocks = np.frombuffer(data, np.uint8).reshape(-1, 16)
    return bc4_decode(blocks[:, :8], size, size), bc4_decode(blocks[:, 8:], size, size)


def downsample(x: np.ndarray) -> np.ndarray:
    """Half size, 2x2 box filter."""
    h, w = x.shape
    return x.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3), dtype=np.float32)


def mip_levels(size: int) -> int:
    levels, s = 1, size
    while s > 4:
        s //= 2
        levels += 1
    return levels


def level_size(size: int, level: int) -> int:
    return max(4, size >> level)


def level_bytes(size: int, level: int) -> int:
    s = level_size(size, level)
    return (s // 4) * (s // 4) * 16


# Files ---------------------------------------------------------------------------------------------------
def write_set(path: Path, maps: dict[str, tuple[np.ndarray, np.ndarray]], meta: dict | None = None) -> int:
    """Write a texture set: ``maps["lh"]`` and ``maps["n"]``, each two float 0-1 channels at full size.
    Mip levels are box-filtered down to 4x4. Atomic (a temporary file, then a rename). Returns bytes."""
    size = maps["lh"][0].shape[0]
    levels = mip_levels(size)
    header = {"version": PACK_VERSION, "size": size, "levels": levels, "maps": list(MAPS), "format": FORMAT,
              **(meta or {})}
    raw = json.dumps(header, sort_keys=True).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    total = 0
    with open(tmp, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(raw)) + raw)
        for name in MAPS:
            a, b = maps[name]
            for level in range(levels):
                if level:
                    a, b = downsample(a), downsample(b)
                data = bc5_encode(a, b)
                f.write(data)
                total += len(data)
    tmp.replace(path)
    return total


@dataclass
class SetFile:
    path: Path
    size: int
    levels: int
    offset: int  # where the block data starts
    meta: dict = field(default_factory=dict, repr=False)  # the header (name, group, generator...)

    @classmethod
    def open(cls, path: Path) -> "SetFile":
        with open(path, "rb") as f:
            head = f.read(12)
            if head[:8] != MAGIC:
                raise ValueError(f"{path} is not a texture pack file")
            (n,) = struct.unpack("<I", head[8:12])
            header = json.loads(f.read(n))
        if header.get("format") != FORMAT or tuple(header.get("maps", ())) != MAPS:
            raise ValueError(f"{path}: unsupported texture format")
        size, levels = int(header["size"]), int(header["levels"])
        self = cls(path, size, levels, 12 + n, header)
        expected = self.offset + 2 * sum(level_bytes(size, i) for i in range(levels))
        if path.stat().st_size != expected:
            raise ValueError(f"{path}: truncated ({path.stat().st_size} of {expected} bytes)")
        return self

    def where(self, map_index: int, level: int) -> int:
        per_map = sum(level_bytes(self.size, i) for i in range(self.levels))
        return self.offset + map_index * per_map + sum(level_bytes(self.size, i) for i in range(level))

    def read_level(self, map_index: int, level: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(self.where(map_index, level))
            return f.read(level_bytes(self.size, level))


# The pack ------------------------------------------------------------------------------------------------
@dataclass
class Pack:
    root: Path
    ground: dict[str, SetFile]
    detail: dict[str, SetFile]

    def sets_for(self, names: tuple[str, ...]) -> list[SetFile] | None:
        """The sets for an array's layers, in order (older packs: ``FALLBACK`` stands in), or ``None`` if
        one is missing."""
        out = []
        for name in names:
            sf = self.detail.get(name) or self.detail.get(FALLBACK.get(name, ""))
            if sf is None:
                return None
            out.append(sf)
        return out

    @property
    def complete_detail(self) -> bool:
        return self.sets_for(CLOSE_LAYERS) is not None and self.sets_for(GLOBE_LAYERS) is not None


def search_dirs(data_dir: Path | None = None) -> list[Path]:
    dirs = []
    env = os.environ.get("SBH_TEXTURE_PACK")
    if env:
        dirs.append(Path(env))
    if data_dir is not None:
        dirs.append(Path(data_dir) / "textures")
    if getattr(sys, "frozen", False):  # the packaged Windows game
        dirs.append(Path(sys.executable).parent / "textures")
    dirs.append(SYSTEM_DIR)
    return dirs


def load_pack(root: Path) -> Pack | None:
    manifest = root / "manifest.json"
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text())
        if int(data.get("version", 0)) != PACK_VERSION:
            log.warning("Texture pack in %s is version %s; this game reads version %s", root, data.get("version"),
                        PACK_VERSION)
            return None
        sets = {"ground": {}, "detail": {}}
        for group in sets:
            for name, rel in data.get(group, {}).items():
                try:
                    sets[group][name] = SetFile.open(root / rel)
                except (OSError, ValueError) as error:
                    log.warning("Texture pack: skipping %s: %s", rel, error)
        return Pack(root, sets["ground"], sets["detail"])
    except (OSError, ValueError, TypeError) as error:
        log.warning("Texture pack in %s is unreadable: %s", root, error)
        return None


_found: dict[Any, Pack | None] = {}
_data_dir: Path | None = None


def set_data_dir(data_dir: Path | None) -> None:
    """The game's data folder, where a pack may also be (``<data dir>/textures``)."""
    global _data_dir
    _data_dir = Path(data_dir) if data_dir is not None else None


def find(data_dir: Path | None = None) -> Pack | None:
    """The installed pack (searched once per data folder), or ``None``."""
    data_dir = data_dir if data_dir is not None else _data_dir
    key = (str(data_dir), os.environ.get("SBH_TEXTURE_PACK"))
    if key not in _found:
        pack = None
        for root in search_dirs(data_dir):
            pack = load_pack(root)
            if pack is not None:
                log.info("High-resolution texture pack: %s (%d ground materials, %d detail layers)", root,
                         len(pack.ground), len(pack.detail))
                break
        _found[key] = pack
    return _found[key]


def forget() -> None:
    _found.clear()


# Sizes ---------------------------------------------------------------------------------------------------
def fit(size: int, vram_mb: int) -> int:
    """``size``, or the largest that leaves the GPU's memory mostly free (0: unknown, no limit). The whole pack takes
    about 2.1 GB with 8K close-up layers, 1 GB at 4K and 0.3 GB at 2K; running out makes a game stutter badly."""
    if 0 < vram_mb < 7000:
        size = min(size, 4096)
    if 0 < vram_mb < 3500:
        size = min(size, 2048)
    return size


def ground_size(quality: str, integrated: bool, vram_mb: int = 0) -> int:
    """Pack ground materials to load: 4K on high or ultra with a discrete GPU (or ultra on an integrated
    one), else 2K. (Packs from before 1.3 hold 8K ground; it loads from the 4K level.)"""
    if quality in ("high", "ultra") and not integrated or quality == "ultra":
        return fit(4096, vram_mb)
    return 2048


def detail_size(quality: str, integrated: bool, vram_mb: int = 0) -> int:
    """The close-up layers: 8K on ultra with a discrete GPU, 4K on high, 2K on medium, 1K on low."""
    if quality == "ultra" and not integrated:
        return fit(8192, vram_mb)
    if quality in ("high", "ultra") and not integrated:
        return fit(4096, vram_mb)
    return 2048 if quality != "low" else 1024


def globe_size(quality: str, integrated: bool, vram_mb: int = 0) -> int:
    """The planet layers: 4K on high or ultra with a discrete GPU, else 2K (1K on low)."""
    if quality in ("high", "ultra") and not integrated:
        return fit(4096, vram_mb)
    return 2048 if quality != "low" else 1024


# Streaming into the GPU ----------------------------------------------------------------------------------
class _Reader(threading.Thread):
    """Reads ``(set, map, level)`` pieces in order into a bounded queue, off the main thread."""

    def __init__(self, pieces: list[tuple[SetFile, int, int]]) -> None:
        super().__init__(daemon=True, name="texpack-reader")
        self.pieces = pieces
        self.queue: queue.Queue = queue.Queue(maxsize=8)
        self.stop = threading.Event()

    def run(self) -> None:
        try:
            for sf, m, level in self.pieces:
                with open(sf.path, "rb") as f:
                    f.seek(sf.where(m, level))
                    left = level_bytes(sf.size, level)
                    row = (level_size(sf.size, level) // 4) * 16  # bytes per row of blocks
                    step = max(row, CHUNK // row * row)
                    while left > 0 and not self.stop.is_set():
                        data = f.read(min(step, left))
                        if not data:
                            raise OSError(f"{sf.path}: short read")
                        left -= len(data)
                        self.queue.put(data)
                if self.stop.is_set():
                    return
        except Exception as error:  # noqa: BLE001 - handed to the main thread
            self.queue.put(error)


def stream(arrays: tuple[Any, Any], sets: list[SetFile], size: int, ready: Callable[[int], None]) -> Iterator[float]:
    """A bakery job: fill ``arrays`` (lh, n: :class:`~starbound_remastered.gfx.gltex.CompressedArray`, layer i
    from ``sets[i]``) with the levels from ``size`` down, a chunk per step, the smallest level first.

    Calls ``ready(level)`` each time the arrays can be sampled from a sharper level: first at ``FIRST_SIZE``
    (under a tenth of a second's reading), last at level 0. Raises on a bad file or a refused upload."""
    jobs = []  # (layer, set, map, file level, array level)
    levels = arrays[0].levels
    for lvl in reversed(range(levels)):
        for m in range(2):
            for layer, sf in enumerate(sets):
                skip = mip_levels(sf.size) - mip_levels(size)  # the file's levels above the size wanted
                if skip < 0:
                    raise ValueError(f"{sf.path} is {sf.size} px, smaller than the {size} px asked for")
                jobs.append((layer, sf, m, skip + lvl, lvl))
    reader = _Reader([(sf, m, level) for _, sf, m, level, _ in jobs])
    reader.start()
    try:
        for layer, sf, m, level, dst_level in jobs:
            s = level_size(sf.size, level)
            row = (s // 4) * 16
            last = layer == len(sets) - 1
            y = 0
            while y < s:
                item = reader.queue.get()
                if isinstance(item, Exception):
                    raise item
                rows = len(item) // row * 4
                arrays[m].write(dst_level, layer, y, rows, item, verify=last and y + rows >= s)
                y += rows
                yield len(item) * 0.05
            if last and m == 1 and level_size(size, dst_level) >= min(FIRST_SIZE, size):
                for array in arrays:
                    array.check()
                    array.set_base_level(dst_level)
                    if dst_level == 0:
                        array.finish()
                ready(dst_level)
    finally:
        reader.stop.set()
        while reader.is_alive():
            try:
                reader.queue.get_nowait()
            except queue.Empty:
                reader.join(0.05)


def active(config: Any) -> Pack | None:
    """The pack to use now: installed, switched on in the settings, and loadable on this GPU."""
    if not getattr(config, "hd_textures", True):
        return None
    pack = find()
    if pack is None:
        return None
    from starbound_remastered.gfx import gltex

    return pack if gltex.available() else None
