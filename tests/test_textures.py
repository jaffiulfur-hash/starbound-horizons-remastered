"""Baked textures: resolution rules, material mapping, and (with a GPU) seamless tiling and map upgrades."""

from __future__ import annotations

import pytest

from starbound_remastered.content.biomes import BIOME_LIST, BIOMES
from starbound_remastered.core import gpu
from starbound_remastered.gfx import bake, materials, planetmaps
from starbound_remastered.sim.surface.tiles import Tile


# --- Rules (no GPU) ------------------------------------------------------------------------------------
def test_integrated_gpus_are_recognised() -> None:
    assert gpu.is_integrated("Mesa Intel(R) Graphics (RPL-S)")
    assert gpu.is_integrated("AMD Radeon(TM) Graphics (radeonsi, rembrandt)")
    assert gpu.is_integrated("llvmpipe (LLVM 19.1.7, 256 bits)")
    assert not gpu.is_integrated("NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2")
    assert not gpu.is_integrated("AMD Radeon RX 7800 XT (radeonsi, navi32)")
    assert not gpu.is_integrated("Intel(R) Arc(TM) A770 Graphics")


def test_bake_sizes_follow_quality_and_gpu() -> None:
    assert bake.max_size("high") == 4096
    assert bake.max_size("high", integrated=True) == 2048
    assert bake.max_size("ultra", integrated=True) == 4096
    assert bake.max_size("low") == 2048


def test_planet_maps_match_screen_size() -> None:
    assert planetmaps.wanted_size(10, "high") == planetmaps.MIN_SIZE
    assert planetmaps.wanted_size(300, "high") == 1024
    assert planetmaps.wanted_size(5000, "high") == 4096
    assert planetmaps.wanted_size(5000, "high", integrated=True) == 2048
    assert planetmaps.wanted_size(5000, "low") == 2048
    # Every tier is a power of two, so tiles and mipmaps divide evenly.
    for px in (1, 50, 129, 600, 1500, 1e6):
        size = planetmaps.wanted_size(px, "ultra")
        assert size & (size - 1) == 0


def test_noise_octaves_grow_with_resolution() -> None:
    sizes = [256, 512, 1024, 2048, 4096]
    octaves = [planetmaps.octaves_for(s) for s in sizes]
    assert octaves == sorted(octaves) and octaves[0] >= 5 and octaves[-1] <= 11


def test_every_tile_of_every_biome_has_a_material() -> None:
    for biome in BIOME_LIST:
        for tile in Tile:
            m = materials.tile_material(tile, biome)
            assert 0 <= m < len(materials.MATERIALS)
    assert materials.tile_material(Tile.PAD, BIOMES["dune_sea"]) == materials.INDEX["metal"]
    assert materials.tile_material(Tile.ROCK, BIOMES["ice_sheet"]) == materials.ROCK
    assert materials.tile_material(Tile.GROUND, BIOMES["dune_sea"]) == materials.INDEX["sand"]
    assert materials.tile_material(Tile.GROUND, BIOMES["ice_sheet"]) == materials.INDEX["snow"]
    assert materials.tile_material(Tile.GROUND, BIOMES["salt_flats"]) == materials.INDEX["crust"]
    # Impact craters on a rocky world are bare ground; on a volcanic one they are lava rock.
    assert materials.tile_material(Tile.CRATER, BIOMES["barren_plains"]) == materials.INDEX["regolith"]
    assert materials.tile_material(Tile.CRATER, BIOMES["lava_fields"]) == materials.INDEX["basalt"]


def test_terrain_model_lists_its_materials() -> None:
    from starbound_remastered.gfx.terrain import TerrainModel
    from starbound_remastered.sim.surface.generator import generate_surface
    from starbound_remastered.sim.universe.planets import generate_profile

    profile = generate_profile(15, 40, "large", "G", 400.0)
    surface = generate_surface(profile, 15, "w15", 0, size=64)
    model = TerrainModel(surface, 15)
    model.prepare()
    used = set(model.t_material)
    assert used <= set(model.materials)
    assert materials.ROCK in model.materials  # steep slopes always need rock
    assert len(model.materials) <= materials.MAX_LAYERS


# --- GPU -----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


def test_materials_tile_seamlessly(ctx) -> None:  # type: ignore[no-untyped-def]
    bakery = bake.Bakery(ctx)
    bank = materials.MaterialBank(ctx, bakery, "low")
    mats = list(range(len(materials.MATERIALS)))
    mset = materials.MaterialSet(bank, mats, 4242)
    size = mset.size
    data = mset.array.read()
    layer_bytes = size * size * 4
    for i, m in enumerate(mats):
        layer = data[i * layer_bytes:(i + 1) * layer_bytes]

        def height(x: int, y: int) -> int:
            return layer[(y * size + x) * 4 + 1]

        inner = sum(abs(height(x, y) - height(x + 1, y)) for y in range(size) for x in range(0, size - 1, 7))
        inner /= size * len(range(0, size - 1, 7))
        seam_x = sum(abs(height(size - 1, y) - height(0, y)) for y in range(size)) / size
        seam_y = sum(abs(height(x, size - 1) - height(x, 0)) for x in range(size)) / size
        name = materials.MATERIALS[m].name
        # Across the wrap the height changes no more than between neighbours inside the texture.
        assert seam_x <= inner * 2.5 + 2, f"{name}: horizontal seam {seam_x:.1f} vs {inner:.1f}"
        assert seam_y <= inner * 2.5 + 2, f"{name}: vertical seam {seam_y:.1f} vs {inner:.1f}"
    mset.release()
    bank.release()


def test_planet_maps_upgrade_and_stay_in_budget(ctx) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx.renderer import planet_params
    from starbound_remastered.sim.universe.planets import generate_profile

    fbo = ctx.simple_framebuffer((8, 8))
    fbo.use()
    bakery = bake.Bakery(ctx)
    atlas = planetmaps.PlanetAtlas(ctx, bakery, "low")
    profile = generate_profile(81, 40, "medium", "G", 400.0)
    params = planet_params(profile, 81)
    maps = atlas.get(params, 81, False, px_radius=5.0)
    assert maps.size == planetmaps.MIN_SIZE and maps.albedo is not None
    # Drawn large: a sharper bake is queued and replaces the small one once the bakery finishes it.
    atlas.get(params, 81, False, px_radius=600.0)
    assert bakery.jobs
    for _ in range(5000):
        if not bakery.jobs:
            break
        bakery.step(deadline_ms=1000.0)
    assert atlas.get(params, 81, False, px_radius=600.0).size == 1024
    # Many worlds: least recently drawn ones are evicted to stay within the budget.
    atlas.quality = "low"
    budget = atlas.budget
    for seed in range(200, 260):
        p = generate_profile(seed, 40, "medium", "G", 400.0)
        atlas.get(planet_params(p, seed), seed, False, px_radius=5.0)
    assert atlas.used_bytes() <= budget
    atlas.release()
    bakery.release()


def test_ground_filtering_follows_quality() -> None:
    assert materials.anisotropy("low", integrated=False) == 1.0
    assert materials.anisotropy("high", integrated=True) == 4.0
    assert materials.anisotropy("ultra", integrated=False) == 8.0
