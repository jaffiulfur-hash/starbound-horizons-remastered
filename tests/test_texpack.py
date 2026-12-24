"""The high-resolution texture pack: block compression, the file format, finding the pack, the size tiers,
and (with a GPU) generating a small pack and loading it into the ground materials and the detail layers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from starbound_remastered.gfx import bake, materials, texpack


@pytest.fixture(autouse=True)
def _fresh_pack_search(monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("SBH_TEXTURE_PACK", raising=False)
    monkeypatch.setattr(texpack, "SYSTEM_DIR", Path("/nonexistent/sbh-textures"))
    texpack.forget()
    yield
    texpack.forget()
    texpack.set_data_dir(None)


def smooth_field(size: int, seed: int) -> np.ndarray:
    x = np.linspace(0, 2 * np.pi, size, endpoint=False, dtype=np.float32)
    return (0.5 + 0.25 * np.sin(np.add.outer(x * 3, x * 2) + seed) + 0.2 * np.cos(np.add.outer(x * 7, -x * 5))).astype(np.float32)


# --- Compression and files (no GPU) ---------------------------------------------------------------------
def block_bound(x: np.ndarray) -> np.ndarray:
    """The most a BC4 block can be off: half a palette step (an eighth of a 7-step range), plus rounding."""
    n = x.shape[0] // 4
    blocks = x.reshape(n, 4, n, 4)
    span = blocks.max(axis=(1, 3)) - blocks.min(axis=(1, 3))
    return np.repeat(np.repeat(span / 14 + 1.5 / 255, 4, axis=0), 4, axis=1)


def test_bc5_round_trip_is_within_the_format_limits_and_flat_blocks_are_exact() -> None:
    a, b = smooth_field(64, 1), smooth_field(64, 2)
    ra, rb = texpack.bc5_decode(texpack.bc5_encode(a, b), 64)
    assert np.all(np.abs(ra / 255.0 - a) <= block_bound(a))
    assert np.all(np.abs(rb / 255.0 - b) <= block_bound(b))
    flat = np.full((8, 8), 0.5, np.float32)
    fa, _ = texpack.bc5_decode(texpack.bc5_encode(flat, flat), 8)
    assert np.all(np.abs(fa.astype(int) - 128) <= 1)
    for value in (0.0, 1.0):
        edge = np.full((4, 4), value, np.float32)
        ea, _ = texpack.bc5_decode(texpack.bc5_encode(edge, edge), 4)
        assert np.all(ea == round(value * 255))


def test_sets_are_written_with_every_mip_level_and_read_back(tmp_path: Path) -> None:
    a, b = smooth_field(64, 3), smooth_field(64, 4)
    path = tmp_path / "ground" / "rock.sbtx"
    written = texpack.write_set(path, {"lh": (a, b), "n": (b, a)}, {"name": "rock"})
    sf = texpack.SetFile.open(path)
    assert sf.size == 64 and sf.levels == texpack.mip_levels(64) == 5  # 64 .. 4
    assert written == 2 * sum(texpack.level_bytes(64, i) for i in range(5))
    half = texpack.downsample(a)
    la, lb = texpack.bc5_decode(sf.read_level(0, 1), 32)
    assert np.all(np.abs(la / 255.0 - half) <= block_bound(half))
    na, _ = texpack.bc5_decode(sf.read_level(1, 0), 64)
    assert np.all(np.abs(na / 255.0 - b) <= block_bound(b))
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="truncated"):
        texpack.SetFile.open(path)


def write_pack(root: Path, size: int = 16, version: int = texpack.PACK_VERSION) -> None:
    field = smooth_field(size, 5)
    manifest = {"version": version, "ground": {}, "detail": {}}
    for m in materials.MATERIALS:
        manifest["ground"][m.name] = f"ground/{m.name}.sbtx"
        texpack.write_set(root / "ground" / f"{m.name}.sbtx", {"lh": (field, field), "n": (field, field)})
    for name in texpack.DETAIL_LAYERS:
        manifest["detail"][name] = f"detail/{name}.sbtx"
        texpack.write_set(root / "detail" / f"{name}.sbtx", {"lh": (field, field), "n": (field, field)})
    (root / "manifest.json").write_text(json.dumps(manifest))


def test_the_pack_is_found_in_the_data_folder_or_by_environment(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    assert texpack.find(tmp_path) is None
    write_pack(tmp_path / "textures")
    texpack.forget()
    pack = texpack.find(tmp_path)
    assert pack is not None and pack.complete_detail and len(pack.ground) == len(materials.MATERIALS)
    other = tmp_path / "elsewhere"
    write_pack(other)
    monkeypatch.setenv("SBH_TEXTURE_PACK", str(other))
    texpack.forget()
    assert texpack.find(tmp_path).root == other  # the environment comes first


def test_a_pack_of_another_version_or_with_broken_files_is_not_used(tmp_path: Path) -> None:
    write_pack(tmp_path / "textures", version=texpack.PACK_VERSION + 1)
    assert texpack.find(tmp_path) is None
    texpack.forget()
    write_pack(tmp_path / "textures")
    (tmp_path / "textures" / "detail" / "hull_ship.sbtx").write_bytes(b"junk")
    pack = texpack.find(tmp_path)
    assert pack is not None and not pack.complete_detail and "hull_ship" not in pack.detail


def test_sizes_follow_quality_and_gpu() -> None:
    assert texpack.ground_size("ultra", False) == 4096
    assert texpack.ground_size("ultra", True) == 4096
    assert texpack.ground_size("high", False) == 4096
    assert texpack.ground_size("high", True) == 2048
    assert texpack.ground_size("low", False) == 2048
    assert texpack.detail_size("ultra", False) == 8192  # close-up hulls and rock: 8K on ultra
    assert texpack.detail_size("ultra", True) == 2048
    assert texpack.detail_size("high", False) == 4096
    assert texpack.detail_size("medium", False) == 2048
    assert texpack.detail_size("low", True) == 1024
    assert texpack.globe_size("ultra", False) == 4096
    assert texpack.globe_size("medium", False) == 2048


def test_an_older_pack_without_the_new_layers_still_loads(tmp_path: Path) -> None:
    write_pack(tmp_path / "textures")
    for name in texpack.FALLBACK:
        (tmp_path / "textures" / "detail" / f"{name}.sbtx").unlink()
    pack = texpack.find(tmp_path)
    assert pack is not None and pack.complete_detail
    sets = pack.sets_for(texpack.CLOSE_LAYERS)
    assert sets[texpack.CLOSE_INDEX["hull_derelict"]] is pack.detail["hull_station"]
    assert sets[texpack.CLOSE_INDEX["hull_alien"]] is pack.detail["hull_ship"]


def test_the_setting_switches_the_pack_off() -> None:
    from starbound_remastered.core.config import DisplayConfig

    cfg = DisplayConfig()
    assert cfg.hd_textures
    cfg.hd_textures = False
    assert texpack.active(cfg) is None


# --- With a GPU ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    from starbound_remastered.gfx import gltex

    gltex.reset()
    if not gltex.available():
        pytest.skip("compressed textures unavailable")
    yield context
    gltex.reset()
    context.release()


@pytest.fixture(scope="module")
def small_pack(ctx, tmp_path_factory):  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx import packgen

    root = tmp_path_factory.mktemp("pack")
    gen = packgen.Generator(ctx)
    manifest = {"version": texpack.PACK_VERSION, "ground": {}, "detail": {}}
    for m in materials.MATERIALS:
        manifest["ground"][m.name] = f"ground/{m.name}.sbtx"
        texpack.write_set(root / "ground" / f"{m.name}.sbtx", gen.ground_set(m.name, 64))
    for name in texpack.DETAIL_LAYERS:
        manifest["detail"][name] = f"detail/{name}.sbtx"
        texpack.write_set(root / "detail" / f"{name}.sbtx", gen.detail_set(name, 64))
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_generated_sets_tile_and_have_sane_normals(ctx) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx import packgen

    gen = packgen.Generator(ctx)
    for maker, name in ((gen.ground_set, "rock"), (gen.detail_set, "hull_ship"), (gen.detail_set, "planet_rocky")):
        maps = maker(name, 128)
        L, H = maps["lh"]
        nx, ny = maps["n"]
        assert 0.0 <= L.min() and L.max() <= 1.0 and H.std() > 0.01, name
        inner = np.abs(np.diff(H, axis=1)).mean()
        assert np.abs(H[:, -1] - H[:, 0]).mean() <= inner * 3 + 0.01, f"{name}: seam across x"
        assert np.abs(H[-1, :] - H[0, :]).mean() <= inner * 3 + 0.01, f"{name}: seam across y"
        assert 0.0 <= nx.min() and nx.max() <= 1.0 and abs(float(nx.mean()) - 0.5) < 0.1, name


def run_bakery(bakery) -> None:  # type: ignore[no-untyped-def]
    for _ in range(5000):
        if not bakery.jobs:
            break
        bakery.step(deadline_ms=1000.0)


def test_a_pack_coarser_than_the_bake_is_not_used(ctx, small_pack) -> None:  # type: ignore[no-untyped-def]
    screen = ctx.simple_framebuffer((8, 8))
    screen.use()
    bakery = bake.Bakery(ctx)
    bank = materials.MaterialBank(ctx, bakery, "low")
    bank.pack = texpack.load_pack(small_pack)  # 64 px, against a 2048 px bake
    mset = materials.MaterialSet(bank, [materials.ROCK], 3)
    run_bakery(bakery)
    assert mset.pack is None and mset.size == bake.max_size("low")
    mset.release()
    bank.release()
    bakery.release()


def test_ground_materials_load_from_the_pack(ctx, small_pack, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(bake, "max_size", lambda quality, integrated=False: 32)  # the test pack is "sharper"
    pack = texpack.load_pack(small_pack)
    screen = ctx.simple_framebuffer((8, 8))  # the bakery hands the frame back to what was bound, as in game
    screen.use()
    bakery = bake.Bakery(ctx)
    bank = materials.MaterialBank(ctx, bakery, "high")
    bank.pack = pack
    layers = [materials.INDEX["sand"], materials.ROCK]
    mset = materials.MaterialSet(bank, layers, 99)
    assert mset.pack is None and mset.size == materials.FIRST_SIZE  # baked small first, at once
    for _ in range(2000):
        if not bakery.jobs:
            break
        bakery.step(deadline_ms=1000.0)
    assert mset.pack is not None and mset.size == 64  # the pack's (tiny) size: never more than it has
    assert mset.pack[0].layers == 2 and mset.pack[0].levels == texpack.mip_levels(64)
    mset.release()
    assert mset.pack is None
    bank.release()
    bakery.release()


def test_a_pack_file_that_breaks_while_loading_falls_back_to_baking(ctx, small_pack, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import shutil

    monkeypatch.setattr(bake, "max_size", lambda quality, integrated=False: 32)

    broken = tmp_path / "broken"
    shutil.copytree(small_pack, broken)
    pack = texpack.load_pack(broken)  # checked and opened while whole...
    sand = broken / "ground" / "sand.sbtx"
    sand.write_bytes(sand.read_bytes()[:300])  # ...then cut short before its maps are read
    screen = ctx.simple_framebuffer((8, 8))
    screen.use()
    bakery = bake.Bakery(ctx)
    bank = materials.MaterialBank(ctx, bakery, "low")
    bank.pack = pack
    mset = materials.MaterialSet(bank, [materials.INDEX["sand"]], 5)
    for _ in range(5000):
        if not bakery.jobs:
            break
        bakery.step(deadline_ms=1000.0)
    assert mset.pack is None  # nothing half-loaded is used
    assert mset.array is not None and mset.size == materials.FIRST_SIZE  # the bake stays in use
    mset.release()
    bank.release()
    bakery.release()


def test_the_renderer_loads_the_detail_layers(ctx, small_pack, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.core.config import DisplayConfig
    from starbound_remastered.gfx.renderer import Renderer

    monkeypatch.setenv("SBH_TEXTURE_PACK", str(small_pack))
    texpack.forget()
    fbo = ctx.simple_framebuffer((8, 8))
    fbo.use()
    cfg = DisplayConfig()
    r = Renderer(ctx, cfg)  # compiles every shader, the texture-pack paths included
    try:
        assert not r.detail.bind(cfg) and not r.globe.bind(cfg)  # loading starts
        for _ in range(2000):
            if not r.bakery.jobs:
                break
            r.bakery.step(deadline_ms=1000.0)
        assert r.detail.bind(cfg) and r.detail.size == 64
        assert r.detail.arrays[0].layers == len(texpack.CLOSE_LAYERS)
        assert r.globe.bind(cfg) and r.globe.arrays[0].layers == len(texpack.GLOBE_LAYERS)
        cfg.hd_textures = False
        assert not r.detail.bind(cfg) and r.detail.arrays is None  # switched off: memory given back
        assert not r.globe.bind(cfg) and r.globe.arrays is None
    finally:
        r.release()


def test_the_setting_is_saved_and_loaded(tmp_path: Path) -> None:
    from starbound_remastered.core.config import config_path, load_config, save_config
    from starbound_remastered.platform import current

    cfg = load_config(config_path(tmp_path), current())
    cfg.display.hd_textures = False
    save_config(cfg, config_path(tmp_path))
    assert load_config(config_path(tmp_path), current()).display.hd_textures is False


def test_layers_follow_the_shader_indexing():
    """PLANET_FS reads the globe array's ``planet_*`` at layer kind and ``orbit_*`` at 5 + kind; MESH_FS reads
    the close-up array's hull plating by ``meshes.PANELS`` code, ROCK_FS the rock at 2 and 3."""
    from starbound_remastered.gfx import meshes
    from starbound_remastered.gfx.renderer import PLANET_KINDS

    for kind, k in PLANET_KINDS.items():
        assert texpack.GLOBE_INDEX[f"orbit_{kind}"] == 5 + k
        if kind != "gaseous":
            assert texpack.GLOBE_INDEX[f"planet_{kind}"] == k
    # MESH_FS: pk <= 1 -> 0, pk == 2 -> 1, else pk + 1.
    hulls = {"ship": "hull_ship", "hostile": "hull_ship", "station": "hull_station", "derelict": "hull_derelict",
             "alien": "hull_alien", "bastion": "hull_bastion", "quiet": "hull_quiet"}
    for code, name in hulls.items():
        pk = int(meshes.PANELS[code] + 0.5)
        assert texpack.CLOSE_INDEX[name] == (0 if pk <= 1 else 1 if pk == 2 else pk + 1), code
    assert texpack.CLOSE_INDEX["rock_stone"] == 2 and texpack.CLOSE_INDEX["rock_pitted"] == 3
    assert set(texpack.CLOSE_LAYERS) | set(texpack.GLOBE_LAYERS) == set(texpack.DETAIL_LAYERS)
    assert len(texpack.DETAIL_LAYERS) == 19


def test_story_places_get_their_plating() -> None:
    """The Bastion, Sable's silent wreck, the silent fleet and the dead zone are found from the story."""
    from starbound_remastered.gfx.space import DEAD_ZONE_WRECKS, SpaceView
    from starbound_remastered.sim.navigation import Navigation
    from starbound_remastered.sim.world import SpaceWorld

    world = SpaceWorld(seed=99)
    st = world.story
    view = SpaceView()
    view._story_places(world)
    assert not view._bastion and not view._silent and not view._zone  # nothing before Part Two
    zone = vars(Navigation.point_waypoint(100.0, 200.0, "Z"))
    st.targets = {"bastion": {"id": "station-x"}, "drift": {"id": "poi-y"}, "hollow": zone}
    st.chapter, st.started, st.step = 29, True, 2  # chapter 30: "Break through the silent fleet"
    assert st.current_step.kind == "destroy" and st.current_step.target == "hollow"
    st.wave_ids = ["enemy1:0", "enemy1:1"]
    view._story_places(world)
    assert view._bastion == "station-x" and view._silent_wreck == "poi-y"
    assert view._silent == {"enemy1:0", "enemy1:1"} and view._zone == [zone]
    st.chapter = 40  # healed: the dead zone's wrecks are gone
    view._story_places(world)
    assert view._zone == [] and DEAD_ZONE_WRECKS > 0
