"""Planet surface ground: per-tile colour and pad tables, border noise scale, prebaking during the descent."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import pytest

from starbound_remastered.gfx import bake, shaders
from starbound_remastered.sim.surface.tiles import Tile


def _model(seed: int = 15, size: int = 64):  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx.terrain import TerrainModel
    from starbound_remastered.sim.surface.generator import generate_surface
    from starbound_remastered.sim.universe.planets import generate_profile

    profile = generate_profile(seed, 40, "large", "G", 400.0)
    surface = generate_surface(profile, seed, f"w{seed}", 0, size=size)
    model = TerrainModel(surface, seed)
    assert model.prepare()
    return model


# --- Rules (no GPU) ------------------------------------------------------------------------------------
def test_border_noise_is_sampled_at_tile_scale() -> None:
    # The noise texture is 256 texels; sampling it at wp * 0.03 made one texel 0.13 world units, and every
    # biome border frayed into pixel speckles once colour followed the borders.
    fs, vs = shaders.TERRAIN_FS, shaders.TERRAIN_VS
    assert "wp * 0.03" not in fs and "wp * 0.0045" not in fs
    # The coarse octaves come from the vertices (4 units apart), the fine ripple per pixel.
    assert "wp / (256.0 * 24.0)" in vs and "wp / (256.0 * 4.0)" in vs
    assert "wp / (256.0 * 1.3)" in fs


def test_ground_colour_comes_from_the_tile_table_not_the_vertices() -> None:
    fs = shaders.TERRAIN_FS
    material_path = fs[fs.index("if (u_mat_ready > 0.5"):fs.index("} else {\n        // Detail noise")]
    assert "add_mat(b, i0, m0, 1.0, r0.rgb)" in material_path and "albedo = tint * b.col" in material_path
    assert "v_color" not in material_path


def test_bakery_boost_raises_the_budget_for_a_while() -> None:
    bakery = bake.Bakery(None)
    assert bakery.target_ms == bake.TARGET_MS
    bakery.boost(7.0, 3)
    assert bakery.target_ms == 7.0
    bakery.boost(5.0, 1)  # a smaller boost never shortens or weakens a running one
    assert bakery.target_ms == 7.0 and bakery._boost_frames == 3
    bakery._boost_frames = 0
    assert bakery.target_ms == bake.TARGET_MS


def test_prebake_without_a_renderer_is_harmless() -> None:
    from starbound_remastered.gfx.renderer import Renderer

    saved = Renderer.current
    Renderer.current = None
    try:
        model = _model(21)
        assert model.ready
    finally:
        Renderer.current = saved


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


def test_terrain_shader_compiles(ctx) -> None:  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=shaders.TERRAIN_VS, fragment_shader=shaders.TERRAIN_FS)
    for name in ("u_tiles", "u_pad_box", "u_mats"):
        assert name in prog
    prog.release()


def test_tile_table_packs_colour_layer_kind_and_pad_box(ctx) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx import materials as mats
    from starbound_remastered.gfx.terrain import TerrainPainter

    model = _model(15)
    layer = {m: i for i, m in enumerate(model.materials)}
    tex, box = TerrainPainter._tile_textures(SimpleNamespace(ctx=ctx), model, SimpleNamespace(layer=layer))
    span = model.span
    data = struct.unpack(f"<{4 * span * span}e", tex.read())
    pads = []
    for k in range(span * span):
        r, g, b, a = data[k * 4:k * 4 + 4]
        assert (r, g, b) == pytest.approx(tuple(model.t_color[k * 3:k * 3 + 3]), abs=2e-3)
        code = int(a + 0.5)
        assert code // 4 == layer[model.t_material[k]]
        kind = model.t_kind[k]
        assert code % 4 == (2 if kind == Tile.PAD else 1 if kind == Tile.CRYSTAL else 0)
        if kind == Tile.PAD:
            pads.append((k % span, k // span))
    assert pads, "every landing zone has a pad"
    xs, ys = [p[0] for p in pads], [p[1] for p in pads]
    assert box == (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
    assert mats.INDEX["metal"] in model.materials
    tex.release()
