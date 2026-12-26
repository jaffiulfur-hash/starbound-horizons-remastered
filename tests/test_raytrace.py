"""Ray-traced sun shadows and reflections. Where there is no Vulkan with ray queries on OpenGL's GPU, these
skip; Mesa's software drivers (``mesa-vulkan-drivers``) are enough to run them."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from starbound_remastered.core.config import DisplayConfig, config_path, load_config, save_config
from starbound_remastered.gfx import mathx, meshes, raytrace
from starbound_remastered.gfx.camera import orbit_view

SIZE = (160, 120)
UP = ((0.0, 1.0, 0.0), (3.0, 3.0, 3.0))  # the sun straight overhead


def slab(size: float, albedo: tuple, rough: float = 0.9, metal: float = 0.0) -> meshes.MeshData:
    """A square facing up."""
    from types import SimpleNamespace

    corners = ((-size, 0, -size), (-size, 0, size), (size, 0, size), (size, 0, -size))
    vertices = np.array([(*c, 0, 1, 0, *albedo, metal, rough, 0) for c in corners], "f4")
    return SimpleNamespace(vertices=vertices, indices=np.array([0, 1, 2, 0, 2, 3], "u4"))  # type: ignore[return-value]


@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL: {error}")
    yield context
    context.release()


@pytest.fixture(params=[True, False], ids=["sharing", "copying"])
def renderer(ctx, request, monkeypatch):  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx.renderer import Renderer

    screen = ctx.framebuffer([ctx.texture(SIZE, 4, dtype="f4")], ctx.depth_renderbuffer(SIZE))
    screen.use()
    cfg = DisplayConfig()
    cfg.ray_tracing = True
    r = Renderer(ctx, cfg)
    r._raytrace_share = request.param
    r.screen = screen
    yield r
    r.release()
    assert ctx.error == "GL_NO_ERROR"


def draw(r, scene, pitch: float = 0.9, shadows: bool = True) -> np.ndarray:  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx import depth

    r.screen.use()
    r.ctx.viewport = (0, 0, *SIZE)
    r.screen.clear(0, 0, 0, 1, depth=depth.clear_value(r.ctx))
    r.begin(orbit_view((0, 0, 0), 0.4, pitch, 40, 50, SIZE), 1.0, UP)
    r.trace_shadows = shadows
    scene(r)
    r.finish()
    return np.frombuffer(r.screen.read(components=3, dtype="f4"), "f4").reshape(SIZE[1], SIZE[0], 3)


def need_tracer(r) -> None:  # type: ignore[no-untyped-def]
    if r.raytracer is None:
        pytest.skip(f"no ray tracing here: {raytrace.unavailable}")
    if r._raytrace_share and not r.raytracer.share:
        pytest.skip("OpenGL and Vulkan share no memory here")


def test_a_rock_shades_the_ground_under_it(renderer) -> None:  # type: ignore[no-untyped-def]
    r = renderer

    def scene(r) -> None:  # type: ignore[no-untyped-def]
        r.model(r.model_mesh("ground", lambda: slab(60, (0.5, 0.5, 0.5))), mathx.IDENTITY, wear=0.0)
        r.rock((0.0, 30.0, 0.0), 5.0, 0.0, 0.0, 3, (0.5, 0.5, 0.5))  # above the picture: only its shadow shows

    on = draw(r, scene)
    need_tracer(r)
    indoors = draw(r, scene, shadows=False)
    r.config.ray_tracing = False
    off = draw(r, scene)
    assert r.raytracer is None  # switched off: its memory is given back
    middle, corner = (SIZE[1] // 2, SIZE[0] // 2), (8, 8)
    assert on[middle].max() < off[middle].max() * 0.3
    assert on[corner] == pytest.approx(off[corner], rel=0.02)
    assert np.allclose(indoors, off, atol=0.02)  # no shadow, and this rough ground mirrors nothing


def test_polished_metal_mirrors_what_is_beside_it(renderer) -> None:  # type: ignore[no-untyped-def]
    r = renderer

    def mirror(r) -> None:  # type: ignore[no-untyped-def]
        r.model(r.model_mesh("mirror", lambda: slab(60, (0.9, 0.9, 0.9), rough=0.1, metal=1.0)), mathx.IDENTITY, wear=0.0)

    def rock(r) -> None:  # type: ignore[no-untyped-def]
        mirror(r)
        r.rock((0.0, 9.0, 0.0), 5.0, 0.0, 0.0, 3, (0.9, 0.02, 0.02))

    without = draw(r, mirror, pitch=0.5)
    need_tracer(r)
    with_rock = draw(r, rock, pitch=0.5)
    below = slice(0, SIZE[1] // 2)  # rows start at the bottom: the image lies under the rock
    redder = (with_rock - without)[below]
    assert (redder[..., 0] - redder[..., 2]).max() > 0.02


def test_traced_and_drawn_surfaces_line_up(renderer) -> None:  # type: ignore[no-untyped-def]
    """Every drawn pixel must find its own surface in the traced picture: rock placement, camera and size agree."""
    import moderngl

    r = renderer

    def scene(r) -> None:  # type: ignore[no-untyped-def]
        r.model(r.model_mesh("ship", meshes.player_ship), mathx.model(-4, 1, 0, yaw=0.7, roll=0.3, pitch=0.2, size=2))
        r.rock((9.0, -3.0, 4.0), 5.0, 1.1, 0.6, 12, (0.5, 0.5, 0.5))

    picture = draw(r, scene)
    need_tracer(r)
    prog = r.ctx.program(
        vertex_shader="#version 330\nvoid main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0"
                      " - 1.0, 0.0, 1.0); }",
        fragment_shader="#version 330\nuniform sampler2D u_light; out vec4 c;"
                        "void main() { c = texelFetch(u_light, ivec2(gl_FragCoord.xy), 0); }")
    prog["u_light"].value = raytrace.UNITS[0]
    r.screen.clear()
    r.raytracer.bind()
    vao = r.ctx.vertex_array(prog, [])
    vao.render(moderngl.TRIANGLES, vertices=3)
    traced = np.frombuffer(r.screen.read(components=3, dtype="f4"), "f4").reshape(SIZE[1], SIZE[0], 3)[..., 1] > 0
    drawn = picture.max(axis=2) > 0
    assert drawn.sum() > 2000
    assert (traced != drawn).mean() < 0.003
    vao.release()
    prog.release()


def test_many_frames_new_sizes_and_dropped_meshes(renderer) -> None:  # type: ignore[no-untyped-def]
    r = renderer
    for i in range(60):  # more than the 48 dynamic meshes kept: the oldest go, and with them their geometry
        draw(r, lambda r, i=i: r.model(r.model_mesh(("slab", i), lambda: slab(4 + i, (0.5, 0.5, 0.5)), dynamic=True),
                                       mathx.IDENTITY))
        need_tracer(r)
    assert len(r.raytracer.geometry) == 48
    tracer = r.raytracer
    r.view = orbit_view((0, 0, 0), 0.4, 0.9, 40, 50, (64, 48))
    tracer.trace(r.view, (64, 48), [], (0, 0, 0), (0, 0, 0))
    assert tracer.size == (64, 48) and len(tracer.images) == raytrace.RING


def test_a_failure_switches_it_off_and_the_picture_is_still_drawn(renderer, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    r = renderer
    monkeypatch.setattr(raytrace, "unavailable", "")

    class Broken:
        released = False

        def trace(self, *args) -> None:  # type: ignore[no-untyped-def]
            raise RuntimeError("device lost")

        def release(self) -> None:
            Broken.released = True

    r.raytracer = Broken()
    picture = draw(r, lambda r: r.model(r.model_mesh("ground", lambda: slab(60, (0.5, 0.5, 0.5))), mathx.IDENTITY))
    assert picture[SIZE[1] // 2, SIZE[0] // 2].max() > 0.5
    assert Broken.released and r.raytracer is None and "stopped working" in raytrace.unavailable
    draw(r, lambda r: None)
    assert r.raytracer is None  # and it isn't tried again every frame


def test_a_failure_while_sharing_starts_again_copying(renderer) -> None:  # type: ignore[no-untyped-def]
    r = renderer
    draw(r, lambda r: None)
    need_tracer(r)
    if not r.raytracer.share:
        pytest.skip("sharing only")

    def lost(*args) -> None:  # type: ignore[no-untyped-def]
        raise RuntimeError("lost")

    r.raytracer.trace = lost
    ground = lambda r: r.model(r.model_mesh("ground", lambda: slab(60, (0.5, 0.5, 0.5))), mathx.IDENTITY)  # noqa: E731
    draw(r, ground)
    draw(r, ground)
    assert r.raytracer is not None and not r.raytracer.share and not raytrace.unavailable


def test_sharing_that_delivers_nothing_is_noticed(ctx, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    good = raytrace.create(ctx.extensions)
    if good is None:
        pytest.skip(f"no ray tracing here: {raytrace.unavailable}")
    good.release()
    monkeypatch.setattr(raytrace, "TEST_COLOUR", (0.25, 0.5, 0.75, float("nan")))  # never arrives as itself
    tracer = raytrace.create(ctx.extensions)
    assert tracer is not None and not tracer.share
    tracer.release()


def test_without_the_vulkan_package_it_says_so(ctx, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import sys

    monkeypatch.setitem(sys.modules, "vulkan", None)
    monkeypatch.setattr(raytrace, "unavailable", "")
    assert raytrace.create(ctx.extensions) is None
    assert raytrace.unavailable


def test_it_is_off_until_asked_for_and_saved(tmp_path: Path) -> None:
    from starbound_remastered.platform import current

    cfg = load_config(config_path(tmp_path), current())
    assert not cfg.display.ray_tracing
    cfg.display.ray_tracing = True
    save_config(cfg, config_path(tmp_path))
    assert load_config(config_path(tmp_path), current()).display.ray_tracing


def test_rock_matrix_matches_the_shader() -> None:
    from starbound_remastered.gfx.renderer import rock_matrix

    m = rock_matrix(1, 2, 3, 2.0, 0.7, 0.4)
    want = mathx.mul(mathx.translate(1, 2, 3), mathx.mul(mathx.rotate_y(0.7), mathx.mul(mathx.rotate_x(0.4), mathx.scale(2.0))))
    assert all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(m, want))


def test_the_compiled_shader_is_up_to_date(tmp_path: Path) -> None:
    import shutil
    import subprocess

    if shutil.which("glslangValidator") is None:
        pytest.skip("no glslangValidator")
    source = raytrace.SHADER.with_suffix("")
    out = tmp_path / "trace.spv"
    subprocess.run(["glslangValidator", "--target-env", "vulkan1.2", "-V", source, "-o", out], check=True, stdout=subprocess.DEVNULL)
    if out.read_bytes()[8:12] != raytrace.SHADER.read_bytes()[8:12]:
        pytest.skip("compiled by another version of glslang")
    assert out.read_bytes() == raytrace.SHADER.read_bytes()
