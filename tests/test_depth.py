"""Reversed-Z depth: the projection conversion, and (with a GPU) that surfaces a few centimetres apart far
from the camera no longer fight for the same depth value."""

from __future__ import annotations

import pytest

from starbound_remastered.gfx import camera, depth, mathx


class _FakeCtx:
    """Just enough of a context for :func:`depth.gpu`."""

    def __init__(self, reversed_z: bool) -> None:
        self.extra = {"sbh_depth": {"reversed": reversed_z, "gl": None}}


def test_projection_maps_near_to_one_and_far_to_zero() -> None:
    proj = mathx.perspective(1.0, 16 / 9, camera.NEAR, camera.FAR)
    rz = depth.gpu(_FakeCtx(True), proj)
    for dist, want in ((camera.NEAR, 1.0), (camera.FAR, 0.0)):
        _, _, z, w = mathx.transform(rz, (0.0, 0.0, -dist))
        assert z / w == pytest.approx(want, abs=1e-9)
    # Nearer is always larger, and x, y, w are those of the standard projection.
    depths = [(lambda c: c[2] / c[3])(mathx.transform(rz, (0.0, 0.0, -d))) for d in (1.0, 10.0, 1e3, 3e4)]
    assert depths == sorted(depths, reverse=True)
    for i in (0, 1, 3):
        assert [rz[c * 4 + i] for c in range(4)] == [proj[c * 4 + i] for c in range(4)]


def test_standard_depth_leaves_matrices_alone() -> None:
    proj = mathx.perspective(1.0, 1.0, camera.NEAR, camera.FAR)
    assert depth.gpu(_FakeCtx(False), proj) == proj
    assert depth.gpu(None, proj) == proj
    assert depth.clear_value(None) == 1.0


# --- GPU -----------------------------------------------------------------------------------------------
VS = """
#version 330 core
uniform mat4 u_proj;
uniform float u_z;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    gl_Position = u_proj * vec4(p * u_z, -u_z, 1.0);  // a wall filling the view, u_z units away
}
"""
FS = """
#version 330 core
uniform vec3 u_color;
out vec4 f_color;
void main() { f_color = vec4(u_color, 1.0); }
"""


def test_far_surfaces_close_together_do_not_fight() -> None:
    moderngl = pytest.importorskip("moderngl")
    try:
        ctx = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    try:
        if not depth.setup(ctx):
            pytest.skip("no GL_ARB_clip_control")
        size = (32, 32)
        color = ctx.texture(size, 4)
        buf = depth.DepthBuffer(ctx, size)
        fbo = buf.framebuffer([color])
        prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
        vao = ctx.vertex_array(prog, [])
        proj = mathx.perspective(1.0, 1.0, camera.NEAR, camera.FAR)
        prog["u_proj"].write(mathx.to_bytes(depth.gpu(ctx, proj)))
        fbo.use()
        ctx.enable(moderngl.DEPTH_TEST)
        for far in (500.0, 3000.0, 20000.0):
            fbo.clear(0.0, 0.0, 0.0, 1.0, depth=depth.clear_value(ctx))
            gap = far * 2e-5  # 6 cm at 3 km: a hull seam on a ship that far away
            # The back wall first: a depth test that can't tell them apart keeps it (the flicker).
            for z, col in ((far + gap, (0.0, 1.0, 0.0)), (far, (1.0, 0.0, 0.0))):
                prog["u_z"].value = z
                prog["u_color"].value = col
                vao.render(moderngl.TRIANGLES, vertices=3)
            data = fbo.read(components=3)
            assert set(data[0::3]) == {255} and set(data[1::3]) == {0}, f"surfaces fight at {far} units"
        vao.release()
        prog.release()
        fbo.release()
        buf.release()
        color.release()
    finally:
        ctx.release()
