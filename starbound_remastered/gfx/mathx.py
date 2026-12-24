"""Small 4x4 matrix helpers (pure Python, no NumPy).

Conventions (see docs/architecture.md):
* Right-handed world, +Y up. The original game's plane maps to y = 0:
  original (x, y) pixels -> world (X = x, Y = 0, Z = y). One world unit = one original pixel.
* Matrices are stored column-major as a flat tuple of 16 floats, the layout GLSL expects,
  so ``m[col * 4 + row]``. Vectors are columns: ``p' = M @ p``.
* ``perspective`` produces OpenGL clip space (NDC z in [-1, 1]).
"""

from __future__ import annotations

import math
import struct

Mat4 = tuple[float, ...]
Vec3 = tuple[float, float, float]

IDENTITY: Mat4 = (1.0, 0.0, 0.0, 0.0,
                  0.0, 1.0, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0,
                  0.0, 0.0, 0.0, 1.0)

_PACK16 = struct.Struct("16f")


def to_bytes(m: Mat4) -> bytes:
    return _PACK16.pack(*m)


def mul(a: Mat4, b: Mat4) -> Mat4:
    """``a @ b`` (apply ``b`` first, then ``a``)."""
    out = [0.0] * 16
    for c in range(4):
        b0, b1, b2, b3 = b[c * 4], b[c * 4 + 1], b[c * 4 + 2], b[c * 4 + 3]
        for r in range(4):
            out[c * 4 + r] = a[r] * b0 + a[4 + r] * b1 + a[8 + r] * b2 + a[12 + r] * b3
    return tuple(out)


def perspective(fovy: float, aspect: float, near: float, far: float) -> Mat4:
    """An OpenGL projection. ``far`` may be ``math.inf``: the infinite projection, which under reversed-Z
    (``gfx.depth.gpu``) stores exactly ``near / distance`` as depth, so a real-scale scene from a cockpit to
    the planets needs no far plane."""
    f = 1.0 / math.tan(fovy / 2.0)
    if math.isinf(far):
        return (f / aspect, 0.0, 0.0, 0.0,
                0.0, f, 0.0, 0.0,
                0.0, 0.0, -1.0, -1.0,
                0.0, 0.0, -2.0 * near, 0.0)
    nf = 1.0 / (near - far)
    return (f / aspect, 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, (far + near) * nf, -1.0,
            0.0, 0.0, 2.0 * far * near * nf, 0.0)


def normalize(v: Vec3) -> Vec3:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def look_at(eye: Vec3, target: Vec3, up: Vec3) -> Mat4:
    f = normalize((target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]))
    s = normalize(cross(f, up))
    u = cross(s, f)
    return (s[0], u[0], -f[0], 0.0,
            s[1], u[1], -f[1], 0.0,
            s[2], u[2], -f[2], 0.0,
            -dot(s, eye), -dot(u, eye), dot(f, eye), 1.0)


def translate(x: float, y: float, z: float) -> Mat4:
    return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0)


def scale(sx: float, sy: float | None = None, sz: float | None = None) -> Mat4:
    sy = sx if sy is None else sy
    sz = sx if sz is None else sz
    return (sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, sz, 0.0, 0.0, 0.0, 0.0, 1.0)


def rotate_x(a: float) -> Mat4:
    c, s = math.cos(a), math.sin(a)
    return (1.0, 0.0, 0.0, 0.0, 0.0, c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0)


def rotate_y(a: float) -> Mat4:
    c, s = math.cos(a), math.sin(a)
    return (c, 0.0, -s, 0.0, 0.0, 1.0, 0.0, 0.0, s, 0.0, c, 0.0, 0.0, 0.0, 0.0, 1.0)


def rotate_z(a: float) -> Mat4:
    c, s = math.cos(a), math.sin(a)
    return (c, s, 0.0, 0.0, -s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def model(x: float, y: float, z: float, yaw: float = 0.0, size: float = 1.0, roll: float = 0.0,
          pitch: float = 0.0) -> Mat4:
    """Translate @ yaw (about +Y) @ pitch (about +Z: nose up/down) @ roll (about +X: the nose axis) @ scale."""
    m = scale(size)
    if roll:
        m = mul(rotate_x(roll), m)
    if pitch:
        m = mul(rotate_z(pitch), m)
    if yaw:
        m = mul(rotate_y(yaw), m)
    return mul(translate(x, y, z), m)


def transform(m: Mat4, p: Vec3) -> tuple[float, float, float, float]:
    x, y, z = p
    return (m[0] * x + m[4] * y + m[8] * z + m[12],
            m[1] * x + m[5] * y + m[9] * z + m[13],
            m[2] * x + m[6] * y + m[10] * z + m[14],
            m[3] * x + m[7] * y + m[11] * z + m[15])


def heading_to_yaw(angle: float) -> float:
    """The original heading (radians, 0 = +x, clockwise on screen) as a rotation about +Y.

    The original's +y points down the screen, which is world +Z. ``rotate_y(a)`` turns +X
    towards -Z for positive ``a``, so a heading of ``angle`` is a yaw of ``-angle``.
    """
    return -angle
