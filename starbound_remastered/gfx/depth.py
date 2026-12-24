"""Reversed-Z depth: a 32-bit float depth buffer, cleared to 0, with near mapped to 1 and far to 0.

The scene spans 0.5 to 60,000 units. A standard 24-bit depth buffer spends almost all of its precision
right in front of the camera: at 2,000 units two surfaces closer than about half a unit fight for the same
depth value, so hull seams, station trims, terrain decals and anything thin flicker as the camera moves.
Storing ``near / distance`` in a float instead (``glClipControl`` with a 0..1 depth range, the ``>`` test)
keeps the relative precision constant out to the far plane.

Needs ``GL_ARB_clip_control`` (core in 4.5; Mesa and NVIDIA offer it on a 3.3 core context). Without it
the game keeps the standard depth buffer and projection.

The CPU keeps the usual OpenGL projection (``FrameView.project`` and friends are unchanged);
:func:`gpu` converts a projection or view-projection matrix just before it is uploaded.
"""

from __future__ import annotations

import ctypes
import logging
from typing import Any

import moderngl

log = logging.getLogger(__name__)

GL_FRAMEBUFFER = 0x8D40
GL_RENDERBUFFER = 0x8D41
GL_DEPTH_ATTACHMENT = 0x8D00
GL_DEPTH_COMPONENT32F = 0x8CAC
GL_FRAMEBUFFER_COMPLETE = 0x8CD5
GL_FRAMEBUFFER_BINDING = 0x8CA6
GL_RENDERBUFFER_BINDING = 0x8CA7
GL_LOWER_LEFT = 0x8CA1
GL_NEGATIVE_ONE_TO_ONE = 0x935E
GL_ZERO_TO_ONE = 0x935F
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE_BINDING_2D = 0x8069
GL_DEPTH_COMPONENT = 0x1902
GL_DEPTH_COMPONENT24 = 0x81A6
GL_FLOAT = 0x1406
GL_UNSIGNED_INT = 0x1405
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_NEAREST = 0x2600
GL_CLAMP_TO_EDGE = 0x812F
GL_READ_FRAMEBUFFER = 0x8CA8
GL_DRAW_FRAMEBUFFER = 0x8CA9
GL_DEPTH_BUFFER_BIT = 0x00000100

_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "glClipControl": (None, (ctypes.c_uint, ctypes.c_uint)),
    "glGenRenderbuffers": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glDeleteRenderbuffers": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glBindRenderbuffer": (None, (ctypes.c_uint, ctypes.c_uint)),
    "glRenderbufferStorageMultisample": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_int,
                                                ctypes.c_int)),
    "glBindFramebuffer": (None, (ctypes.c_uint, ctypes.c_uint)),
    "glFramebufferRenderbuffer": (None, (ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint)),
    "glCheckFramebufferStatus": (ctypes.c_uint, (ctypes.c_uint,)),
    "glGetIntegerv": (None, (ctypes.c_uint, ctypes.POINTER(ctypes.c_int))),
    "glGetError": (ctypes.c_uint, ()),
    "glGenTextures": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glDeleteTextures": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glBindTexture": (None, (ctypes.c_uint, ctypes.c_uint)),
    "glTexImage2D": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)),
    "glTexParameteri": (None, (ctypes.c_uint, ctypes.c_uint, ctypes.c_int)),
    "glFramebufferTexture2D": (None, (ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_int)),
    "glBlitFramebuffer": (None, (ctypes.c_int,) * 8 + (ctypes.c_uint, ctypes.c_uint)),
    "glGetTexImage": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)),
}


class _GL:
    def __init__(self) -> None:
        from starbound_remastered.gfx.gltex import _proc_address

        proc = _proc_address()
        for name, (restype, argtypes) in _SIGNATURES.items():
            address = proc(name.encode())
            if not address:
                raise OSError(f"OpenGL function {name} is unavailable")
            setattr(self, name, ctypes.CFUNCTYPE(restype, *argtypes)(address))


def _state(ctx: moderngl.Context) -> dict:
    """Per-context state, kept on the context itself (``ctx.extra``)."""
    extra = getattr(ctx, "extra", None)
    if not isinstance(extra, dict):
        extra = {}
        ctx.extra = extra
    return extra.setdefault("sbh_depth", {"reversed": False, "gl": None})


def reversed_z(ctx: moderngl.Context | None) -> bool:
    return ctx is not None and _state(ctx)["reversed"]


def setup(ctx: moderngl.Context, enable: bool = True) -> bool:
    """Switch the context to reversed-Z if it can do it. Returns whether it is on."""
    state = _state(ctx)
    state["reversed"] = False
    if not enable:
        return False
    if ctx.version_code < 450 and "GL_ARB_clip_control" not in ctx.extensions:
        log.info("Reversed-Z depth unavailable (no GL_ARB_clip_control): standard 24-bit depth")
        return False
    try:
        g = _GL()
        g.glGetError()
        g.glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE)
        if g.glGetError() != 0:
            raise OSError("glClipControl refused")
    except (OSError, AttributeError) as error:
        log.info("Reversed-Z depth unavailable (%s): standard 24-bit depth", error)
        return False
    state["gl"] = g
    state["reversed"] = True
    ctx.depth_func = ">"
    log.info("Depth: reversed-Z, 32-bit float")
    return True


def clear_value(ctx: moderngl.Context | None) -> float:
    """The depth the scene target is cleared to: the far plane."""
    return 0.0 if reversed_z(ctx) else 1.0


def gpu(ctx: moderngl.Context | None, m: tuple) -> tuple:
    """A column-major projection (or view-projection) built for OpenGL's -1..1 depth, converted for the
    context's depth mode: with reversed-Z, ``z' = (w - z) / 2`` (near -> 1, far -> 0). Done in double
    precision here, so the uploaded matrix is as exact as one built for reversed-Z directly."""
    if not reversed_z(ctx):
        return m
    out = list(m)
    for col in range(4):
        out[col * 4 + 2] = 0.5 * (m[col * 4 + 3] - m[col * 4 + 2])
    return tuple(out)


class DepthBuffer:
    """The scene's depth attachment: a float renderbuffer under reversed-Z, else moderngl's own."""

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int], samples: int = 0) -> None:
        self.ctx = ctx
        self.glo = 0
        self.mgl: moderngl.Renderbuffer | None = None
        if reversed_z(ctx):
            g = _state(ctx)["gl"]
            # glGetError reports whatever is pending, not just this call: clear what earlier calls left so
            # only this allocation decides.
            stale = []
            for _ in range(16):
                err = g.glGetError()
                if err == 0:
                    break
                stale.append(err)
            if stale:
                log.warning("GL errors pending before the depth buffer: %s", ", ".join(hex(e) for e in stale))
            rb = ctypes.c_uint(0)
            g.glGenRenderbuffers(1, ctypes.byref(rb))
            self.glo = rb.value
            previous = ctypes.c_int(0)
            g.glGetIntegerv(GL_RENDERBUFFER_BINDING, ctypes.byref(previous))
            g.glBindRenderbuffer(GL_RENDERBUFFER, self.glo)
            g.glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT32F, size[0], size[1])
            g.glBindRenderbuffer(GL_RENDERBUFFER, previous.value)
            if g.glGetError() != 0:
                self.release()
                raise OSError("could not create a float depth buffer")
        else:
            self.mgl = ctx.depth_renderbuffer(size, samples=samples)

    def framebuffer(self, color: list) -> moderngl.Framebuffer:
        """A framebuffer of ``color`` attachments with this depth buffer."""
        if self.mgl is not None:
            return self.ctx.framebuffer(color, self.mgl)
        fbo = self.ctx.framebuffer(color)
        g = _state(self.ctx)["gl"]
        previous = ctypes.c_int(0)
        g.glGetIntegerv(GL_FRAMEBUFFER_BINDING, ctypes.byref(previous))
        g.glBindFramebuffer(GL_FRAMEBUFFER, fbo.glo)
        g.glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.glo)
        status = g.glCheckFramebufferStatus(GL_FRAMEBUFFER)
        g.glBindFramebuffer(GL_FRAMEBUFFER, previous.value)
        if status != GL_FRAMEBUFFER_COMPLETE:
            fbo.release()
            raise OSError(f"float depth framebuffer incomplete (0x{status:x})")
        fbo.depth_mask = True  # moderngl turns depth writes off for a framebuffer it made without depth
        return fbo

    def release(self) -> None:
        if self.mgl is not None:
            self.mgl.release()
            self.mgl = None
        if self.glo:
            g = _state(self.ctx)["gl"]
            rb = ctypes.c_uint(self.glo)
            g.glDeleteRenderbuffers(1, ctypes.byref(rb))
            self.glo = 0


class DepthCopy:
    """A copy of the scene's depth that shaders can read (the cinematic camera's depth of field): a depth
    texture in the scene buffer's own format, filled by a blit (which also resolves a multisampled buffer)."""

    def __init__(self, ctx: moderngl.Context, size: tuple[int, int]) -> None:
        self.ctx = ctx
        self.size = size
        state = _state(ctx)
        if state["gl"] is None:
            state["gl"] = _GL()
        g = state["gl"]
        tex = ctypes.c_uint(0)
        g.glGenTextures(1, ctypes.byref(tex))
        self.glo = tex.value
        previous = ctypes.c_int(0)
        g.glGetIntegerv(GL_TEXTURE_BINDING_2D, ctypes.byref(previous))
        g.glBindTexture(GL_TEXTURE_2D, self.glo)
        if reversed_z(ctx):
            g.glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, size[0], size[1], 0, GL_DEPTH_COMPONENT, GL_FLOAT,
                           None)
        else:
            g.glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, size[0], size[1], 0, GL_DEPTH_COMPONENT,
                           GL_UNSIGNED_INT, None)
        for name, value in ((GL_TEXTURE_MIN_FILTER, GL_NEAREST), (GL_TEXTURE_MAG_FILTER, GL_NEAREST),
                            (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE), (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)):
            g.glTexParameteri(GL_TEXTURE_2D, name, value)
        g.glBindTexture(GL_TEXTURE_2D, previous.value)
        # A colour attachment keeps the framebuffer complete on every driver; only its depth is used.
        self.fbo = ctx.framebuffer([ctx.texture(size, 1, dtype="f1")])
        fprev = ctypes.c_int(0)
        g.glGetIntegerv(GL_FRAMEBUFFER_BINDING, ctypes.byref(fprev))
        g.glBindFramebuffer(GL_FRAMEBUFFER, self.fbo.glo)
        g.glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.glo, 0)
        status = g.glCheckFramebufferStatus(GL_FRAMEBUFFER)
        g.glBindFramebuffer(GL_FRAMEBUFFER, fprev.value)
        if status != GL_FRAMEBUFFER_COMPLETE:
            self.release()
            raise OSError(f"depth copy framebuffer incomplete (0x{status:x})")
        self.texture = ctx.external_texture(self.glo, size, 1, 0, "f4")

    def blit(self, source: moderngl.Framebuffer) -> None:
        """Copy ``source``'s depth (the scene's) into the texture."""
        g = _state(self.ctx)["gl"]
        fprev = ctypes.c_int(0)
        g.glGetIntegerv(GL_FRAMEBUFFER_BINDING, ctypes.byref(fprev))
        g.glBindFramebuffer(GL_READ_FRAMEBUFFER, source.glo)
        g.glBindFramebuffer(GL_DRAW_FRAMEBUFFER, self.fbo.glo)
        w, h = self.size
        g.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_DEPTH_BUFFER_BIT, GL_NEAREST)
        g.glBindFramebuffer(GL_FRAMEBUFFER, fprev.value)

    def read(self):  # type: ignore[no-untyped-def]
        """The depth values, rows from the bottom (a numpy float32 array; checks and diagnostics)."""
        import numpy as np

        g = _state(self.ctx)["gl"]
        out = np.zeros((self.size[1], self.size[0]), dtype=np.float32)
        previous = ctypes.c_int(0)
        g.glGetIntegerv(GL_TEXTURE_BINDING_2D, ctypes.byref(previous))
        g.glBindTexture(GL_TEXTURE_2D, self.glo)
        g.glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, out.ctypes.data)
        g.glBindTexture(GL_TEXTURE_2D, previous.value)
        return out

    def release(self) -> None:
        if getattr(self, "fbo", None) is not None:
            for attachment in self.fbo.color_attachments:
                attachment.release()
            self.fbo.release()
            self.fbo = None
        if self.glo:
            g = _state(self.ctx)["gl"]
            tex = ctypes.c_uint(self.glo)
            g.glDeleteTextures(1, ctypes.byref(tex))
            self.glo = 0
