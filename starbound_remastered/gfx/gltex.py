"""Compressed texture arrays through direct OpenGL calls.

moderngl cannot create or fill compressed texture *arrays*, and the high-resolution texture pack
(``gfx/texpack.py``) keeps its maps GPU-compressed (RGTC2, also called BC5: two channels, one byte per
texel, decoded by the texture units for free). This module creates such arrays with
``glCompressedTexImage3D``, fills them a few rows at a time with ``glCompressedTexSubImage3D`` and binds
them, calling OpenGL through ctypes with function pointers from the current context (GLX or EGL, the
same way ``gfx/window.py`` loads moderngl's functions).

Everything here runs on the main thread with the game's context current. A machine where any of it fails
simply doesn't use the pack.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from typing import Any

log = logging.getLogger(__name__)

GL_TEXTURE_2D_ARRAY = 0x8C1A
GL_COMPRESSED_RG_RGTC2 = 0x8DBD
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_TEXTURE_BASE_LEVEL = 0x813C
GL_TEXTURE_MAX_LEVEL = 0x813D
GL_TEXTURE_MAX_ANISOTROPY = 0x84FE
GL_LINEAR = 0x2601
GL_LINEAR_MIPMAP_LINEAR = 0x2703
GL_REPEAT = 0x2901
GL_PIXEL_UNPACK_BUFFER = 0x88EC
GL_STREAM_DRAW = 0x88E0
GL_UNPACK_ALIGNMENT = 0x0CF5
GL_UNPACK_ROW_LENGTH = 0x0CF2
GL_ACTIVE_TEXTURE = 0x84E0
GL_TEXTURE_BINDING_2D_ARRAY = 0x8C1D
GL_NO_ERROR = 0
UPLOAD_UNIT = 40  # a texture unit nothing draws with (OpenGL 3.3 has at least 48)

_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "glGenTextures": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glDeleteTextures": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glBindTexture": (None, (ctypes.c_uint, ctypes.c_uint)),
    "glActiveTexture": (None, (ctypes.c_uint,)),
    "glTexParameteri": (None, (ctypes.c_uint, ctypes.c_uint, ctypes.c_int)),
    "glTexParameterf": (None, (ctypes.c_uint, ctypes.c_uint, ctypes.c_float)),
    "glBindBuffer": (None, (ctypes.c_uint, ctypes.c_uint)),
    "glGenBuffers": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glDeleteBuffers": (None, (ctypes.c_int, ctypes.POINTER(ctypes.c_uint))),
    "glBufferData": (None, (ctypes.c_uint, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint)),
    "glPixelStorei": (None, (ctypes.c_uint, ctypes.c_int)),
    "glGetIntegerv": (None, (ctypes.c_uint, ctypes.POINTER(ctypes.c_int))),
    "glGetError": (ctypes.c_uint, ()),
    "glFinish": (None, ()),
    "glTexImage2D": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                            ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)),
    "glTexSubImage2D": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)),
    "glGetTexImage": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p)),
    "glCompressedTexImage3D": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)),
    "glCompressedTexSubImage3D": (None, (ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_int,
                                         ctypes.c_void_p)),
}


class _GL:
    """The few GL entry points needed, resolved once for the current context."""

    def __init__(self) -> None:
        proc = _proc_address()
        for name, (restype, argtypes) in _SIGNATURES.items():
            address = proc(name.encode())
            if not address:
                raise OSError(f"OpenGL function {name} is unavailable")
            setattr(self, name, ctypes.CFUNCTYPE(restype, *argtypes)(address))


def _proc_address():  # type: ignore[no-untyped-def]
    """``name -> address`` for the current context: WGL's (Windows), EGL's or GLX's GetProcAddress."""
    if sys.platform == "win32":
        return _wgl_proc_address()
    try:
        egl = ctypes.CDLL("libEGL.so.1")
        if egl.eglGetCurrentContext():
            fn = ctypes.cast(egl.eglGetProcAddress, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p))
            return fn
    except (OSError, AttributeError):
        pass
    gl = ctypes.CDLL("libGL.so.1")
    if not gl.glXGetCurrentContext():
        raise OSError("no current OpenGL context")
    return ctypes.cast(gl.glXGetProcAddressARB, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_char_p))


def _wgl_proc_address():  # type: ignore[no-untyped-def]
    """Windows: ``wglGetProcAddress`` finds only what came after OpenGL 1.1; the rest is exported by
    ``opengl32.dll`` itself."""
    from ctypes import wintypes

    gl32 = ctypes.WinDLL("opengl32")
    gl32.wglGetCurrentContext.restype = ctypes.c_void_p
    if not gl32.wglGetCurrentContext():
        raise OSError("no current OpenGL context")
    gl32.wglGetProcAddress.restype = ctypes.c_void_p
    gl32.wglGetProcAddress.argtypes = (ctypes.c_char_p,)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetProcAddress.restype = ctypes.c_void_p
    kernel32.GetProcAddress.argtypes = (wintypes.HMODULE, ctypes.c_char_p)

    def find(name: bytes) -> int | None:
        address = gl32.wglGetProcAddress(name)
        if address in WGL_NOT_FOUND:
            address = kernel32.GetProcAddress(gl32._handle, name)
        return address
    return find


#: What drivers return from ``wglGetProcAddress`` for a function they don't have (-1 as an unsigned pointer).
WGL_NOT_FOUND = (None, 0, 1, 2, 3, ctypes.c_void_p(-1).value)

_gl: _GL | None = None


def gl() -> _GL:
    global _gl
    if _gl is None:
        _gl = _GL()
    return _gl


def reset() -> None:
    """Forget the resolved functions (a new context was made)."""
    global _gl, _unavailable
    _gl = None
    _unavailable = None


_unavailable: str | None = None  # why the functions could not be found (checked once per context)


def available() -> bool:
    global _unavailable
    if _unavailable is not None:
        return False
    try:
        gl()
        return True
    except (OSError, AttributeError) as error:
        _unavailable = str(error)
        log.info("Compressed textures unavailable: %s", error)
        return False


def level_size(size: int, level: int) -> int:
    return max(4, size >> level)


def level_bytes(size: int, level: int, layers: int = 1) -> int:
    """Bytes of one RGTC2 mip level: 16 bytes per 4x4 block."""
    s = level_size(size, level)
    return (s // 4) * (s // 4) * 16 * layers


class CompressedArray:
    """An RGTC2 ``GL_TEXTURE_2D_ARRAY``: ``size`` square, ``layers`` deep, ``levels`` mip levels (all storage
    allocated up front, then filled with :meth:`write`)."""

    def __init__(self, size: int, layers: int, levels: int, anisotropy: float = 8.0) -> None:
        g = gl()
        self.size, self.layers, self.levels = size, layers, levels
        self.bytes = sum(level_bytes(size, i, layers) for i in range(levels))
        self.error = 0  # the first GL error an upload raised
        self._pbo = 0  # the upload buffer, while filling
        self._drain()
        tex = ctypes.c_uint(0)
        g.glGenTextures(1, ctypes.byref(tex))
        self.glo = tex.value
        previous = self._bound()
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, self.glo)
        g.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        for level in range(levels):
            s = level_size(size, level)
            g.glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, level, GL_COMPRESSED_RG_RGTC2, s, s, layers, 0,
                                     level_bytes(size, level, layers), None)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BASE_LEVEL, 0)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_LEVEL, levels - 1)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_REPEAT)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_REPEAT)
        if anisotropy > 1.0:
            g.glTexParameterf(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY, anisotropy)
            g.glGetError()  # anisotropic filtering is an extension before GL 4.6: ignore a refusal
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, previous)
        error = g.glGetError()
        if error != GL_NO_ERROR:
            self.release()
            raise OSError(f"could not create a compressed texture array (GL error 0x{error:x})")

    @staticmethod
    def _drain() -> None:
        """Clear errors other code left behind, so the next check is about this texture alone."""
        g = gl()
        for _ in range(16):
            if g.glGetError() == GL_NO_ERROR:
                break

    @staticmethod
    def _bound() -> int:
        value = ctypes.c_int(0)
        gl().glGetIntegerv(GL_TEXTURE_BINDING_2D_ARRAY, ctypes.byref(value))
        return value.value

    def write(self, level: int, layer: int, y: int, rows: int, data: bytes, verify: bool = True) -> None:
        """Fill ``rows`` texel rows (a multiple of 4, or the rest of a small level) from row ``y`` of one
        level of one layer with RGTC2 blocks.

        The data goes through a pixel buffer, so the driver copies it to the GPU on its own time. Nothing is
        read back from OpenGL (each such call makes the driver catch up first), except the error check with
        ``verify``: a stream asks for it once per level."""
        g = gl()
        s = level_size(self.size, level)
        expected = (s // 4) * (rows // 4) * 16
        if len(data) != expected or y % 4 or rows % 4:
            raise ValueError(f"bad compressed rows: {len(data)} bytes for {rows} rows of {s}")
        if verify:
            self._drain()
        if not self._pbo:
            name = ctypes.c_uint(0)
            g.glGenBuffers(1, ctypes.byref(name))
            self._pbo = name.value
        g.glActiveTexture(GL_TEXTURE0 + UPLOAD_UNIT)
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, self.glo)
        g.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, self._pbo)
        g.glBufferData(GL_PIXEL_UNPACK_BUFFER, len(data), data, GL_STREAM_DRAW)  # fresh storage: never waits
        g.glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, level, 0, y, layer, s, rows, 1, GL_COMPRESSED_RG_RGTC2,
                                    len(data), None)
        g.glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0)
        if verify:
            error = g.glGetError()
            if error != GL_NO_ERROR and not self.error:
                self.error = error

    def finish(self) -> None:
        """The array is full: free the upload buffer."""
        if self._pbo:
            name = ctypes.c_uint(self._pbo)
            gl().glDeleteBuffers(1, ctypes.byref(name))
            self._pbo = 0

    def set_base_level(self, level: int) -> None:
        """Sample from ``level`` down: the larger levels aren't filled yet."""
        g = gl()
        g.glActiveTexture(GL_TEXTURE0 + UPLOAD_UNIT)
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, self.glo)
        g.glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BASE_LEVEL, level)

    def set_anisotropy(self, anisotropy: float) -> None:
        g = gl()
        previous = self._bound()
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, self.glo)
        g.glTexParameterf(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY, max(1.0, anisotropy))
        g.glGetError()
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, previous)

    def use(self, unit: int) -> None:
        g = gl()
        g.glActiveTexture(GL_TEXTURE0 + unit)
        g.glBindTexture(GL_TEXTURE_2D_ARRAY, self.glo)

    def check(self) -> None:
        """Raise if any upload into this array failed."""
        if self.error:
            raise OSError(f"compressed texture upload failed (GL error 0x{self.error:x})")

    def release(self) -> None:
        self.finish()
        if self.glo:
            tex = ctypes.c_uint(self.glo)
            gl().glDeleteTextures(1, ctypes.byref(tex))
            self.glo = 0
