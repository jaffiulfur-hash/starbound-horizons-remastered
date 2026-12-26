"""Ray tracing's Vulkan half on its own, for machines whose OpenGL can't share memory with Vulkan (Mesa on Windows):
the device, buffers, shader, acceleration structures and exported handles are real, OpenGL's calls are not.

    python tests/vulkan_half_check.py

Not a pytest module: the Windows workflow runs it."""

from __future__ import annotations

import ctypes
import logging
import sys
from types import SimpleNamespace

from starbound_remastered.gfx import gltex, mathx, meshes, raytrace

handles: list[int] = []


class NoGL:
    """Accepts every OpenGL call; remembers the handles it is asked to import."""

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        def call(*args):  # type: ignore[no-untyped-def]
            if "Import" in name:
                handle = args[-1]
                handles.append(handle.value if isinstance(handle, ctypes.c_void_p) else handle)
            return 0
        return call

    __getitem__ = __getattr__


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    import vulkan as vk

    fake = NoGL()
    gltex.gl = lambda: fake  # type: ignore[assignment]
    gltex.CompressedArray._drain = staticmethod(lambda: None)  # type: ignore[method-assign]
    raytrace._gl_functions = lambda names: {name: getattr(fake, name) for name in names}  # type: ignore[assignment]

    def first(self, needed):  # type: ignore[no-untyped-def]
        device = vk.vkEnumeratePhysicalDevices(self.instance)[0]
        have = {e.extensionName for e in vk.vkEnumerateDeviceExtensionProperties(device, None)}
        print(vk.vkGetPhysicalDeviceProperties(device).deviceName, "lacks", sorted(set(needed) - have))
        return device

    raytrace.RayTracer._same_gpu = first  # type: ignore[method-assign]
    suffix = "win32" if raytrace.WINDOWS else "fd"
    # Mesa has no exportable semaphores on Windows: leave those out there.
    extensions = {"GL_EXT_memory_object", f"GL_EXT_memory_object_{suffix}"}
    tracer = raytrace.RayTracer(extensions)
    ship = meshes.player_ship()
    item = raytrace.Instance("ship", lambda: (ship.vertices.tobytes(), ship.indices.tobytes()), mathx.model(0, 0, 0))
    view = SimpleNamespace(fov=1.0, size=(64, 48), eye=(0.0, 0.0, 30.0), right=(1.0, 0.0, 0.0), up=(0.0, 1.0, 0.0),
                           forward=(0.0, 0.0, -1.0))
    for _ in range(4):
        tracer.trace(view, (64, 48), [item], (0.1, 0.1, 0.1), (0.0, 0.0, 0.0))
    tracer.release()
    print("exported handles:", handles)
    assert len(handles) == 2 * raytrace.RING and all(handles)
    print("the Vulkan half works")
    return 0


if __name__ == "__main__":
    sys.exit(main())
