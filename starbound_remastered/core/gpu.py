"""Use the discrete GPU on NVIDIA PRIME laptops (Linux).

On a laptop with an integrated GPU and an NVIDIA one, programs draw on the integrated GPU unless they are
started with NVIDIA's PRIME render offload variables. The desktop entry asks for them
(``PrefersNonDefaultGPU``), but a launch from a terminal, a script or another launcher does not, and the
game then runs at a fraction of the frame rate. :func:`prefer_discrete` sets the variables itself before
the window opens, when:

* the system is Linux, the NVIDIA kernel driver is loaded and its GLX library is installed;
* there is a second, non-NVIDIA display GPU (on a desktop with only an NVIDIA card nothing is needed);
* nothing has chosen a GPU already (``__NV_PRIME_RENDER_OFFLOAD``, ``__GLX_VENDOR_LIBRARY_NAME``,
  ``DRI_PRIME`` or ``__EGL_VENDOR_LIBRARY_FILENAMES`` set), and ``SBH_GPU`` is not ``integrated``.

If the window then cannot be opened, ``main`` starts the game again with ``SBH_GPU=integrated``
(:data:`FALLBACK`).
"""

from __future__ import annotations

import os
import sys
from collections.abc import MutableMapping
from pathlib import Path

#: The variables NVIDIA documents for PRIME render offload (the same ones switcheroo-control hands out).
OFFLOAD = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
           "__VK_LAYER_NV_optimus": "NVIDIA_only"}
CHOSEN = ("__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME", "DRI_PRIME", "__EGL_VENDOR_LIBRARY_FILENAMES")
#: Set by the game itself when it retries on the integrated GPU; users may set it too.
FALLBACK = "integrated"
NVIDIA_VENDOR = "0x10de"
GLX_LIBS = ("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0", "/usr/lib64/libGLX_nvidia.so.0",
            "/usr/lib/libGLX_nvidia.so.0", "/usr/lib/aarch64-linux-gnu/libGLX_nvidia.so.0")


def display_gpu_vendors(drm: Path = Path("/sys/class/drm")) -> list[str]:
    """PCI vendor ids of the display GPUs (one per ``cardN``), e.g. ``["0x8086", "0x10de"]``."""
    vendors = []
    try:
        cards = sorted(p for p in drm.iterdir() if p.name.startswith("card") and "-" not in p.name)
    except OSError:
        return vendors
    for card in cards:
        try:
            vendors.append((card / "device" / "vendor").read_text().strip().lower())
        except OSError:
            continue
    return vendors


def offload_available(drm: Path = Path("/sys/class/drm"), proc: Path = Path("/proc/driver/nvidia/version"),
                      glx_libs: tuple[str, ...] = GLX_LIBS) -> bool:
    """An NVIDIA GPU with its driver loaded, next to another display GPU: a PRIME offload laptop."""
    if not proc.exists() or not any(Path(p).exists() for p in glx_libs):
        return False
    vendors = display_gpu_vendors(drm)
    return NVIDIA_VENDOR in vendors and any(v != NVIDIA_VENDOR for v in vendors)


def prefer_discrete(environ: MutableMapping[str, str] | None = None, platform: str | None = None,
                    available=offload_available) -> bool:  # type: ignore[no-untyped-def]
    """Set the PRIME offload variables in ``environ`` (default ``os.environ``) if the rules above allow;
    returns whether it did."""
    env = os.environ if environ is None else environ
    if (platform or sys.platform) != "linux":
        return False
    if env.get("SBH_GPU", "").lower() == FALLBACK or any(env.get(k) for k in CHOSEN):
        return False
    if not available():
        return False
    env.update(OFFLOAD)
    return True
