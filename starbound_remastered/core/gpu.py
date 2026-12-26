"""Which graphics card the game runs on, what it can do, and making sure it is the fast one.

**Recognising the card.** :func:`identify` turns what OpenGL reports into a :class:`Gpu`: NVIDIA GeForce,
RTX and workstation cards, AMD, Intel or a software renderer; integrated or discrete; the driver's version and
the video memory. The texture pack picks its sizes from it (``gfx/texpack.py``), F3 shows it, and the log names it.

**Windows.** On a PC with two GPUs (most gaming laptops) Windows gives an OpenGL program the integrated one
unless told otherwise. ``StarboundHorizons.exe`` exports ``NvOptimusEnablement`` and
``AmdPowerXpressRequestHighPerformance``, which NVIDIA's and AMD's drivers read as "use the fast GPU"
(``packaging/windows/bootloader.py`` builds them in: they only count in the program itself, so running the
source with ``python.exe`` doesn't have them). A choice made in Windows' own graphics settings wins.
:func:`windows_adapters` lists the installed GPUs, and :func:`better_adapter` tells when the game still ended
up on the slower one, so the player can be told.

**Linux.** On a laptop with an integrated GPU and an NVIDIA one, programs draw on the integrated GPU unless
they are started with NVIDIA's PRIME render offload variables. The desktop entry asks for them
(``PrefersNonDefaultGPU``), but a launch from a terminal, a script or another launcher does not.
:func:`prefer_discrete` sets the variables itself before the window opens, when:

* the NVIDIA kernel driver is loaded and its GLX library is installed;
* there is a second, non-NVIDIA display GPU (on a desktop with only an NVIDIA card nothing is needed);
* nothing has chosen a GPU already (``__NV_PRIME_RENDER_OFFLOAD``, ``__GLX_VENDOR_LIBRARY_NAME``,
  ``DRI_PRIME`` or ``__EGL_VENDOR_LIBRARY_FILENAMES`` set), and ``SBH_GPU`` is not ``integrated``.

If the window then cannot be opened, ``main`` starts the game again with ``SBH_GPU=integrated``
(:data:`FALLBACK`).
"""

from __future__ import annotations

import logging
import os
import re
import sys
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: The variables NVIDIA documents for PRIME render offload (the same ones switcheroo-control hands out).
OFFLOAD = {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
           "__VK_LAYER_NV_optimus": "NVIDIA_only"}
CHOSEN = ("__NV_PRIME_RENDER_OFFLOAD", "__GLX_VENDOR_LIBRARY_NAME", "DRI_PRIME", "__EGL_VENDOR_LIBRARY_FILENAMES")
#: Set by the game itself when it retries on the integrated GPU; users may set it too.
FALLBACK = "integrated"
NVIDIA_VENDOR = "0x10de"
GLX_LIBS = ("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0", "/usr/lib64/libGLX_nvidia.so.0",
            "/usr/lib/libGLX_nvidia.so.0", "/usr/lib/aarch64-linux-gnu/libGLX_nvidia.so.0")
PCI_VENDORS = {0x10DE: "nvidia", 0x1002: "amd", 0x1022: "amd", 0x8086: "intel"}
WINDOWS_GPU_HELP = ("Windows runs the game on {used}, but this PC also has {better}. To use it: Settings > System > "
                    "Display > Graphics, add the game, Options > High performance, then start the game again.")


@dataclass(frozen=True)
class Gpu:
    """A graphics card."""

    name: str
    vendor: str  # "nvidia", "amd", "intel", "software" or "other"
    integrated: bool = False
    rtx: bool = False  # an NVIDIA card with ray-tracing cores
    vram_mb: int = 0  # its own memory; 0: unknown
    driver: str = ""

    def summary(self) -> str:
        parts = [self.name]
        if self.vram_mb:
            parts.append(f"{self.vram_mb / 1024:.0f} GB")
        if self.driver:
            parts.append(f"driver {self.driver}")
        return ", ".join(parts)


_SOFTWARE = ("llvmpipe", "softpipe", "swiftshader", "swrast", "basic render", "gdi generic")
_INTEGRATED = ("intel", "mali", "adreno", "powervr", "tegra")
#: AMD's integrated GPUs: "Radeon(TM) Graphics", "Radeon Vega 8 Graphics", "Radeon 780M". Cards are "RX 7800 XT",
#: "Radeon VII", "RX Vega 56", and laptop cards "RX 7600M".
_AMD_INTEGRATED = re.compile(r"radeon(\(tm\))?( r\d)? graphics|vega \d+ graphics|radeon(\(tm\))? \d{3}m\b")
#: Intel's cards are Arc with a model letter and three digits (A770, B580). "Arc Graphics", "Arc 140V" are integrated.
_INTEL_CARD = re.compile(r"\barc(\(tm\))? (pro )?[ab]\d{2,3}m?\b")


def is_integrated(renderer: str) -> bool:
    """Whether a GL_RENDERER string (or an adapter's name) is an integrated or software GPU."""
    name = renderer.lower()
    if any(tag in name for tag in _SOFTWARE):
        return True
    if _INTEL_CARD.search(name):
        return False
    return any(tag in name for tag in _INTEGRATED) or _AMD_INTEGRATED.search(name) is not None


def vendor_of(text: str) -> str:
    text = text.lower()
    if any(tag in text for tag in _SOFTWARE):
        return "software"
    for vendor, tags in (("nvidia", ("nvidia", "geforce", "quadro")), ("amd", ("amd", "radeon", "ati ")),
                         ("intel", ("intel",))):
        if any(tag in text for tag in tags):
            return vendor
    return "other"


def is_rtx(name: str) -> bool:
    """NVIDIA cards with ray-tracing cores: GeForce RTX, Quadro RTX, RTX A-series and RTX PRO."""
    return re.search(r"\brtx\b", name.lower()) is not None


def identify(renderer: str, vendor: str = "", version: str = "", vram_mb: int = 0) -> Gpu:
    """The card behind OpenGL's GL_RENDERER, GL_VENDOR and GL_VERSION strings."""
    name = re.sub(r"/PCIe?(/SSE2)?.*$", "", renderer).strip() or "Unknown GPU"
    kind = vendor_of(renderer)
    if kind == "other":
        kind = vendor_of(vendor)
    driver = ""
    if kind == "nvidia":  # "3.3.0 NVIDIA 572.47"
        found = re.search(r"NVIDIA (\d+\.\d+(\.\d+)?)", version)
        driver = found.group(1) if found else ""
    return Gpu(name, kind, is_integrated(renderer), kind == "nvidia" and is_rtx(name), max(0, vram_mb), driver)


#: glGetIntegerv names, in kilobytes: NVIDIA's dedicated video memory, and AMD's free texture memory (four values).
GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX = 0x9047
GL_TEXTURE_FREE_MEMORY_ATI = 0x87FC


def video_memory_mb(extensions: set[str]) -> int:
    """The current context's video memory, as far as its driver tells (0: it doesn't)."""
    import ctypes

    from starbound_remastered.gfx import gltex

    if "GL_NVX_gpu_memory_info" in extensions:
        name = GL_GPU_MEMORY_INFO_DEDICATED_VIDMEM_NVX
    elif "GL_ATI_meminfo" in extensions:
        name = GL_TEXTURE_FREE_MEMORY_ATI
    else:
        return 0
    if not gltex.available():
        return 0
    values = (ctypes.c_int * 4)()
    gltex.gl().glGetIntegerv(name, values)
    gltex.gl().glGetError()
    return max(0, values[0]) // 1024


def current(ctx) -> Gpu:  # type: ignore[no-untyped-def]
    """The card a moderngl context draws on. Windows' own list fills in memory the driver doesn't tell."""
    info = ctx.info
    renderer = str(info.get("GL_RENDERER", ""))
    vram = video_memory_mb(set(ctx.extensions))
    if not vram:
        vram = next((a.vram_mb for a in windows_adapters() if a.name and a.name.lower() in renderer.lower()), 0)
    return identify(renderer, str(info.get("GL_VENDOR", "")), str(info.get("GL_VERSION", "")), vram)


# Windows -------------------------------------------------------------------------------------------------
def windows_adapters() -> list[Gpu]:
    """The PC's GPUs from DXGI, the fastest-memory ones included even when nothing uses them. Empty elsewhere,
    or when Windows won't say."""
    if sys.platform != "win32":
        return []
    try:
        return _dxgi_adapters()
    except (OSError, AttributeError, ValueError) as error:
        log.debug("DXGI adapters unavailable: %s", error)
        return []


def _dxgi_adapters() -> list[Gpu]:
    import ctypes
    from ctypes import wintypes

    class Desc1(ctypes.Structure):  # DXGI_ADAPTER_DESC1
        _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                    ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                    ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                    ("SharedSystemMemory", ctypes.c_size_t), ("LuidLow", wintypes.DWORD),
                    ("LuidHigh", wintypes.LONG), ("Flags", ctypes.c_uint)]

    def method(obj, index: int, *argtypes):  # type: ignore[no-untyped-def]
        """A COM object's method, by its place in the interface."""
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(table[index])

    iid = (ctypes.c_ubyte * 16)(0x78, 0xAE, 0x0A, 0x77, 0x6F, 0xF2, 0xBA, 0x4D,  # IDXGIFactory1
                                0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87)
    create = ctypes.WinDLL("dxgi").CreateDXGIFactory1
    create.argtypes, create.restype = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)), ctypes.c_long
    factory = ctypes.c_void_p()
    if create(iid, ctypes.byref(factory)) < 0:
        raise OSError("CreateDXGIFactory1 failed")
    out: list[Gpu] = []
    try:
        enum = method(factory, 12, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))  # EnumAdapters1
        for i in range(16):
            adapter = ctypes.c_void_p()
            if enum(factory, i, ctypes.byref(adapter)) < 0:
                break
            try:
                desc = Desc1()
                if method(adapter, 10, ctypes.POINTER(Desc1))(adapter, ctypes.byref(desc)) >= 0:  # GetDesc1
                    vendor = "software" if desc.Flags & 2 else PCI_VENDORS.get(desc.VendorId, "other")
                    name = desc.Description.strip()
                    out.append(Gpu(name, vendor, vendor == "software" or is_integrated(name),
                                   vendor == "nvidia" and is_rtx(name), desc.DedicatedVideoMemory >> 20))
            finally:
                method(adapter, 2)(adapter)  # Release
    finally:
        method(factory, 2)(factory)
    return out


def better_adapter(used: Gpu, adapters: list[Gpu]) -> Gpu | None:
    """The discrete card this PC has while the game runs on an integrated or software GPU, or ``None``."""
    if not used.integrated:
        return None
    cards = [a for a in adapters if not a.integrated and a.vendor in ("nvidia", "amd", "intel")]
    return max(cards, key=lambda a: a.vram_mb, default=None)


# Linux ---------------------------------------------------------------------------------------------------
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
    returns whether it did. Linux only: on Windows the program file itself asks (see the module's notes)."""
    env = os.environ if environ is None else environ
    if (platform or sys.platform) != "linux":
        return False
    if env.get("SBH_GPU", "").lower() == FALLBACK or any(env.get(k) for k in CHOSEN):
        return False
    if not available():
        return False
    env.update(OFFLOAD)
    return True
