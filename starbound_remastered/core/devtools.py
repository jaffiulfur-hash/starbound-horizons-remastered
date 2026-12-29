"""Developer tools: off unless the game is started with ``--dev`` (or ``SBH_DEV=1``).

They add to the diagnostics overlay (F3):

* a **frame-time graph** of the last few seconds, with the 60 fps line and the median, 95th and 99th
  percentiles, so a hitch shows as a spike instead of vanishing in the averaged FPS figure;
* **memory**: the process's resident size, the number of Python objects the collector tracks, and how many
  collections each generation has run (a climbing object count between two looks is a leak);
* **simulation pause** (F6) and **single step** (F7): the fixed 60 Hz update stops while rendering, the
  camera's interpolation and the interface go on. Sound and the network are not paused.

A release build without the flag never creates any of this: ``App.dev`` is ``None`` and F6/F7 reach the game.
"""

from __future__ import annotations

import gc
import os
import sys
from collections import deque
from dataclasses import dataclass, field

import pygame

ENV_FLAG = "SBH_DEV"
HISTORY = 240  # frames in the graph (4 s at 60 fps)
MEMORY_INTERVAL = 1.0  # seconds between memory samples (counting objects walks the whole heap)
PAUSE_KEY = pygame.K_F6
STEP_KEY = pygame.K_F7
GRAPH_CEILING_MS = 1000.0 / 30.0  # the graph's top to start with: a 30 fps frame
BUDGET_MS = 1000.0 / 60.0


def enabled_by_environment() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes", "on")


def resident_bytes() -> int | None:
    """The process's resident memory, or ``None`` where it can't be read."""
    if sys.platform == "win32":
        return _resident_windows()
    try:
        with open("/proc/self/statm", "rb") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    try:  # macOS and the BSDs: only the peak is on offer
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024
    except (ImportError, OSError, ValueError):
        return None


def _resident_windows() -> int | None:
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        psapi = ctypes.WinDLL("psapi", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.WorkingSetSize)
    except (OSError, AttributeError, ImportError):
        return None


def percentile(ordered: list[float], fraction: float) -> float:
    """The value ``fraction`` of the way through an ascending list (nearest rank); 0 for an empty one."""
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))]


@dataclass
class DevTools:
    paused: bool = False
    step_requests: int = 0
    frame_ms: deque[float] = field(default_factory=lambda: deque(maxlen=HISTORY))
    rss: int | None = None
    objects: int = 0
    gc_runs: tuple[int, ...] = (0, 0, 0)
    _memory_age: float = MEMORY_INTERVAL

    # Simulation control ---------------------------------------------------------------------------------
    def handle_key(self, key: int) -> bool:
        """F6 pauses or resumes the simulation; F7 runs one step (pausing first). True if the key was ours."""
        if key == PAUSE_KEY:
            self.paused = not self.paused
            self.step_requests = 0
            return True
        if key == STEP_KEY:
            self.paused = True
            self.step_requests += 1
            return True
        return False

    def steps(self, timestep, frame_seconds: float) -> int:  # type: ignore[no-untyped-def]
        """How many fixed steps to run this frame: the timestep's own count, or while paused one per F7."""
        if not self.paused:
            return timestep.advance(frame_seconds)
        timestep.reset()  # no backlog to catch up on when the simulation resumes
        steps, self.step_requests = min(self.step_requests, timestep.max_steps), 0
        timestep.total_steps += steps
        return steps

    # Measurements ---------------------------------------------------------------------------------------
    def record(self, frame_seconds: float, sample_memory: bool) -> None:
        self.frame_ms.append(frame_seconds * 1000.0)
        self._memory_age += frame_seconds
        if sample_memory and self._memory_age >= MEMORY_INTERVAL:
            self._memory_age = 0.0
            self.rss = resident_bytes()
            self.objects = len(gc.get_objects())
            self.gc_runs = tuple(generation["collections"] for generation in gc.get_stats())

    def frame_summary(self) -> tuple[float, float, float, float]:
        """Median, 95th and 99th percentile and the worst frame time in the graph, in milliseconds."""
        ordered = sorted(self.frame_ms)
        return (percentile(ordered, 0.5), percentile(ordered, 0.95), percentile(ordered, 0.99),
                ordered[-1] if ordered else 0.0)

    def lines(self) -> list[str]:
        median, p95, p99, worst = self.frame_summary()
        memory = f"{self.rss / 2 ** 20:,.0f} MiB" if self.rss is not None else "n/a"
        runs = "/".join(str(n) for n in self.gc_runs)
        state = "PAUSED  (F6 resume, F7 step)" if self.paused else "running  (F6 pause, F7 step)"
        return [f"frame median {median:5.2f}   p95 {p95:5.2f}   p99 {p99:5.2f}   worst {worst:5.2f} ms",
                f"memory {memory}   objects {self.objects:,}   gc runs {runs}",
                f"simulation {state}"]

    # Drawing --------------------------------------------------------------------------------------------
    def graph_ceiling(self) -> float:
        """The graph's top in ms: a 30 fps frame, doubled (twice at most) until the worst frame in view fits.
        A longer hitch is clipped at the top, so one loading frame doesn't flatten four seconds of graph; the
        text beside it still gives its length."""
        worst = max(self.frame_ms, default=0.0)
        ceiling = GRAPH_CEILING_MS
        while ceiling < worst and ceiling < GRAPH_CEILING_MS * 4:
            ceiling *= 2.0
        return ceiling

    def draw_graph(self, canvas, rect: pygame.Rect, good, warn, bad, text) -> None:  # type: ignore[no-untyped-def]
        """One bar per frame, newest at the right, coloured by how it did against the 60 fps budget."""
        canvas.fill_rect(rect, (0, 0, 0), 150, radius=6)
        ceiling = self.graph_ceiling()
        surface = canvas.surface
        bar = rect.width / HISTORY
        x0 = rect.right - len(self.frame_ms) * bar
        for i, ms in enumerate(self.frame_ms):
            h = max(1, round(min(1.0, ms / ceiling) * (rect.height - 2)))
            colour = good if ms <= BUDGET_MS else warn if ms <= 2 * BUDGET_MS else bad
            x = round(x0 + i * bar)
            surface.fill(colour, (x, rect.bottom - 1 - h, max(1, round(x0 + (i + 1) * bar) - x), h))
        y = rect.bottom - 1 - round(BUDGET_MS / ceiling * (rect.height - 2))
        pygame.draw.line(surface, text, (rect.left, y), (rect.right - 1, y))
        canvas.text(f"{ceiling:.0f} ms", (rect.left + canvas.px(6), rect.top + canvas.px(3)), 12, text, "condensed")
        canvas.text("16.7", (rect.left + canvas.px(6), y - canvas.px(15)), 12, text, "condensed")
