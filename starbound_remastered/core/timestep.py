"""Fixed-timestep accumulator.

Rendering runs at whatever rate the frame limiter allows, while the simulation
always advances in identical ``step`` increments. This makes physics
deterministic and frame-rate independent. ``alpha`` gives the fraction of a
step left over, used by the renderer to interpolate between simulation states.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FixedTimestep:
    step: float = 1.0 / 60.0
    #: Frame times above this are clamped (e.g. after a breakpoint or window drag)
    #: to avoid a "spiral of death" where catching up takes longer than real time.
    max_frame_time: float = 0.25
    #: Upper bound on simulation steps per rendered frame.
    max_steps: int = 8
    accumulator: float = 0.0
    total_steps: int = 0

    def __post_init__(self) -> None:
        if self.step <= 0:
            raise ValueError("step must be positive")
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1")

    def advance(self, frame_time: float) -> int:
        """Add elapsed real time and return how many simulation steps to run."""
        frame_time = min(max(frame_time, 0.0), self.max_frame_time)
        self.accumulator += frame_time
        steps = 0
        while self.accumulator >= self.step and steps < self.max_steps:
            self.accumulator -= self.step
            steps += 1
        if self.accumulator >= self.step:
            # Still behind after the cap: drop the backlog instead of accumulating it.
            self.accumulator %= self.step
        self.total_steps += steps
        return steps

    @property
    def alpha(self) -> float:
        """Interpolation factor in ``[0, 1)`` between the previous and current state."""
        return self.accumulator / self.step

    def reset(self) -> None:
        self.accumulator = 0.0
