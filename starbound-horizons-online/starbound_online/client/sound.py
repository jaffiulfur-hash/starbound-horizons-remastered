"""Every sound, worked out from a few numbers when the game starts. No recordings, so nothing to license."""

from __future__ import annotations

import math
import random
from array import array

import pygame

RATE = 22050


def tone(seconds: float, start: float, end: float, noise: float = 0.0, volume: float = 0.5, shape: str = "sine", seed: int = 1) -> array:
    rng, out, phase, low = random.Random(seed), array("h"), 0.0, 0.0
    n = int(RATE * seconds)
    for i in range(n):
        t = i / n
        phase += (start + (end - start) * t) / RATE
        wave = math.sin(math.tau * phase) if shape == "sine" else (2 * (phase % 1) - 1) * 0.6
        low += (rng.uniform(-1, 1) - low) * 0.35
        fade = min(1.0, i / 90) * (1 - t) ** 1.7
        out.append(int(32000 * volume * fade * (wave * (1 - noise) + low * 1.6 * noise)))
    return out


def chain(*parts: array) -> array:
    out = array("h")
    for part in parts:
        out.extend(part)
    return out


class Sounds:
    def __init__(self, volume: float) -> None:
        self.volume, self.bank = volume, {}
        try:
            pygame.mixer.init(RATE, -16, 1, 512)
        except pygame.error:
            return  # no sound device: play on in silence
        pygame.mixer.set_num_channels(20)
        for name, data in {
            "fire": tone(0.09, 900, 300, 0.25, 0.22, "saw"), "foe_fire": tone(0.1, 420, 180, 0.3, 0.16, "saw"), "hit": tone(0.08, 260, 120, 0.7, 0.4),
            "boom": tone(0.7, 110, 30, 0.85, 0.7), "scan": tone(0.18, 700, 1100, 0, 0.25), "tow": chain(tone(0.08, 300, 340), tone(0.12, 420, 440)),
            "bank": chain(tone(0.12, 520, 520), tone(0.12, 660, 660), tone(0.3, 880, 880)), "warn": chain(tone(0.22, 440, 430, 0, 0.45), tone(0.3, 330, 320, 0, 0.45)),
            "storm": tone(1.4, 70, 50, 0.7, 0.6), "press": tone(0.04, 620, 560, 0, 0.2), "ready": chain(tone(0.14, 587, 587), tone(0.14, 784, 784), tone(0.26, 988, 988)),
            "bad": tone(0.2, 200, 150, 0.1, 0.35, "saw"), "level": chain(*(tone(0.11, f, f) for f in (523, 659, 784)), tone(0.4, 1046, 1046)),
            "dash": tone(0.22, 300, 900, 0.5, 0.3), "wave": tone(0.4, 160, 60, 0.5, 0.5),
        }.items():
            self.bank[name] = pygame.mixer.Sound(buffer=data)

    def play(self, name: str, near: float = 1.0) -> None:
        sound = self.bank.get(name)
        if sound is not None and self.volume * near > 0.02:
            sound.set_volume(self.volume * near)
            sound.play()
