"""The composer: turns a :class:`~starbound_remastered.content.music.TrackDef` into a mixed stereo loop.

How the music is written:

* **Harmony:** the progression cycles through the form. Each chord is voiced in four parts, choosing the
  voicing that covers the chord's colour tones and moves least from the previous chord (voice leading).
* **Melody:** a seeded motif (a rhythm and a contour) is developed in four-phrase sentences: statement,
  repetition fitted to the new chord, variation, and a cadence that lands on a chord tone. Notes on
  strong beats are drawn to chord tones, notes between move by step through the scale.
* **Accompaniment:** pads and choirs hold the voicings; harps and arpeggios break them; basses follow the
  chord roots in a pattern per track; drums follow the track's pattern family, with fills at section ends.
* **Form:** every section switches parts on or off and sets the intensity, which drives loudness and
  brightness. Transitions get risers and impacts where the track asks for them.

How it is mixed: each part goes to a dry bus (or a side-chained one that ducks under the kick), and sends
to a convolution reverb (the track's room) and a dotted-eighth ping-pong delay. All of it is circular, so
the render is an exact loop. The master is EQ'd, brought to the track's loudness and soft-limited.

A track takes a few seconds to render with numpy; the audio manager caches the result on disk.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from starbound_remastered.audio import dsp
from starbound_remastered.audio import instruments as ins
from starbound_remastered.audio.dsp import F32, SR
from starbound_remastered.content.music import CHORDS, SCALES, Section, TrackDef

COMPOSER_VERSION = 1  # bump when the output changes, to invalidate cached renders


@dataclass(frozen=True)
class Mix:
    gain: float
    reverb: float = 0.3
    delay: float = 0.0
    duck: bool = False  # side-chained under the kick


MIX: dict[str, Mix] = {
    "drone": Mix(0.9, 0.5),
    "pad": Mix(0.45, 0.45, duck=True),
    "strings": Mix(1.0, 0.42),
    "choir": Mix(0.85, 0.55),
    "wash": Mix(1.2, 0.6),
    "shimmer": Mix(1.0, 0.7, 0.3),
    "pulsar": Mix(1.1, 0.5, 0.35),
    "bells": Mix(1.1, 0.5, 0.25),
    "glass": Mix(0.8, 0.5, 0.2),
    "harp": Mix(0.75, 0.38, 0.15),
    "epiano": Mix(0.85, 0.3, 0.12),
    "mallets": Mix(0.85, 0.35, 0.28),
    "arp": Mix(0.9, 0.25, 0.45, duck=True),
    "lead": Mix(1.6, 0.4, 0.2),
    "brass": Mix(0.9, 0.38),
    "sub": Mix(0.75, 0.0, duck=True),
    "ostinato": Mix(0.85, 0.08, duck=True),
    "kick": Mix(1.0, 0.05),
    "snare": Mix(1.5, 0.25),
    "clap": Mix(1.8, 0.3, 0.1),
    "hats": Mix(1.6, 0.1),
    "shaker": Mix(1.8, 0.15),
    "toms": Mix(0.85, 0.3),
    "taiko": Mix(0.75, 0.35),
    "handdrum": Mix(0.8, 0.3),
    "spiccato": Mix(1.6, 0.25),
    "boom": Mix(0.85, 0.45),
    "riser": Mix(0.55, 0.4),
}

# Lead instruments: (MIDI octave above the key's root, renderer)
LEAD_OCTAVE = {"brass": 2, "glass": 3, "flute": 3, "bells": 3, "strings": 2, "harp": 3}

# Melody rhythms: (onset, length) in beats over a two-bar phrase.
RHYTHMS: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {
    "slow": (((0, 3), (3, 1), (4, 4)), ((0, 2), (2, 1), (3, 1), (4, 4)), ((0, 1.5), (1.5, 0.5), (2, 2), (4, 3), (7, 1)),
             ((1, 1), (2, 2), (4, 2), (6, 2))),
    "mid": (((0, 1), (1, 0.5), (1.5, 1.5), (3, 1), (4, 2), (6, 2)), ((0, 1.5), (1.5, 0.5), (2, 1), (3, 1), (4, 4)),
            ((0.5, 0.5), (1, 1), (2, 1.5), (3.5, 0.5), (4, 3)), ((0, 0.75), (0.75, 0.75), (1.5, 2.5), (4, 2), (6, 1),
                                                                  (7, 1))),
}


@dataclass
class Bar:
    index: int
    start: float  # seconds
    section: Section
    section_index: int
    bar_in_section: int
    chord_root: int  # MIDI, bass register
    chord_tones: tuple[int, ...]  # intervals above the root
    chord_start: bool  # the first bar of a chord
    chord_bars: int  # bars the chord lasts from here

    @property
    def intensity(self) -> float:
        return self.section.intensity

    @property
    def last_in_section(self) -> bool:
        return self.bar_in_section == self.section.bars - 1

    @property
    def pitch_classes(self) -> set[int]:
        return {(self.chord_root + i) % 12 for i in self.chord_tones}


def voicing(root: int, tones: tuple[int, ...], previous: list[int] | None, low: int = 52, high: int = 76,
            voices: int = 4) -> list[int]:
    """Choose ``voices`` notes in [low, high] that cover the chord and move least from ``previous``."""
    pcs = [(root + t) % 12 for t in tones]
    want = set(pcs)
    colour = {(root + t) % 12 for t in tones if t % 12 not in (0, 7)}  # thirds, sevenths, ninths, elevenths
    candidates = [m for m in range(low, high + 1) if m % 12 in want]
    centre = (low + high) / 2
    best: tuple[float, list[int]] | None = None
    for combo in itertools.combinations(candidates, min(voices, len(candidates))):
        notes = list(combo)
        covered = {m % 12 for m in notes}
        score = 6.0 * len(want - covered) + 8.0 * len(colour - covered)
        gaps = np.diff(notes)
        score += 4.0 * int(np.sum(gaps < 2)) + 1.5 * int(np.sum(gaps > 9))
        if previous:
            score += 0.5 * sum(abs(a - b) for a, b in zip(sorted(previous), notes))
        else:
            score += 0.3 * abs(float(np.mean(notes)) - centre)
        if best is None or score < best[0]:
            best = (score, notes)
    return best[1] if best else [root + 24 + t for t in tones[:voices]]


class Composer:
    def __init__(self, track: TrackDef) -> None:
        self.track = track
        self.beat = track.beat
        self.bar_len = 4 * self.beat
        self.n = dsp.samples(track.duration)
        self.rng = dsp.rng(track.seed)
        self.dry = np.zeros((2, self.n), dtype=F32)
        self.ducked = np.zeros((2, self.n), dtype=F32)
        self.rev = np.zeros((2, self.n), dtype=F32)
        self.dly = np.zeros((2, self.n), dtype=F32)
        self.energy: dict[str, float] = {}
        self.bars = self._timeline()
        self.scale = SCALES[track.scale]
        self._seed = track.seed * 7919
        self._voicings = self._voice_all()
        self._notes: dict[tuple, np.ndarray] = {}

    # Structure ------------------------------------------------------------------------------------------
    def _timeline(self) -> list[Bar]:
        bars: list[Bar] = []
        chords = itertools.cycle(self.track.progression)
        chord = next(chords)
        left = chord.bars
        index = 0
        for s_index, section in enumerate(self.track.sections):
            for b in range(section.bars):
                if left == 0:
                    chord = next(chords)
                    left = chord.bars
                bars.append(Bar(index, index * self.bar_len, section, s_index, b, self.track.key + chord.root,
                                CHORDS[chord.quality], left == chord.bars, left))
                left -= 1
                index += 1
        return bars

    def _voice_all(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        previous = None
        for bar in self.bars:
            if bar.chord_start:
                previous = voicing(bar.chord_root, bar.chord_tones, previous)
            out[bar.index] = previous  # type: ignore[assignment]
        return out

    def seed(self) -> int:
        self._seed += 1
        return self._seed

    def playing(self, part: str) -> list[Bar]:
        return [b for b in self.bars if part in b.section.parts]

    def chord_spans(self, part: str) -> list[tuple[Bar, int]]:
        """(first bar, bars) for every chord, clipped to the sections where ``part`` plays."""
        spans: list[tuple[Bar, int]] = []
        for bar in self.playing(part):
            prev = spans[-1] if spans else None
            if prev and not bar.chord_start and prev[0].index + prev[1] == bar.index:
                spans[-1] = (prev[0], prev[1] + 1)
            else:
                spans.append((bar, 1))
        return spans

    def section_spans(self, part: str) -> list[tuple[Bar, int]]:
        spans: list[tuple[Bar, int]] = []
        for bar in self.playing(part):
            prev = spans[-1] if spans else None
            if prev and prev[0].index + prev[1] == bar.index:
                spans[-1] = (prev[0], prev[1] + 1)
            else:
                spans.append((bar, 1))
        return spans

    def degree_midi(self, degree: int, octave: int) -> int:
        return self.track.key + 12 * (octave + degree // 7) + self.scale[degree % 7]

    def chord_degrees(self, bar: Bar) -> list[int]:
        pcs = bar.pitch_classes
        return [d for d in range(7) if (self.track.key + self.scale[d]) % 12 in pcs]

    # Placing --------------------------------------------------------------------------------------------
    def add(self, part: str, signal: np.ndarray, time: float, pan: float | None = None, gain: float = 1.0) -> None:
        mix = MIX[part]
        sig = signal * (mix.gain * gain)
        if sig.ndim == 1:
            sig = dsp.pan(sig, pan or 0.0)
        elif pan:
            sig = sig * np.array([[min(1.0, 1 - pan)], [min(1.0, 1 + pan)]], dtype=F32)
        start = int(round(time * SR))
        dsp.place(self.ducked if mix.duck else self.dry, sig, start)
        if mix.reverb:
            dsp.place(self.rev, sig * mix.reverb, start)
        if mix.delay:
            dsp.place(self.dly, sig * mix.delay, start)
        self.energy[part] = self.energy.get(part, 0.0) + float(np.sum(np.square(sig, dtype=np.float64)))

    def note(self, fn, *args, variants: int = 3, **kw) -> np.ndarray:  # type: ignore[no-untyped-def]
        """A short note from ``fn(*args, seed, **kw)``, cached: velocity-like float arguments are rounded so
        repeated notes reuse a render. ``variants`` round-robin seeds keep repeats from sounding identical."""
        key_args = tuple((round(a * 20) / 20 if a < 1.5 else round(a, 2)) if isinstance(a, float) else a for a in args)
        variant = int(self.rng.integers(variants))
        key = (fn.__name__, key_args, tuple(sorted(kw.items())), variant)
        cached = self._notes.get(key)
        if cached is None:
            cached = fn(*key_args, self.track.seed * 101 + variant * 7 + len(self._notes), **kw)
            self._notes[key] = cached
        return cached

    def human(self, amount: float = 0.008) -> float:
        return float(self.rng.normal(0, amount))

    def swing(self, beat_pos: float) -> float:
        """Delay off-beat sixteenths by the track's swing (in seconds)."""
        sixteenth = round(beat_pos * 4) % 2 == 1
        return self.track.swing * self.beat / 4 if sixteenth else 0.0

    # Parts ----------------------------------------------------------------------------------------------
    def compose(self) -> None:
        parts = set().union(*(s.parts for s in self.track.sections))
        for part in sorted(parts):
            getattr(self, f"_{part}")()

    def _drone(self) -> None:
        root = self.track.key - 12 if self.track.key >= 36 else self.track.key
        for first, count in self.section_spans("drone"):
            dur = count * self.bar_len + 4.0
            sig = ins.drone(dsp.midi_hz(root), dur, self.seed())
            sig = dsp.fade(sig, 3.0, 3.5)
            self.add("drone", sig, first.start - 2.0, gain=0.6 + 0.4 * first.intensity)

    def _pad(self) -> None:
        for first, count in self.chord_spans("pad"):
            dur = count * self.bar_len
            for i, midi in enumerate(self._voicings[first.index]):
                sig = ins.pad(dsp.midi_hz(midi), dur + 0.3, 0.6 + 0.4 * first.intensity, self.seed(),
                              bright=0.15 + 0.6 * first.intensity, attack=min(2.0, dur * 0.4))
                self.add("pad", sig, first.start + self.human(0.02), pan=-0.4 + 0.8 * i / 3)

    def _strings(self) -> None:
        combat = self.track.arp == "ostinato"
        for first, count in self.chord_spans("strings"):
            dur = count * self.bar_len
            notes = [m + 12 for m in self._voicings[first.index]] if combat else \
                [first.chord_root + 12] + [m for m in self._voicings[first.index][:3]]
            for i, midi in enumerate(notes):
                sig = ins.strings(dsp.midi_hz(midi), dur, 0.5 + 0.5 * first.intensity, self.seed(),
                                  attack=0.2 if combat else 0.6)
                self.add("strings", sig, first.start + self.human(0.015), pan=-0.5 + i / 3, gain=1.0)

    def _choir(self) -> None:
        for first, count in self.chord_spans("choir"):
            dur = count * self.bar_len
            vowel = "ah" if first.intensity > 0.6 else "oo" if first.intensity < 0.4 else "oh"
            for i, midi in enumerate(self._voicings[first.index][:3]):
                sig = ins.choir(dsp.midi_hz(midi), dur, 0.4 + 0.6 * first.intensity, self.seed(), vowel)
                self.add("choir", sig, first.start + self.human(0.03), pan=-0.3 + 0.3 * i)

    def _wash(self) -> None:
        for first, count in self.section_spans("wash"):
            dur = count * self.bar_len + 4.0
            sig = dsp.fade(ins.wash(dur, self.seed(), 700 + 600 * first.intensity), 3.0, 3.0)
            self.add("wash", sig, first.start - 2.0)

    def _shimmer(self) -> None:
        scale = [self.scale[d] for d in (0, 2, 4, 6, 1)]
        for first, count in self.section_spans("shimmer"):
            dur = count * self.bar_len
            sig = ins.shimmer(dur, self.seed(), self.track.key + 48, scale, 2.0 + 3.0 * first.intensity)
            self.add("shimmer", dsp.fade(sig, 1.0, 1.0), first.start)

    def _pulsar(self) -> None:
        period = 1.37
        for first, count in self.section_spans("pulsar"):
            t = first.start + 0.31
            end = first.start + count * self.bar_len
            k = 0
            while t < end:
                n = dsp.samples(0.25)
                ping = dsp.sine(2350, n) * dsp.decay(n, 0.06, 0.0005) + \
                    dsp.filt(dsp.noise(n, 900 + k), dsp.highpass(3000)) * dsp.decay(n, 0.004, 0.0002) * 0.5
                ping += dsp.sine(118, n) * dsp.decay(n, 0.12, 0.002) * 0.6
                fade_level = min(1.0, (t - first.start) / 6.0, (end - t) / 6.0)
                self.add("pulsar", ping * 0.25 * fade_level, t, pan=math.sin(k * 0.37) * 0.7)
                t += period
                k += 1

    def _bells(self) -> None:
        for bar in self.playing("bells"):
            degrees = self.chord_degrees(bar)
            hits = 2 if bar.intensity < 0.35 else 3
            for _ in range(hits):
                if self.rng.random() < 0.3:
                    continue
                beat = float(self.rng.choice([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5]))
                d = int(self.rng.choice(degrees))
                midi = self.degree_midi(d, 4 + int(self.rng.random() < 0.3))
                sig = self.note(ins.bells, dsp.midi_hz(midi), 0.4 + 0.4 * float(self.rng.random()), t60=3.5)
                self.add("bells", sig, bar.start + beat * self.beat + self.human(), pan=float(self.rng.uniform(-0.6, 0.6)))

    def _glass(self) -> None:
        self._bells()

    def _harp(self) -> None:
        for bar in self.playing("harp"):
            voices = self._voicings[bar.index]
            notes = [bar.chord_root + 12] + voices + [v + 12 for v in voices[:2]]
            step = 0.5 if bar.intensity > 0.5 else 1.0
            count = int(4 / step)
            for i in range(count):
                if bar.intensity < 0.5 and i % 2 and self.rng.random() < 0.5:
                    continue
                midi = notes[i % len(notes)]
                sig = self.note(ins.pluck, dsp.midi_hz(midi), 0.45 + 0.3 * bar.intensity, t60=2.2, bright=0.4)
                self.add("harp", sig, bar.start + i * step * self.beat + self.human(0.006), pan=-0.5 + i / count)

    def _epiano(self) -> None:
        for bar in self.playing("epiano"):
            voices = self._voicings[bar.index]
            sparse = bar.intensity < 0.45
            hits = ((0.0, 4.0),) if sparse else ((0.0, 1.5), (1.5, 1.0), (2.5, 1.5)) if bar.index % 2 == 0 else \
                ((0.0, 1.0), (1.0, 0.5), (2.5, 1.5))
            for onset, length in hits:
                vel = 0.5 + 0.3 * bar.intensity - (0.1 if onset % 1 else 0)
                for j, midi in enumerate(voices):
                    sig = self.note(ins.epiano, dsp.midi_hz(midi), length * self.beat, vel)
                    self.add("epiano", sig, bar.start + onset * self.beat + self.swing(onset) + j * 0.004 + self.human(0.004),
                             pan=-0.25 + 0.5 * j / 3)

    def _mallets(self) -> None:
        groups = (3, 3, 2, 3, 3, 2)  # eighths
        for bar in self.playing("mallets"):
            degrees = self.chord_degrees(bar)
            pos = 0
            order = [0, 2, 1, 3, 2, 4]
            for g_i, g in enumerate(groups[:3] if bar.intensity < 0.4 else groups[:3]):
                for k in range(g):
                    if pos >= 8:
                        break
                    if bar.intensity < 0.35 and k > 0 and self.rng.random() < 0.55:
                        pos += 1
                        continue
                    d = degrees[order[(g_i + k) % len(order)] % len(degrees)] + (7 if k == g - 1 else 0)
                    midi = self.degree_midi(d, 3)
                    vel = 0.7 if k == 0 else 0.45
                    sig = self.note(ins.mallet, dsp.midi_hz(midi), vel, kind="kalimba")
                    self.add("mallets", sig, bar.start + pos * self.beat / 2 + self.human(0.006),
                             pan=0.5 * math.sin(pos * 1.3 + bar.index))
                    pos += 1

    def _arp(self) -> None:
        pattern = (0, 1, 2, 3, 4, 3, 2, 1) if self.track.arp == "updown" else (0, 1, 2, 3, 4, 5, 6, 7)
        for bar in self.playing("arp"):
            voices = self._voicings[bar.index]
            notes = sorted(voices) + [v + 12 for v in sorted(voices)]
            for i in range(16):
                if bar.intensity < 0.4 and i % 2:
                    continue
                midi = notes[pattern[i % len(pattern)] % len(notes)]
                accent = 1.0 if i % 4 == 0 else 0.7 if i % 2 == 0 else 0.5
                sig = self.note(ins.pluck, dsp.midi_hz(midi + 12), accent * (0.5 + 0.4 * bar.intensity), t60=0.7,
                                bright=0.25 + 0.5 * bar.intensity)
                onset = i / 4
                self.add("arp", sig, bar.start + onset * self.beat + self.swing(onset), pan=0.35 * math.sin(i * 0.8))

    # Melody ---------------------------------------------------------------------------------------------
    def _motif(self) -> tuple[tuple[tuple[float, float], ...], list[int]]:
        r = dsp.rng(self.track.seed * 31)
        kind = "slow" if self.track.bpm < 80 else "mid"
        rhythm = RHYTHMS[kind][int(r.integers(len(RHYTHMS[kind])))]
        contour = [0]
        for _ in range(len(rhythm) - 1):
            contour.append(contour[-1] + int(r.choice([-2, -1, -1, 1, 1, 2, 3, -3])))
        return rhythm, contour

    def _lead(self) -> None:
        rhythm, contour = self._motif()
        octave = LEAD_OCTAVE[self.track.lead]
        for first, count in self.section_spans("lead"):
            last_degree = 7
            for phrase in range(count // 2):
                bar = self.bars[first.index + 2 * phrase]
                kind = phrase % 4
                notes = list(zip(rhythm, contour))
                if kind == 2:  # variation: a new ending
                    notes = notes[:-2] + [((on, ln), c + int(self.rng.choice([-2, 2, 3])))
                                          for (on, ln), c in notes[-2:]]
                if kind == 3:  # cadence: shorter, ending on a long chord tone
                    notes = notes[:max(2, len(notes) - 2)]
                    (on, _), c = notes[-1]
                    notes[-1] = ((on, 8 - on), c)
                start = self._nearest_chord_degree(bar, 7 if kind in (0, 2) else last_degree)
                for (onset, length), step in notes:
                    at = bar if onset < 4 else self.bars[min(len(self.bars) - 1, bar.index + 1)]
                    degree = start + step
                    if onset % 2 == 0 or (kind == 3 and (onset, length) == notes[-1][0]):
                        degree = self._nearest_chord_degree(at, degree)
                    degree = max(3, min(14, degree))
                    midi = self.degree_midi(degree, octave)
                    vel = 0.55 + 0.35 * bar.intensity + (0.08 if onset % 2 == 0 else 0)
                    self._lead_note(midi, length * self.beat, vel, bar.start + onset * self.beat)
                    last_degree = degree

    def _nearest_chord_degree(self, bar: Bar, degree: int) -> int:
        targets = [d + 7 * o for d in self.chord_degrees(bar) for o in range(-1, 3)]
        return min(targets, key=lambda d: (abs(d - degree), d))

    def _lead_note(self, midi: int, dur: float, vel: float, time: float) -> None:
        f = dsp.midi_hz(midi)
        kind = self.track.lead
        if kind == "brass":
            sig = ins.brass(f, dur, vel, self.seed())
        elif kind == "flute":
            sig = ins.flute(f, dur, vel, self.seed())
        elif kind == "bells":
            sig = self.note(ins.bells, f, vel, t60=2.5)
        elif kind == "strings":
            sig = ins.strings(f, dur, vel, self.seed(), attack=0.15, players=3)
        elif kind == "harp":
            sig = self.note(ins.pluck, f, vel, t60=2.0)
        else:
            sig = ins.glass_pad(f, dur, vel, self.seed())
        self.add("lead", sig, time + self.human(0.01), pan=0.05)

    def _brass(self) -> None:
        combat = self.track.arp == "ostinato"
        for bar in self.playing("brass"):
            low = [bar.chord_root + 12, bar.chord_root + 19, bar.chord_root + 24]
            if combat:
                if bar.index % 2 == 0:
                    hits = ((0.0, 0.6), (1.5, 0.4), (3.0, 0.9))
                else:
                    hits = ((0.0, 1.4), (2.5, 1.2))
                for onset, length in hits:
                    for i, midi in enumerate(low):
                        sig = ins.brass(dsp.midi_hz(midi), length * self.beat, 0.8 * bar.intensity + 0.2, self.seed(),
                                        attack=0.03, release=0.2)
                        self.add("brass", sig, bar.start + onset * self.beat, pan=-0.3 + 0.3 * i)
            elif bar.chord_start:
                dur = bar.chord_bars * self.bar_len
                for i, midi in enumerate(low):
                    sig = ins.brass(dsp.midi_hz(midi), dur, 0.75 * bar.intensity, self.seed(), attack=0.7, release=1.0)
                    self.add("brass", sig, bar.start, pan=-0.3 + 0.3 * i)

    # Bass -----------------------------------------------------------------------------------------------
    def _sub(self) -> None:
        for first, count in self.chord_spans("sub"):
            f = dsp.midi_hz(first.chord_root)
            if self.track.drums == "pop" and first.intensity >= 0.5:
                for b in range(count):
                    bar = self.bars[first.index + b]
                    for onset, length, octave in ((0, 1.25, 0), (1.5, 0.5, 0), (2.5, 1.0, 0), (3.5, 0.4, 12)):
                        self.add("sub", ins.sub(f * 2 ** (octave / 12), length * self.beat, 0.8, 0.08),
                                 bar.start + onset * self.beat + self.swing(onset))
            else:
                dur = count * self.bar_len
                self.add("sub", ins.sub(f, dur, 0.5 + 0.4 * first.intensity, 1.0), first.start)

    def _ostinato(self) -> None:
        accents = (1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0)
        for bar in self.playing("ostinato"):
            root = bar.chord_root
            while root > 45:
                root -= 12
            for i in range(16):
                acc = accents[i]
                midi = root + (12 if i in (6, 14) and bar.intensity > 0.7 else 0)
                vel = (0.95 if acc else 0.55) * (0.6 + 0.4 * bar.intensity)
                sig = self.note(ins.saw_bass, dsp.midi_hz(midi), self.beat / 4 * 0.9, vel)
                self.add("ostinato", sig, bar.start + i * self.beat / 4)

    def _spiccato(self) -> None:
        shape = (0, 0, 7, 0, 12, 0, 7, 0, 0, 0, 7, 0, 12, 7, 3 if self.track.scale == "phrygian" else 5, 0)
        for bar in self.playing("spiccato"):
            root = bar.chord_root + 12
            third = 1 if bar.chord_tones[1:2] == (3,) else 0
            for i in range(16):
                if bar.intensity < 0.6 and i % 2:
                    continue
                midi = root + shape[i] - (third if shape[i] == 3 else 0)
                vel = (0.9 if i % 4 == 0 else 0.6) * (0.6 + 0.4 * bar.intensity)
                self.add("spiccato", self.note(ins.spiccato, dsp.midi_hz(midi), vel),
                         bar.start + i * self.beat / 4 + self.human(0.004), pan=-0.2 if i % 2 else 0.2)

    # Drums ----------------------------------------------------------------------------------------------
    def _hits(self, part: str, pattern: tuple[float, ...], render, vel: float = 0.8,  # type: ignore[no-untyped-def]
              pan: float = 0.0, skip_last: bool = False) -> None:
        for bar in self.playing(part):
            if skip_last and bar.last_in_section:
                continue
            for onset in pattern:
                v = vel * (0.7 + 0.3 * bar.intensity) * (1.0 if onset % 1 == 0 else 0.8) * float(self.rng.uniform(0.9, 1.0))
                self.add(part, render(v), bar.start + onset * self.beat + self.swing(onset) + self.human(0.003), pan=pan)

    def _kick(self) -> None:
        pattern = (0, 0.75, 2, 2.75) if self.track.drums == "battle" else (0, 1.75, 2.5)
        self._hits("kick", pattern, lambda v: self.note(ins.kick, v, tight=self.track.drums == "battle"), 0.9)

    def _snare(self) -> None:
        self._hits("snare", (1, 3), lambda v: self.note(ins.snare, v), 0.85, skip_last=True)
        for bar in self.playing("snare"):
            if bar.last_in_section:  # a fill into the next section
                for i in range(8):
                    self.add("snare", self.note(ins.snare, 0.35 + 0.08 * i), bar.start + (2 + i / 4) * self.beat)

    def _clap(self) -> None:
        self._hits("clap", (1, 3), lambda v: self.note(ins.clap, v), 0.75)

    def _hats(self) -> None:
        if self.track.drums == "battle":
            pattern = tuple(i / 4 for i in range(16))
        else:
            pattern = (0.5, 1.5, 2.5, 3.5, 0.25, 1.25, 2.25, 3.25, 3.75)
        for bar in self.playing("hats"):
            for onset in pattern:
                v = (0.75 if onset % 0.5 == 0 else 0.4) * (0.6 + 0.4 * bar.intensity) * float(self.rng.uniform(0.85, 1))
                open_ = self.track.drums == "pop" and onset == 3.5 and bar.index % 2 == 1
                self.add("hats", self.note(ins.hat, v, open_=open_), bar.start + onset * self.beat + self.swing(onset),
                         pan=0.3)

    def _shaker(self) -> None:
        step = 0.25 if self.track.drums == "pop" else 0.5
        for bar in self.playing("shaker"):
            for i in range(int(4 / step)):
                onset = i * step
                v = (0.8 if i % 2 else 0.5) * (0.6 + 0.4 * bar.intensity)
                self.add("shaker", self.note(ins.shaker, v), bar.start + onset * self.beat + self.swing(onset),
                         pan=-0.35)

    def _toms(self) -> None:
        for bar in self.playing("toms"):
            if not bar.last_in_section and not (self.track.drums == "battle" and bar.bar_in_section % 4 == 3):
                continue
            pitches = (190, 160, 130, 105, 90, 80)
            count = 16 if bar.last_in_section else 4
            for i in range(count):
                onset = (4 - count / 4) + i / 4
                f = pitches[min(len(pitches) - 1, i * len(pitches) // count)]
                v = 0.5 + 0.5 * i / count
                self.add("toms", self.note(ins.tom, float(f), v), bar.start + onset * self.beat, pan=0.6 - 1.2 * i / count)

    def _taiko(self) -> None:
        if self.track.drums == "battle":
            pattern = (0, 1.5, 2.0, 3.0, 3.5)
        else:
            pattern = (0, 2.5)
        for bar in self.playing("taiko"):
            for onset in pattern:
                if bar.intensity < 0.7 and onset not in (0, 2.0, 2.5):
                    continue
                v = (1.0 if onset == 0 else 0.55) * (0.6 + 0.4 * bar.intensity)
                f = 62 if onset in (0, 2.0) else 88
                self.add("taiko", self.note(ins.taiko, v, f=f), bar.start + onset * self.beat + self.human(0.005),
                         pan=-0.25 if onset % 1 else 0.15)

    def _handdrum(self) -> None:
        pattern = ((0, 95, 0.9), (1.5, 95, 0.55), (2.5, 140, 0.7), (3.25, 140, 0.45), (3.5, 95, 0.6))
        for bar in self.playing("handdrum"):
            for onset, f, v in pattern:
                if bar.intensity < 0.45 and onset in (1.5, 3.25):
                    continue
                self.add("handdrum", self.note(ins.tom, float(f), v * (0.6 + 0.4 * bar.intensity)) * 0.7,
                         bar.start + onset * self.beat + self.human(0.008), pan=-0.2 if f < 120 else 0.25)

    def _boom(self) -> None:
        for first, _ in self.section_spans("boom"):
            self.add("boom", ins.boom(self.seed()), first.start)

    def _riser(self) -> None:
        for first, count in self.section_spans("riser"):
            length = min(count, 2) * self.bar_len
            end = first.start + count * self.bar_len
            self.add("riser", ins.riser(length, self.seed()), end - length)

    # Mixdown --------------------------------------------------------------------------------------------
    def mixdown(self) -> np.ndarray:
        ducked = self.ducked
        if "kick" in set().union(*(s.parts for s in self.track.sections)):
            pattern = (0, 0.75, 2, 2.75) if self.track.drums == "battle" else (0, 1.75, 2.5)
            ducked = ducked * dsp.gate_curve(self.n, self.beat, pattern, depth=0.45, release=0.6)
        echoes = dsp.delay(self.dly, self.beat * 0.75, 0.42, 5, pingpong=True, damp=4000)
        self.rev += echoes * 0.25
        wet = dsp.convolve(self.rev, dsp.room(self.track.room), circular=True)
        out = self.dry + ducked + echoes + wet * 0.7
        del wet, echoes
        out = dsp.filt(out, dsp.chain(dsp.highpass(30, 2), dsp.peak(250, -1.5, 1.5), dsp.shelf(8000, 1.5),
                                      dsp.lowpass(17500, 3)), circular=True)
        level = dsp.rms(out)
        if level > 0:
            out *= dsp.db(self.track.loudness) / level
        return dsp.limit(out, -1.0, 0.6)


def render_track(track: TrackDef) -> np.ndarray:
    """Compose and mix a track: a stereo float32 loop of ``track.duration`` seconds."""
    composer = Composer(track)
    composer.compose()
    return composer.mixdown()
