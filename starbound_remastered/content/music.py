"""Music (SH-018, recomposed): five cinematic space tracks, composed and rendered by ``audio/composer.py``,
and since the Lunar Frontier a sixth, "approach", between space and a surface (SHR-019).

A track is a key, a tempo, a chord progression and a form: sections, each a number of bars and the set
of parts (instruments) that play in it. Each track is one seamless loop. The last section leads back into
the first, and notes and reverb that ring past the end continue at the start.

The composer writes the actual notes from this: voice-led chords, a melody developed from a seeded
motif, arpeggios, bass lines and drum patterns. The same definition always gives the same music.

Parts: drone, pad, strings, choir, wash, shimmer, pulsar (ambient); bells, glass, harp, epiano, mallets,
arp (keys); lead (the track's melody instrument), brass; sub, ostinato (bass); kick, snare, clap, hats,
shaker, toms, taiko, handdrum, spiccato, boom, riser (rhythm and transitions).
"""

from __future__ import annotations

from dataclasses import dataclass, field

SCALES: dict[str, tuple[int, ...]] = {
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
}

CHORDS: dict[str, tuple[int, ...]] = {
    "5": (0, 7, 12),
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "add9": (0, 4, 7, 14),
    "madd9": (0, 3, 7, 14),
    "6": (0, 4, 7, 9),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "7sus4": (0, 5, 7, 10),
    "maj9": (0, 4, 7, 11, 14),
    "min9": (0, 3, 7, 10, 14),
    "maj7#11": (0, 4, 7, 11, 18),
}

PARTS = frozenset({
    "drone", "pad", "strings", "choir", "wash", "shimmer", "pulsar",
    "bells", "glass", "harp", "epiano", "mallets", "arp",
    "lead", "brass",
    "sub", "ostinato",
    "kick", "snare", "clap", "hats", "shaker", "toms", "taiko", "handdrum", "spiccato", "boom", "riser",
})


@dataclass(frozen=True)
class Chord:
    root: int  # semitones above the key
    quality: str
    bars: int = 2

    def __post_init__(self) -> None:
        if self.quality not in CHORDS:
            raise ValueError(f"unknown chord quality {self.quality!r}")


@dataclass(frozen=True)
class Section:
    name: str
    bars: int
    parts: tuple[str, ...]  # sorted, so the definition's repr (the cache key) is the same in every process
    intensity: float = 0.5  # 0-1: dynamics and brightness

    def __post_init__(self) -> None:
        unknown = set(self.parts) - PARTS
        if unknown:
            raise ValueError(f"unknown parts {sorted(unknown)}")


def S(name: str, bars: int, parts: str, intensity: float = 0.5) -> Section:  # noqa: N802 - reads like a table
    return Section(name, bars, tuple(sorted(set(parts.split()))), intensity)


@dataclass(frozen=True)
class TrackDef:
    name: str
    title: str
    bpm: float
    key: int  # MIDI note of the key's root, bass register
    scale: str
    progression: tuple[Chord, ...]
    sections: tuple[Section, ...]
    seed: int = 1
    room: str = "space"
    lead: str = "glass"  # the instrument of the "lead" part: glass, brass, flute, bells, strings, harp
    arp: str = "up"  # arpeggio pattern: up, updown, pulse, ostinato
    drums: str = "none"  # drum pattern family: none, pop, battle, hand, cinematic
    swing: float = 0.0
    loudness: float = -19.0  # target RMS level of the mix, dBFS
    tags: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if self.scale not in SCALES:
            raise ValueError(f"unknown scale {self.scale!r}")
        if not self.progression or not self.sections:
            raise ValueError("a track needs a progression and sections")
        if not 40 <= self.bpm <= 200:
            raise ValueError("tempo out of range")

    @property
    def beat(self) -> float:
        return 60.0 / self.bpm

    @property
    def bars(self) -> int:
        return sum(s.bars for s in self.sections)

    @property
    def duration(self) -> float:
        return self.bars * 4 * self.beat


C = Chord

TRACK_LIST: tuple[TrackDef, ...] = (
    # Title: hopeful and wide. D major with a lydian IV; the theme passes from bells to horns to full orchestra.
    TrackDef(
        "title", "Horizons", 76, 38, "ionian",
        (C(0, "maj9"), C(9, "min9"), C(5, "maj7#11"), C(7, "sus4"),
         C(9, "min9"), C(5, "maj9"), C(2, "min9"), C(7, "7sus4")),
        (S("dawn", 8, "drone pad wash shimmer", 0.2),
         S("theme", 8, "drone pad bells sub harp shimmer", 0.4),
         S("rise", 8, "pad strings choir lead sub harp toms riser", 0.65),
         S("summit", 8, "pad strings choir lead brass sub taiko boom harp shimmer", 0.95),
         S("afterglow", 8, "drone pad bells wash shimmer", 0.3)),
        seed=11, room="hall", lead="brass", drums="cinematic", loudness=-18.5),
    # Deep space: vast and slow. A minor, drifting chords, a lonely glass melody and pulsar ticks.
    TrackDef(
        "space", "Deep Drift", 60, 33, "aeolian",
        (C(0, "madd9", 4), C(8, "maj7", 4), C(3, "maj9", 4), C(7, "min7", 4),
         C(0, "madd9", 4), C(5, "min9", 4), C(8, "maj7#11", 4), C(10, "sus2", 4)),
        (S("void", 8, "drone wash pulsar shimmer", 0.15),
         S("drift", 8, "drone pad sub bells pulsar wash", 0.3),
         S("signal", 8, "pad choir lead sub shimmer pulsar", 0.45),
         S("nebula", 8, "pad strings choir sub shimmer wash", 0.55),
         S("return", 8, "drone pad bells wash pulsar", 0.25)),
        seed=23, room="space", lead="glass", loudness=-21.0),
    # Station: warm, modern and busy. F major, electric piano, a plucked arpeggio with delay, a light groove.
    TrackDef(
        "station", "Orbital Commons", 100, 41, "ionian",
        (C(0, "maj9"), C(9, "min9"), C(5, "maj7"), C(7, "7sus4"),
         C(4, "min7"), C(9, "min9"), C(2, "min9"), C(7, "sus4")),
        (S("arrival", 8, "pad arp shaker wash", 0.3),
         S("concourse", 16, "pad arp epiano sub kick clap hats shaker", 0.55),
         S("market", 8, "arp epiano sub kick clap hats shaker lead", 0.7),
         S("observation", 8, "pad epiano arp shimmer", 0.35),
         S("concourse2", 8, "pad arp epiano sub kick clap hats shaker lead", 0.6)),
        seed=37, room="hall", lead="bells", arp="updown", drums="pop", swing=0.12, loudness=-18.0),
    # Planet surface: mysterious and open. C lydian, kalimba patterns, distant voices, a flute.
    TrackDef(
        "surface", "Alien Soil", 66, 36, "lydian",
        (C(0, "maj7#11"), C(2, "add9"), C(11, "min7"), C(4, "min9"),
         C(9, "min9"), C(2, "sus2"), C(7, "maj7"), C(2, "sus4")),
        (S("landing", 8, "drone wash mallets", 0.25),
         S("survey", 8, "drone choir sub mallets handdrum", 0.4),
         S("ruins", 8, "pad lead mallets sub handdrum shaker", 0.55),
         S("vista", 8, "pad strings choir lead mallets sub handdrum shaker shimmer", 0.7),
         S("dusk", 4, "drone mallets wash", 0.25)),
        seed=41, room="outdoor", lead="flute", drums="hand", loudness=-19.5),
    # Combat: E phrygian at 132 bpm. Spiccato strings, a driving saw ostinato, taiko and brass.
    TrackDef(
        "combat", "Hostile Contact", 132, 40, "phrygian",
        (C(0, "5", 1), C(1, "maj", 1), C(0, "min", 1), C(10, "maj", 1),
         C(8, "maj", 1), C(10, "maj", 1), C(0, "min", 1), C(1, "maj", 1)),
        (S("contact", 8, "ostinato spiccato taiko boom riser", 0.55),
         S("engage", 16, "ostinato spiccato kick snare hats taiko brass strings toms", 0.8),
         S("evade", 8, "spiccato choir taiko pad sub riser", 0.6),
         S("assault", 16, "ostinato spiccato kick snare hats taiko brass strings choir lead toms boom", 1.0),
         S("regroup", 8, "ostinato spiccato taiko toms riser", 0.65)),
        seed=53, room="hall", lead="brass", arp="ostinato", drums="battle", loudness=-17.0),
    # Approach (the Lunar Frontier): the bridge between the drift of space and a surface. D dorian at 56 bpm,
    # held strings and a slow bell line over a pulse that quickens as the ground comes up, then settles.
    TrackDef(
        "approach", "Long Descent", 56, 38, "dorian",
        (C(0, "min9", 4), C(10, "maj7", 4), C(5, "add9", 4), C(7, "sus4", 4),
         C(3, "maj7#11", 4), C(10, "add9", 4), C(5, "maj9", 4), C(7, "7sus4", 4)),
        (S("terminator", 8, "drone wash pulsar shimmer", 0.2),
         S("orbit", 8, "drone pad sub bells pulsar", 0.35),
         S("burn", 8, "pad strings sub bells pulsar riser", 0.5),
         S("descent", 8, "pad strings choir sub bells pulsar boom", 0.6),
         S("contact", 8, "drone pad bells wash shimmer", 0.25)),
        seed=61, room="space", lead="bells", loudness=-21.0),
)

TRACKS: dict[str, TrackDef] = {t.name: t for t in TRACK_LIST}
