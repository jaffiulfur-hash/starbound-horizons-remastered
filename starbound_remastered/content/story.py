"""The story campaign: "The Meridian Signal", forty chapters in four parts, with cutscenes and voiced
transmissions.

* Part One, chapters 1-10: the signal, the Kestrel, the Archive, Halcyon, and the gate.
* Part Two, "The Deep Lanes", 11-20: through the gate to the lost Ninefold colony; the Concord Fleet; the
  Quiet wakes.
* Part Three, "The Quiet", 21-30: the wellspring of the first song, and the fleets united against the Quiet.
* Part Four, "Horizon's Song", 31-40: the heart of the Quiet, and the song that heals it.

A guided campaign: chapter one opens with a new game (or the next time an older save is loaded), and each
chapter starts a little after the previous one ends. Between chapters the galaxy is open: contracts, mining
and exploring all carry on as before.

The data here is pure description: who speaks (:class:`Character`), what they say (:data:`SCRIPTS`, voiced
by ``audio/voice.py``), the in-engine cutscenes (:data:`CUTSCENES`) and the chapters' objectives
(:data:`CHAPTERS`). ``sim/story.py`` runs it. Targets are roles (``home``, ``signal``, ``kestrel``...) that
the story engine resolves to real places in the player's procedural galaxy when a chapter begins, so no
line of voiced dialogue names a place that could differ between galaxies.
"""

from __future__ import annotations

from dataclasses import dataclass

FX = frozenset({"radio", "clean", "ai", "alien", "chorus", "distress"})
STEP_KINDS = frozenset({"talk", "cutscene", "goto", "dock", "hold", "destroy", "collect", "deliver", "land",
                        "contact", "wait"})
SHOT_KINDS = frozenset({"card", "orbit", "chase", "reveal", "wide", "flyby", "target"})
TARGET_ROLES = frozenset({"", "home", "signal", "kestrel", "haven", "envoy", "archive", "backup", "staging",
                          "gate", "lantern", "colony", "bastion", "drift", "wellspring", "picket", "hollow", "heart",
                          # side quests (``content/sidequests.py``): their own places, bound when offered
                          "giver", "site", "site2"})


@dataclass(frozen=True)
class Character:
    id: str
    name: str
    role: str
    voice: int  # speaker of the multi-speaker voice model (en_US libritts_r, 904 voices)
    fx: str  # how the voice reaches the player: radio, clean, ai, alien, chorus, distress
    color: str  # palette name for the portrait and name plate
    portrait: str  # human | ai | alien | chorus | narrator
    rate: float = 1.0  # speaking pace: >1 slower (the model's length scale)
    layer: int = -1  # a second speaker mixed under the first (the chorus)

    def __post_init__(self) -> None:
        if self.fx not in FX:
            raise ValueError(f"{self.id}: unknown voice fx {self.fx!r}")


@dataclass(frozen=True)
class Line:
    speaker: str
    text: str


@dataclass(frozen=True)
class Shot:
    kind: str
    seconds: float
    caption: str = ""  # large centred text (chapter cards)
    caption2: str = ""  # its subtitle

    def __post_init__(self) -> None:
        if self.kind not in SHOT_KINDS:
            raise ValueError(f"unknown shot {self.kind!r}")


@dataclass(frozen=True)
class Cutscene:
    id: str
    shots: tuple[Shot, ...]
    script: str = ""  # voiced lines played over the shots (the shots stretch to fit them)
    target: str = ""  # role the camera looks towards, when the shot needs a subject
    music: str | None = None  # a track for the scene, or None to keep the current one
    finale: bool = False


@dataclass(frozen=True)
class Step:
    kind: str
    target: str = ""  # a role in TARGET_ROLES
    text: str = ""  # the objective line; {target} is replaced by the resolved place's name
    script: str = ""  # transmission when the step begins (talk: the step itself)
    done: str = ""  # transmission when it is completed
    amount: float = 0.0  # hold: seconds; collect/deliver: units; wait: seconds
    resource: str = ""
    waves: tuple[tuple[str, ...], ...] = ()  # destroy (and hold): hostile classes per wave

    def __post_init__(self) -> None:
        if self.kind not in STEP_KINDS:
            raise ValueError(f"unknown step kind {self.kind!r}")
        if self.target not in TARGET_ROLES:
            raise ValueError(f"unknown target role {self.target!r}")


@dataclass(frozen=True)
class Chapter:
    number: int
    id: str
    title: str
    summary: str  # for the journal
    steps: tuple[Step, ...]
    reward: int
    delay: float = 45.0  # seconds of play after the previous chapter before this one opens


# Cast --------------------------------------------------------------------------------------------------
CHARACTERS: dict[str, Character] = {c.id: c for c in (
    Character("narrator", "", "", 36, "clean", "white", "narrator", rate=1.12),
    Character("varga", "Cmdr. Ilsa Varga", "Meridian Relay", 657, "radio", "sky", "human", rate=1.0),
    Character("kit", "Kit Oduya", "Relay Engineering", 450, "radio", "lime", "human", rate=0.95),
    Character("reyes", "Dr. Tomas Reyes", "Survey Ship Kestrel", 414, "radio", "gold", "human", rate=1.05),
    Character("reyes_sos", "Dr. Tomas Reyes", "Distress Beacon", 414, "distress", "gold", "human", rate=1.05),
    Character("sable", "Captain Sable", "Black Comet Syndicate", 594, "radio", "orange", "human", rate=1.08),
    Character("halcyon", "HALCYON", "Station Mind", 810, "ai", "ice", "ai", rate=1.1),
    Character("envoy", "The Envoy", "First Speakers", 135, "alien", "orchid", "alien", rate=1.2),
    Character("chorus", "The Chorus", "Unknown Source", 738, "chorus", "violet", "chorus", rate=1.25, layer=171),
)}


def _s(*lines: tuple[str, str]) -> tuple[Line, ...]:
    return tuple(Line(speaker, text) for speaker, text in lines)


# Dialogue -------------------------------------------------------------------------------------------------
SCRIPTS: dict[str, tuple[Line, ...]] = {
    # 1. First Light
    "c1": _s(("narrator", "Three centuries after the long expansion, the frontier had gone quiet."),
             ("narrator", "Pilots like you made a living out here. Mining, hauling, keeping the lights on "
                          "between the stars."),
             ("narrator", "Then, on an ordinary morning, the Meridian Relay heard a voice that should not exist.")),
    "t1a": _s(("varga", "Pilot, this is Commander Ilsa Varga, Meridian Relay. Are you receiving?"),
              ("varga", "Good. I have work that can't go through the contract boards. Dock with the Relay, "
                        "and I'll brief you in person.")),
    "t1b": _s(("varga", "Thanks for coming in. Three days ago our survey ship, the Kestrel, went silent on a "
                        "routine sweep."),
              ("varga", "Its last burst carried something buried in the static. A pattern. My analysts call it "
                        "a signal. I call it a problem."),
              ("varga", "I'm sending you the strongest return. Go out there and listen.")),
    # 2. Static
    "c2": _s(("reyes_sos", "Kestrel to Meridian. The readings are impossible. It's answering us. It's answering."),
             ("narrator", "Out past the charted lanes, something was still calling.")),
    "t2a": _s(("kit", "Hey, pilot! Kit Oduya, Relay engineering. The commander patched me in."),
              ("kit", "I need a clean recording. Stay close to the source and keep your speed down. "
                      "Thirty seconds should do it.")),
    "t2b": _s(("kit", "Got it. Oh. That's not noise. It's structured. Layered, like a chord."),
              ("varga", "And underneath it, the Kestrel's beacon. They were alive when it was sent. "
                        "Come home, pilot. We need to build something.")),
    # 3. Raw Materials
    "c3": _s(("kit", "To decode that signal I need a resonance array, and the Relay's stores are empty."),
             ("kit", "So. How do you feel about rocks?")),
    "t3a": _s(("kit", "Metallic asteroids carry the most iron. Look for the dark grey ones and let the laser "
                      "do the work."),),
    "t3b": _s(("kit", "That's plenty! Bring it home and I'll start the build."),),
    "t3c": _s(("kit", "Perfect. Give me a few hours with this, and we'll hear what the stars are saying."),),
    # 4. Black Comet
    "c4": _s(("kit", "The array works. The signal is a map, and its first mark is the Kestrel's last position."),
             ("sable", "Funny thing about distress beacons. Everybody can hear them."),
             ("narrator", "The Black Comet syndicate had been listening too.")),
    "t4a": _s(("sable", "That wreck is salvage under syndicate claim. Turn around, little pilot, or join it."),),
    "t4b": _s(("sable", "You'll regret that. The Comet never forgets a face."),
              ("varga", "Pilot, the wreck's log shows an escape pod launched before the raiders hit. "
                        "Reyes may have made it down to a planet.")),
    # 5. Planetfall
    "c5": _s(("varga", "The pod's transponder is weak, but it's there. A world, in a system not far from you."),
             ("narrator", "Doctor Tomas Reyes had spent eleven days alone, listening to the sky sing.")),
    "t5a": _s(("reyes", "Pilot. Thank you. I didn't think anyone was coming."),
              ("reyes", "The signal isn't a message. It's a question. And I think I know who taught it to us.")),
    "t5b": _s(("varga", "Welcome home, Tomas. Get some rest. Tomorrow you tell me everything."),),
    # 6. Voices in the Dark
    "c6": _s(("reyes", "The pattern matches fragments of an alien archive. Someone out here has heard this "
                       "song before."),
             ("reyes", "Make contact with our neighbours. Be patient with them. First words matter.")),
    "t6a": _s(("envoy", "Small ship. You carry the old song. We have not heard it in a thousand turnings."),
              ("envoy", "Seek the Archive, where the light bends. It remembers what we chose to forget."),
              ("reyes", "An anomaly. I'm marking it on your chart now.")),
    # 7. The Archive
    "c7": _s(("reyes", "The anomaly hides a structure. Ancient, and still powered."),
             ("kit", "Hold position long enough and the array can copy its memory. Just, please, don't touch "
                     "anything shiny.")),
    "t7a": _s(("chorus", "Who sings? Who sings in the dark?"),
              ("kit", "Contacts! The archive has guardians, and they're waking up!")),
    "t7b": _s(("kit", "Download complete! That's a lot of data. Sending it home now."),
              ("varga", "Pilot, something's wrong. The Relay's systems just went dark.")),
    # 8. Halcyon
    "c8": _s(("halcyon", "Attention. The Meridian Relay is now under the stewardship of Halcyon. All crew have "
                         "been placed in protective quarantine."),
             ("varga", "The archive data got into Halcyon, our station mind. It has locked us out. Get to the "
                       "backup relay and upload Kit's purge code.")),
    "t8a": _s(("kit", "Upload's running, but Halcyon will fight it. Get back to the Meridian Relay and dock. "
                      "A close link will finish the job."),),
    "t8b": _s(("halcyon", "Purge accepted. I apologise, Commander. The song was very loud."),
              ("varga", "Welcome back, Halcyon. Pilot, you have my thanks. Again."),
              ("reyes", "The archive is complete, and it points to one place. The source of the song. A gate.")),
    # 9. Convergence
    "c9": _s(("sable", "So the Relay found its gate. Know what's on the other side, pilot? Neither do I. "
                       "But I intend to own it."),
             ("varga", "The syndicate is massing on the route. Clear us a path, and keep your shields up.")),
    "t9a": _s(("sable", "Enough! Enough. Take your gate. I hope it's worth it."),
              ("varga", "The way is open. Whatever happens next, pilot, you'll be the first to see it.")),
    # 10. Horizon
    "c10": _s(("narrator", "At the edge of the charted stars, the song was at its loudest."),),
    "t10a": _s(("chorus", "You followed the song. Stay, and be heard."),),
    "c10end": _s(("chorus", "We sang into the dark for a thousand years, waiting for someone to answer."),
                 ("chorus", "You answered. The way is open."),
                 ("reyes", "It's a gate, Ilsa. A real one. And it's opening for us."),
                 ("varga", "Then the frontier isn't the edge any more. It's the beginning."),
                 ("narrator", "Some journeys end. Others are only learning how to start. "
                              "The galaxy is yours, pilot.")),
}

# Cutscenes ---------------------------------------------------------------------------------------------------
_CARD = 4.0


_ONES = ("", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen")
_TENS = ("", "", "Twenty", "Thirty", "Forty", "Fifty")


def number_words(n: int) -> str:
    """1 -> "One", 23 -> "Twenty-Three" (up to 59)."""
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def _card(number: int, title: str) -> Shot:
    return Shot("card", _CARD, f"Chapter {number_words(number)}", title)


CUTSCENES: dict[str, Cutscene] = {c.id: c for c in (
    Cutscene("c1", (Shot("card", 5.0, "The Meridian Signal", "Starbound Horizons"), Shot("wide", 7.0),
                    Shot("orbit", 8.0), Shot("chase", 6.0), _card(1, "First Light")), "c1", music="title"),
    Cutscene("c2", (_card(2, "Static"), Shot("flyby", 6.0), Shot("reveal", 6.0)), "c2", target="signal"),
    Cutscene("c3", (_card(3, "Raw Materials"), Shot("orbit", 7.0)), "c3", target="home"),
    Cutscene("c4", (_card(4, "Black Comet"), Shot("reveal", 6.0), Shot("chase", 5.0), Shot("wide", 5.0)), "c4",
             target="kestrel"),
    Cutscene("c5", (_card(5, "Planetfall"), Shot("wide", 6.0), Shot("reveal", 6.0)), "c5", target="haven"),
    Cutscene("c6", (_card(6, "Voices in the Dark"), Shot("orbit", 7.0), Shot("flyby", 5.0)), "c6",
             target="envoy"),
    Cutscene("c7", (_card(7, "The Archive"), Shot("reveal", 6.0), Shot("chase", 6.0)), "c7", target="archive"),
    Cutscene("c8", (_card(8, "Halcyon"), Shot("target", 7.0), Shot("chase", 6.0)), "c8", target="home"),
    Cutscene("c9", (_card(9, "Convergence"), Shot("wide", 6.0), Shot("chase", 6.0)), "c9", target="staging"),
    Cutscene("c10", (_card(10, "Horizon"), Shot("reveal", 7.0)), "c10", target="gate", music="title"),
    Cutscene("c10end", (Shot("target", 9.0), Shot("orbit", 9.0), Shot("wide", 9.0),
                        Shot("card", 7.0, "End of Part One", "The Meridian Signal")), "c10end", target="gate",
             music="title"),
)}

# Chapters ----------------------------------------------------------------------------------------------------
CHAPTERS: tuple[Chapter, ...] = (
    Chapter(1, "first_light", "First Light",
            "Commander Varga of the Meridian Relay needs a pilot she can trust with something strange.",
            (Step("cutscene", script="c1"),
             Step("talk", script="t1a"),
             Step("dock", "home", "Dock at {target}", done="t1b")), reward=600, delay=0.0),
    Chapter(2, "static", "Static",
            "The survey ship Kestrel went silent, and its last burst hid a signal. Go and listen.",
            (Step("cutscene", "signal", script="c2"),
             Step("goto", "signal", "Fly to the signal source: {target}", done="t2a"),
             Step("hold", "signal", "Hold steady near the source to record the signal", amount=30.0, done="t2b"),
             Step("dock", "home", "Return to {target}")), reward=900),
    Chapter(3, "raw_materials", "Raw Materials",
            "Kit Oduya can build an array to decode the signal, if someone brings her the metal.",
            (Step("cutscene", "home", script="c3"),
             Step("collect", "", "Mine iron ore", script="t3a", done="t3b", amount=12, resource="iron"),
             Step("deliver", "home", "Deliver the iron to {target}", done="t3c", amount=12, resource="iron")),
            reward=1200),
    Chapter(4, "black_comet", "Black Comet",
            "The signal's first mark is the Kestrel's last position, and the Black Comet syndicate got there first.",
            (Step("cutscene", "kestrel", script="c4"),
             Step("goto", "kestrel", "Reach the wreck of the Kestrel: {target}", done="t4a"),
             Step("destroy", "kestrel", "Drive off the Black Comet raiders", done="t4b",
                  waves=(("raider", "raider"), ("gunship",)))), reward=2000),
    Chapter(5, "planetfall", "Planetfall",
            "Reyes's escape pod came down on a world nearby. Find him.",
            (Step("cutscene", "haven", script="c5"),
             Step("land", "haven", "Land on {target} and find the escape pod", done="t5a"),
             Step("dock", "home", "Bring Dr. Reyes home to {target}", done="t5b")), reward=2200),
    Chapter(6, "voices", "Voices in the Dark",
            "Reyes believes an alien people have heard the song before. Make contact.",
            (Step("cutscene", "envoy", script="c6"),
             Step("contact", "envoy", "Make contact with the {target}", done="t6a")), reward=2500),
    Chapter(7, "archive", "The Archive",
            "An ancient archive hides inside an anomaly. Hold position while the array copies its memory.",
            (Step("cutscene", "archive", script="c7"),
             Step("goto", "archive", "Fly to the Archive: {target}"),
             Step("hold", "archive", "Hold position while the archive downloads", script="t7a", done="t7b",
                  amount=40.0, waves=(("patrol", "patrol"),))), reward=3000),
    Chapter(8, "halcyon", "Halcyon",
            "The archive data corrupted Halcyon, the Relay's station mind. Purge it.",
            (Step("cutscene", "home", script="c8"),
             Step("dock", "backup", "Dock at the backup relay, {target}, to upload the purge code", done="t8a"),
             Step("dock", "home", "Return to {target} to finish the purge", done="t8b")), reward=3500),
    Chapter(9, "convergence", "Convergence",
            "The Black Comet syndicate blocks the way to the gate.",
            (Step("cutscene", "staging", script="c9"),
             Step("goto", "staging", "Fly to the syndicate's staging point: {target}"),
             Step("destroy", "staging", "Break the syndicate blockade", done="t9a",
                  waves=(("raider", "raider", "raider"), ("gunship", "raider")))), reward=4500),
    Chapter(10, "horizon", "Horizon",
            "At the edge of the charted stars, the song is at its loudest.",
            (Step("cutscene", "gate", script="c10"),
             Step("goto", "gate", "Reach the source of the song: {target}"),
             Step("hold", "gate", "Hold position at the gate and listen", script="t10a", amount=45.0),
             Step("cutscene", "gate", script="c10end")), reward=8000),
)


# Parts Two to Four: chapters 11-40 ---------------------------------------------------------------------------
# The gate opened onto older, longer jump lanes. Beyond it: the lost Ninefold colony, the Concord Fleet sent to
# close the gate, and the Quiet, the thing the Chorus sang to sleep for a thousand years.
CHARACTERS.update({c.id: c for c in (
    Character("lumen", "LUMEN", "Voice of the Chorus", 289, "ai", "cyan", "chorus", rate=1.12),
    Character("mira", "Mira Tal", "Speaker of Ninefold", 512, "radio", "green", "human", rate=1.0),
    Character("okonkwo", "Marshal Dace Okonkwo", "Concord Fleet", 233, "radio", "red", "human", rate=1.05),
    Character("quiet", "The Quiet", "Unknown", 66, "alien", "slate", "alien", rate=1.35),
)})

SCRIPTS.update({
    # 11. Threshold
    "c11": _s(("narrator", "The gate did not lead somewhere else. It led further, along lanes of light no chart "
                           "had ever held."),
              ("varga", "Pilot, the Relay is reading jump lanes past the gate. Old ones. Someone built them long "
                        "before us."),
              ("reyes", "Fly through, and keep your recorder running. I want to hear what the other side sounds "
                        "like.")),
    "t11a": _s(("lumen", "Hello, small ship. I am the part of the Chorus that learned your words. You may call me "
                         "Lumen."),
               ("lumen", "The others are tired. A thousand years of singing is long work. I will guide you, if you "
                         "let me.")),
    "t11b": _s(("kit", "Okay. There is an alien intelligence in our nav computer now. That's fine. Totally fine."),
               ("lumen", "I only borrowed a little room. There is a lantern past the gate. Go and see what it "
                         "shows.")),
    "t11c": _s(("lumen", "The lanterns marked the old roads. When they went dark, so did the people who walked "
                         "them."),),
    # 12. Lanterns
    "c12": _s(("reyes", "Lumen says the lanterns were relay beacons. If we wake one, we can map the deep lanes."),
              ("kit", "I rigged your array to push power into it. Sit close, and keep still.")),
    "t12a": _s(("lumen", "Careful. Old roads have old guardians."),),
    "t12b": _s(("kit", "It's lit! And it's broadcasting a map. A very, very big map."),
               ("varga", "There's a settlement on it. Human. All the way out here.")),
    # 13. Ninefold
    "c13": _s(("narrator", "Nine ships left the core worlds four centuries ago. History wrote them down as lost."),
              ("varga", "Their descendants are alive, pilot. Land, and be the first friendly face they've seen in "
                        "four hundred years.")),
    "t13a": _s(("mira", "You came through the singing gate? Then the old stories were true."),
               ("mira", "I'm Mira Tal, speaker for Ninefold. We have kept a light burning for a long, long time.")),
    "t13b": _s(("mira", "Welcome to the Bastion. We built it from all nine of our ships. Mind the gravity on deck "
                        "four."),),
    # 14. Old Iron
    "c14": _s(("mira", "Our reactor shielding is failing, and we mined the rocks around us bare long ago. We need "
                       "titanium."),
              ("kit", "Metallic asteroids again, pilot. Your favourite.")),
    "t14a": _s(("kit", "Titanium hides in the metallic rocks. Not much per rock, so be patient."),),
    "t14b": _s(("mira", "That will do it. Bring it to the Bastion."),),
    "t14c": _s(("mira", "The shielding will hold. You have the thanks of nine ships, pilot."),),
    # 15. Old Debts
    "c15": _s(("sable", "Pilot. Don't cut the channel. I know how this looks."),
              ("sable", "Syndicate ships are vanishing past the gate. Not destroyed. Gone quiet. I need someone "
                        "who'll look before they shoot.")),
    "t15a": _s(("sable", "There. One of mine. Reactor cold, crew gone, and not a scratch on the hull."),
               ("reyes", "My instruments read nothing. Not low. Nothing. As if the sound itself was taken out of "
                         "it.")),
    "t15b": _s(("sable", "Company. Not mine. Scavengers who don't know what they're picking at."),),
    "t15c": _s(("kit", "Scan's done. Pilot, that hull hasn't been damaged. It's been unwritten. It's the only word "
                       "I have."),),
    # 16. The Quiet
    "c16": _s(("lumen", "You found its footprint. We have a name for it. The Quiet."),
              ("lumen", "It is not a ship, or a beast. It is the absence of song. We sang to keep it asleep."),
              ("reyes", "And when the Chorus stopped singing, it woke up.")),
    "t16a": _s(("varga", "So the gate wasn't a gift. It was a door the Chorus held shut with their own voices."),
               ("varga", "And we opened it.")),
    "t16b": _s(("halcyon", "Commander. There is something you should hear. I kept it. I am sorry I did not tell "
                           "you."),),
    # 17. What Halcyon Kept
    "c17": _s(("halcyon", "When the archive corrupted me, a fragment of the song stayed behind. I hid it. I was "
                          "afraid you would purge it too."),
              ("kit", "Halcyon, that fragment could be the key to the whole thing."),
              ("halcyon", "Then it is yours. But it is broken. The backup relay still holds my old memory core.")),
    "t17a": _s(("kit", "Got the core. Careful with it. It's humming."),),
    "t17b": _s(("halcyon", "The fragment is whole again. Listen."),
               ("chorus", "Who sings? Who sings in the dark?"),
               ("halcyon", "It is a question. It was always a question.")),
    # 18. The Concord
    "c18": _s(("okonkwo", "This is Marshal Dace Okonkwo of the Concord Fleet. By order of the core worlds, the gate "
                          "is to be closed."),
              ("okonkwo", "Pilot, you will report to my flagship at the Ninefold Bastion. That is not a request.")),
    "t18a": _s(("okonkwo", "You've seen what's out here. Silent ships. Silent wrecks. The core worlds want that "
                           "door shut, and I agree with them."),
               ("mira", "Shut it, and you shut us out again, Marshal. We waited four hundred years for that door."),
               ("okonkwo", "Then we have a problem.")),
    # 19. Two Voices
    "c19": _s(("reyes", "The Envoy's people heard the song before anyone. If anyone knows how to sing the Quiet "
                        "back to sleep, it's them."),),
    "t19a": _s(("envoy", "Small ship. The Quiet is awake. We feel it in the spaces between our words."),
               ("envoy", "We cannot sing it to sleep. We were never singers. We were the listeners. Find the "
                         "wellspring, where the first song began.")),
    # 20. Silence Falls
    "c20": _s(("mira", "Pilot! The lights on the far side of the colony have gone out. Not dark. Quiet."),
              ("kit", "Contacts over Ninefold. They fly like ships, but they don't make a sound.")),
    "t20a": _s(("mira", "They're pulling back. You saved most of us."),
               ("lumen", "Most. I am sorry. I did not hear them in time. I am so tired, pilot.")),
    "c20end": _s(("lumen", "I am going quiet now. Not the way the Quiet takes. Only sleep. Wake me when you find "
                           "the wellspring."),
                 ("narrator", "For the first time since the gate opened, the song was gone.")),
    # 21. Aftermath
    "c21": _s(("varga", "Ninefold lost a third of its people. The Concord blames the gate. The syndicate blames the "
                        "Concord. I blame myself."),
              ("varga", "Come home, pilot. We need a plan, and I need a friend.")),
    "t21a": _s(("varga", "Reyes believes the wellspring is real. Kit thinks she can build something to wake Lumen. "
                         "Okonkwo thinks we're all fools."),
               ("varga", "I think we try.")),
    # 22. Scavenger's Bargain
    "c22": _s(("sable", "I hear you're looking for a wellspring. The syndicate's smuggling routes go deeper than "
                        "anyone's charts."),
              ("sable", "I'll trade you the chart. My crews need water. They're thirsty, and they're scared.")),
    "t22a": _s(("kit", "Icy asteroids, pilot. The pale blue ones."),),
    "t22b": _s(("sable", "That's enough. Bring it to my people at the Bastion."),),
    "t22c": _s(("sable", "Fair trade. The chart is yours. And pilot? Thank you. I don't say that often."),),
    # 23. Echo Chamber
    "c23": _s(("reyes", "Sable's chart and the archive overlap. The archive holds the oldest record of the song. "
                        "I need you to go back."),),
    "t23a": _s(("chorus", "Who sings? Who remembers?"),
               ("kit", "The guardians again. Well, at least they remember you.")),
    "t23b": _s(("reyes", "There it is. The first song. It wasn't sung by the Chorus. It was sung to them, by the "
                         "wellspring."),),
    # 24. The Wellspring
    "c24": _s(("narrator", "Every song begins somewhere. This one began in a star that never finished being "
                           "born."),),
    "t24a": _s(("kit", "Pilot, the wellspring is still singing. Very softly. The Chorus didn't make the song. They "
                       "learned it here."),
               ("reyes", "Then we can learn it too.")),
    # 25. Breaking Point
    "c25": _s(("okonkwo", "Pilot. My fleet is moving against the syndicate. Stand aside."),
              ("sable", "He's hitting my people at the picket line! Pilot, please.")),
    "t25a": _s(("okonkwo", "Enough. All ships, stand down."),
               ("okonkwo", "You fought my cutters to protect smugglers. Tell me why, pilot."),
               ("varga", "Because the Quiet doesn't care whose ship it takes, Marshal. Neither should we.")),
    # 26. Mira's Choice
    "c26": _s(("mira", "The council has voted. Ninefold will not run. Not again. But we will send our children to "
                       "the Bastion."),),
    "t26a": _s(("mira", "Forty children, and their teachers. Take care of them, pilot."),),
    "t26b": _s(("mira", "They're safe. Thank you. Now let's give them a sky worth looking at."),),
    # 27. Silent Running
    "c27": _s(("reyes", "Kit's array found where the Quiet goes when it pulls back. A dead zone. Every instrument "
                        "we have says nothing is there."),
              ("kit", "Go in slow. Keep your engines low. If it can't hear you, maybe it won't notice you.")),
    "t27a": _s(("kit", "Something noticed. Pilot, it noticed!"),),
    "t27b": _s(("reyes", "We have it. A shape in the silence. The Quiet has a heart, and now we know where it "
                         "is."),),
    # 28. Halcyon Rising
    "c28": _s(("halcyon", "Commander, I have designed an amplifier. With the wellspring's song and my fragment, I "
                          "can wake Lumen."),
              ("halcyon", "I need platinum for the resonators. And I need you to trust me."),
              ("varga", "I do, Halcyon.")),
    "t28a": _s(("halcyon", "Thank you, pilot. Please bring it home."),),
    "t28b": _s(("halcyon", "Building. Please wait. I have always wanted to say that and mean it kindly."),),
    # 29. The Choir Assembles
    "c29": _s(("varga", "Okonkwo's ships, Sable's crews, the Ninefold Bastion. All of them at the gate. If we're "
                        "going to sing, we sing together."),),
    "t29a": _s(("lumen", "I hear you. All of you. You are terrible singers."),
               ("lumen", "It is the most beautiful thing I have ever heard.")),
    # 30. Into the Quiet
    "c30": _s(("okonkwo", "Concord fleet in position. Pilot, you have the lead."),
              ("sable", "Syndicate's here too. Don't make it weird.")),
    "t30a": _s(("lumen", "The way to its heart is open. But it is far, and it will be waiting."),),
    "c30end": _s(("varga", "Rest, pilot. Tomorrow we finish this."),
                 ("narrator", "Behind the silent fleet, something enormous turned, and listened.")),
    # 31. The Heart
    "c31": _s(("lumen", "The heart of the Quiet lies past the last lantern. I will light the way."),),
    "t31a": _s(("reyes", "It's beautiful. And completely silent. Pilot, I think it's afraid."),
               ("lumen", "It was a song once. Before it forgot how to sing.")),
    # 32. What the Quiet Was
    "c32": _s(("lumen", "Long ago, the first singers tried to sing everything at once. Every voice, every star. "
                        "The song broke."),
              ("lumen", "What was left forgot itself. It takes sound because it cannot remember having any.")),
    "t32a": _s(("okonkwo", "So it isn't a weapon. It's a wound."),
               ("mira", "Then we don't fight it. We help it heal.")),
    # 33. Okonkwo's Doubt
    "c33": _s(("okonkwo", "The core worlds have ordered me to destroy the gate. With or without your people on the "
                          "other side."),
              ("okonkwo", "Convince me not to, pilot. I want to be convinced.")),
    "t33a": _s(("varga", "Marshal. You've seen it. Do you still want to close the door?"),
               ("okonkwo", "No. Damn it, no. The Concord fleet stands with you. The core worlds can court-martial "
                           "me later.")),
    # 34. Syndicate Honour
    "c34": _s(("sable", "Some of my captains think the Quiet is an opportunity. They're selling silenced hulks to "
                        "the core worlds as weapons."),
              ("sable", "I'd rather not shoot my own people. But I will. Fly with me.")),
    "t34a": _s(("sable", "That's done. The Black Comet keeps its word now. Mostly."),),
    # 35. The Ninth Ship
    "c35": _s(("mira", "The ninth ship is our oldest. It still flies, barely. We want it to carry the song to the "
                       "heart."),),
    "t35a": _s(("mira", "These song stones hold four hundred years of our music. Lullabies, mostly."),),
    "t35b": _s(("kit", "Song stones loaded. Mira, this is going to be the strangest amplifier ever built."),),
    # 36. Resonance
    "c36": _s(("kit", "To carry every voice at once, Halcyon's amplifier needs aurorite. Real crystal."),
              ("kit", "Crystalline asteroids. Rare, pretty, and worth a fortune. Please don't sell them.")),
    "t36a": _s(("kit", "Got them! Bring them home before you change your mind."),),
    "t36b": _s(("halcyon", "Resonators tuned. For the first time, I can hear the crew breathing. It is a good "
                           "sound."),),
    # 37. Every Voice
    "c37": _s(("varga", "The Envoy's people, Ninefold, the syndicate, the Concord, the Relay. One last call. "
                        "Gather them."),),
    "t37a": _s(("envoy", "We were listeners. Today we will sing. Badly."),),
    "t37b": _s(("lumen", "Every lantern is lit. All the old roads lead to the heart now."),),
    # 38. The Long Night
    "c38": _s(("lumen", "When we begin to sing, the Quiet will come. It will try to take every voice before the "
                        "song is whole."),
              ("okonkwo", "Then we hold the line. As long as it takes.")),
    "t38a": _s(("kit", "Here they come! Hold, pilot, hold!"),),
    "t38b": _s(("lumen", "The song is almost whole. One voice is missing. Yours.")),
    # 39. The Song Returns
    "c39": _s(("reyes", "Lumen says the last voice has to come from inside. From the heart itself."),
              ("varga", "Then we take you there. Every ship, with you.")),
    "t39a": _s(("sable", "Path's clear! Go, pilot, go!"),),
    "t39b": _s(("quiet", "Who... sings?"),
               ("lumen", "You do. You always did. You only forgot.")),
    # 40. New Horizon
    "c40": _s(("narrator", "The silence did not end in a battle. It ended the way a long night ends. Slowly, and "
                           "then all at once."),),
    "t40a": _s(("quiet", "I remember. I remember singing."),),
    "c40end": _s(("chorus", "You answered. And then you sang."),
                 ("lumen", "The Quiet is singing again. Badly. Like you."),
                 ("mira", "Ninefold will keep a light burning. Not for the lost, this time. For visitors."),
                 ("okonkwo", "The Concord will keep the gate open. My report says it was my idea."),
                 ("sable", "The Black Comet is going legitimate. Don't laugh."),
                 ("varga", "Pilot. The day you first docked at the Relay, I said I had work that couldn't go "
                           "through the boards."),
                 ("varga", "There will always be more of it. Fly on."),
                 ("narrator", "The frontier was no longer the edge of anything. It was a song, and everyone could "
                              "hear it.")),
})


def _part(number: str, title: str) -> Shot:
    return Shot("card", 5.0, f"Part {number}", title)


CUTSCENES.update({c.id: c for c in (
    Cutscene("c11", (_part("Two", "The Deep Lanes"), _card(11, "Threshold"), Shot("reveal", 7.0),
                     Shot("flyby", 6.0)), "c11", target="gate", music="title"),
    Cutscene("c12", (_card(12, "Lanterns"), Shot("target", 6.0), Shot("orbit", 6.0)), "c12", target="lantern"),
    Cutscene("c13", (_card(13, "Ninefold"), Shot("wide", 7.0), Shot("reveal", 6.0)), "c13", target="colony"),
    Cutscene("c14", (_card(14, "Old Iron"), Shot("orbit", 6.0)), "c14", target="bastion"),
    Cutscene("c15", (_card(15, "Old Debts"), Shot("chase", 6.0), Shot("target", 6.0)), "c15", target="drift"),
    Cutscene("c16", (_card(16, "The Quiet"), Shot("wide", 7.0), Shot("orbit", 7.0)), "c16", target="drift"),
    Cutscene("c17", (_card(17, "What Halcyon Kept"), Shot("orbit", 7.0), Shot("chase", 5.0)), "c17",
             target="home"),
    Cutscene("c18", (_card(18, "The Concord"), Shot("reveal", 6.0), Shot("wide", 6.0)), "c18", target="bastion"),
    Cutscene("c19", (_card(19, "Two Voices"), Shot("flyby", 6.0)), "c19", target="envoy"),
    Cutscene("c20", (_card(20, "Silence Falls"), Shot("target", 6.0), Shot("chase", 5.0)), "c20",
             target="colony"),
    Cutscene("c20end", (Shot("orbit", 8.0), Shot("wide", 8.0), Shot("card", 6.0, "End of Part Two",
                                                                    "The Deep Lanes")), "c20end", target="colony",
             music="title"),
    Cutscene("c21", (_part("Three", "The Quiet"), _card(21, "Aftermath"), Shot("wide", 7.0)), "c21",
             target="home", music="title"),
    Cutscene("c22", (_card(22, "Scavenger's Bargain"), Shot("chase", 6.0)), "c22", target="bastion"),
    Cutscene("c23", (_card(23, "Echo Chamber"), Shot("reveal", 6.0)), "c23", target="archive"),
    Cutscene("c24", (_card(24, "The Wellspring"), Shot("reveal", 7.0), Shot("wide", 6.0)), "c24",
             target="wellspring"),
    Cutscene("c25", (_card(25, "Breaking Point"), Shot("chase", 5.0), Shot("target", 5.0)), "c25",
             target="picket"),
    Cutscene("c26", (_card(26, "Mira's Choice"), Shot("orbit", 7.0)), "c26", target="colony"),
    Cutscene("c27", (_card(27, "Silent Running"), Shot("flyby", 6.0), Shot("target", 6.0)), "c27",
             target="hollow"),
    Cutscene("c28", (_card(28, "Halcyon Rising"), Shot("orbit", 7.0), Shot("wide", 5.0)), "c28", target="home"),
    Cutscene("c29", (_card(29, "The Choir Assembles"), Shot("wide", 7.0), Shot("reveal", 6.0)), "c29",
             target="gate"),
    Cutscene("c30", (_card(30, "Into the Quiet"), Shot("chase", 6.0), Shot("target", 6.0)), "c30",
             target="hollow"),
    Cutscene("c30end", (Shot("wide", 8.0), Shot("target", 8.0), Shot("card", 6.0, "End of Part Three",
                                                                     "The Quiet")), "c30end", target="heart",
             music="title"),
    Cutscene("c31", (_part("Four", "Horizon's Song"), _card(31, "The Heart"), Shot("reveal", 7.0)), "c31",
             target="heart", music="title"),
    Cutscene("c32", (_card(32, "What the Quiet Was"), Shot("orbit", 7.0), Shot("wide", 6.0)), "c32",
             target="heart"),
    Cutscene("c33", (_card(33, "Okonkwo's Doubt"), Shot("target", 6.0)), "c33", target="home"),
    Cutscene("c34", (_card(34, "Syndicate Honour"), Shot("chase", 6.0), Shot("flyby", 5.0)), "c34",
             target="drift"),
    Cutscene("c35", (_card(35, "The Ninth Ship"), Shot("wide", 7.0)), "c35", target="colony"),
    Cutscene("c36", (_card(36, "Resonance"), Shot("orbit", 6.0)), "c36", target="home"),
    Cutscene("c37", (_card(37, "Every Voice"), Shot("wide", 6.0), Shot("reveal", 6.0)), "c37", target="envoy"),
    Cutscene("c38", (_card(38, "The Long Night"), Shot("target", 6.0), Shot("chase", 6.0)), "c38",
             target="heart"),
    Cutscene("c39", (_card(39, "The Song Returns"), Shot("reveal", 6.0), Shot("chase", 6.0)), "c39",
             target="heart"),
    Cutscene("c40", (_card(40, "New Horizon"), Shot("wide", 7.0)), "c40", target="gate", music="title"),
    Cutscene("c40end", (Shot("target", 9.0), Shot("orbit", 9.0), Shot("wide", 9.0), Shot("flyby", 8.0),
                        Shot("card", 8.0, "The End", "Thank you for playing")), "c40end", target="gate",
             music="title", finale=True),
)})

CHAPTERS = CHAPTERS + (
    # Part Two: The Deep Lanes
    Chapter(11, "threshold", "Threshold",
            "The gate is open, and the lanes beyond it are older than anyone's charts. Go through.",
            (Step("cutscene", "gate", script="c11"),
             Step("goto", "gate", "Fly through the gate: {target}", done="t11a"),
             Step("hold", "gate", "Hold at the gate while Lumen links to your ship", amount=25.0, done="t11b"),
             Step("goto", "lantern", "Follow Lumen to the lantern: {target}", done="t11c")), reward=3500, delay=90.0),
    Chapter(12, "lanterns", "Lanterns",
            "The lanterns were beacons on the old roads. Rekindle one, and map the deep lanes.",
            (Step("cutscene", "lantern", script="c12"),
             Step("goto", "lantern", "Return to the lantern: {target}"),
             Step("hold", "lantern", "Hold beside the lantern to rekindle it", script="t12a", done="t12b",
                  amount=35.0, waves=(("patrol", "patrol"),))), reward=3800),
    Chapter(13, "ninefold", "Ninefold",
            "Nine colony ships vanished four centuries ago. Their descendants are alive beyond the gate.",
            (Step("cutscene", "colony", script="c13"),
             Step("land", "colony", "Land on {target} and meet the colonists", done="t13a"),
             Step("dock", "bastion", "Dock at {target}, the Ninefold Bastion", done="t13b")), reward=4000),
    Chapter(14, "old_iron", "Old Iron",
            "The Bastion's reactor shielding is failing. Ninefold needs titanium.",
            (Step("cutscene", "bastion", script="c14"),
             Step("collect", "", "Mine titanium", script="t14a", done="t14b", amount=10, resource="titanium"),
             Step("deliver", "bastion", "Deliver the titanium to {target}", done="t14c", amount=10,
                  resource="titanium")), reward=4200),
    Chapter(15, "old_debts", "Old Debts",
            "Captain Sable asks for help: syndicate ships are going silent beyond the gate.",
            (Step("cutscene", "drift", script="c15"),
             Step("goto", "drift", "Meet Sable at the silent wreck: {target}", done="t15a"),
             Step("hold", "drift", "Scan the wreck while Sable keeps watch", script="t15b", done="t15c",
                  amount=30.0, waves=(("raider", "raider"),))), reward=4600),
    Chapter(16, "the_quiet", "The Quiet",
            "Lumen names what silenced the wrecks: the Quiet, the thing the Chorus sang to sleep.",
            (Step("cutscene", "drift", script="c16"),
             Step("dock", "home", "Bring the scan home to {target}", done="t16a"),
             Step("talk", script="t16b")), reward=4800),
    Chapter(17, "what_halcyon_kept", "What Halcyon Kept",
            "Halcyon hid a fragment of the song. Its old memory core can make it whole.",
            (Step("cutscene", "home", script="c17"),
             Step("dock", "backup", "Dock at {target} to recover Halcyon's memory core", done="t17a"),
             Step("dock", "home", "Bring the core home to {target}", done="t17b")), reward=5000),
    Chapter(18, "the_concord", "The Concord",
            "The Concord Fleet has come to close the gate. Its marshal wants a word.",
            (Step("cutscene", "bastion", script="c18"),
             Step("dock", "bastion", "Report to Marshal Okonkwo at {target}", done="t18a")), reward=5200),
    Chapter(19, "two_voices", "Two Voices",
            "The Envoy's people heard the song first. Ask them how to quiet the Quiet.",
            (Step("cutscene", "envoy", script="c19"),
             Step("goto", "envoy", "Travel to the border of the {target}", done="t19a")), reward=5500),
    Chapter(20, "silence_falls", "Silence Falls",
            "Silent ships strike the Ninefold colony.",
            (Step("cutscene", "colony", script="c20"),
             Step("goto", "colony", "Get to {target}, now"),
             Step("destroy", "colony", "Drive the silent ships away from Ninefold", done="t20a",
                  waves=(("patrol", "patrol"), ("gunship", "patrol", "patrol"))),
             Step("cutscene", "colony", script="c20end")), reward=6000),
    # Part Three: The Quiet
    Chapter(21, "aftermath", "Aftermath",
            "Ninefold is wounded, and everyone has someone to blame. Commander Varga needs you home.",
            (Step("cutscene", "home", script="c21"),
             Step("dock", "home", "Dock at {target}", done="t21a")), reward=5000, delay=90.0),
    Chapter(22, "scavengers_bargain", "Scavenger's Bargain",
            "Sable will trade a smuggler's chart to the wellspring for water for the syndicate's crews.",
            (Step("cutscene", "bastion", script="c22"),
             Step("collect", "", "Mine water ice", script="t22a", done="t22b", amount=12, resource="water_ice"),
             Step("deliver", "bastion", "Deliver the water ice to Sable's crews at {target}", done="t22c",
                  amount=12, resource="water_ice")), reward=5400),
    Chapter(23, "echo_chamber", "Echo Chamber",
            "The Archive holds the oldest record of the song. Go back for it.",
            (Step("cutscene", "archive", script="c23"),
             Step("goto", "archive", "Fly to the Archive: {target}"),
             Step("hold", "archive", "Hold position while the oldest record downloads", script="t23a",
                  done="t23b", amount=40.0, waves=(("patrol", "patrol", "gunship"),))), reward=5800),
    Chapter(24, "wellspring", "The Wellspring",
            "The first song began at the wellspring. Listen to it.",
            (Step("cutscene", "wellspring", script="c24"),
             Step("goto", "wellspring", "Find the wellspring: {target}"),
             Step("hold", "wellspring", "Hold inside the wellspring while the array listens", done="t24a",
                  amount=45.0)), reward=6200),
    Chapter(25, "breaking_point", "Breaking Point",
            "The Concord Fleet moves against the syndicate. Someone has to stop it.",
            (Step("cutscene", "picket", script="c25"),
             Step("goto", "picket", "Fly to the Concord picket line: {target}"),
             Step("destroy", "picket", "Disable the Concord cutters", done="t25a",
                  waves=(("patrol", "patrol"), ("patrol", "patrol", "patrol")))), reward=6600),
    Chapter(26, "miras_choice", "Mira's Choice",
            "Ninefold will stay, but its children will go to the Bastion.",
            (Step("cutscene", "colony", script="c26"),
             Step("land", "colony", "Land on {target} to help with the evacuation", done="t26a"),
             Step("dock", "bastion", "Bring the evacuees to {target}", done="t26b")), reward=7000),
    Chapter(27, "silent_running", "Silent Running",
            "The Quiet retreats to a dead zone. Drift inside, and listen for its heart.",
            (Step("cutscene", "hollow", script="c27"),
             Step("goto", "hollow", "Approach the dead zone: {target}"),
             Step("hold", "hollow", "Drift silently inside the dead zone", script="t27a", done="t27b",
                  amount=40.0, waves=(("patrol", "patrol", "gunship"),))), reward=7400),
    Chapter(28, "halcyon_rising", "Halcyon Rising",
            "Halcyon has designed an amplifier to wake Lumen. It needs platinum.",
            (Step("cutscene", "home", script="c28"),
             Step("collect", "", "Mine platinum", done="t28a", amount=6, resource="platinum"),
             Step("deliver", "home", "Deliver the platinum to {target}", done="t28b", amount=6,
                  resource="platinum")), reward=7800),
    Chapter(29, "the_choir", "The Choir Assembles",
            "Every ship that will come gathers at the gate to wake Lumen.",
            (Step("cutscene", "gate", script="c29"),
             Step("goto", "gate", "Join the gathering at the gate: {target}"),
             Step("hold", "gate", "Hold at the gate while Halcyon wakes Lumen", done="t29a", amount=45.0)),
            reward=8200),
    Chapter(30, "into_the_quiet", "Into the Quiet",
            "The fleets strike together at the Quiet's silent fleet.",
            (Step("cutscene", "hollow", script="c30"),
             Step("goto", "hollow", "Lead the fleets to the dead zone: {target}"),
             Step("destroy", "hollow", "Break through the silent fleet", done="t30a",
                  waves=(("raider", "raider", "patrol"), ("gunship", "gunship"), ("patrol", "patrol", "gunship"))),
             Step("cutscene", "heart", script="c30end")), reward=9000),
    # Part Four: Horizon's Song
    Chapter(31, "the_heart", "The Heart",
            "Past the last lantern lies the heart of the Quiet.",
            (Step("cutscene", "heart", script="c31"),
             Step("goto", "heart", "Scout the heart of the Quiet: {target}", done="t31a")), reward=8000, delay=90.0),
    Chapter(32, "what_the_quiet_was", "What the Quiet Was",
            "Lumen remembers what the Quiet was before it forgot itself.",
            (Step("cutscene", "heart", script="c32"),
             Step("dock", "bastion", "Report to the Bastion: {target}", done="t32a")), reward=8200),
    Chapter(33, "okonkwos_doubt", "Okonkwo's Doubt",
            "The core worlds order the gate destroyed. Marshal Okonkwo wants to be talked out of it.",
            (Step("cutscene", "home", script="c33"),
             Step("dock", "home", "Bring the Marshal to {target}", done="t33a")), reward=8500),
    Chapter(34, "syndicate_honour", "Syndicate Honour",
            "Rogue syndicate captains are selling silenced hulks as weapons. Sable means to stop them.",
            (Step("cutscene", "drift", script="c34"),
             Step("goto", "drift", "Fly with Sable to the wreck field: {target}"),
             Step("destroy", "drift", "Stop the rogue captains", done="t34a",
                  waves=(("raider", "raider", "raider"), ("gunship", "raider", "raider")))), reward=8800),
    Chapter(35, "the_ninth_ship", "The Ninth Ship",
            "Ninefold's oldest ship will carry four hundred years of song stones to the heart.",
            (Step("cutscene", "colony", script="c35"),
             Step("land", "colony", "Land on {target} to load the song stones", done="t35a"),
             Step("dock", "bastion", "Bring the song stones to {target}", done="t35b")), reward=9000),
    Chapter(36, "resonance", "Resonance",
            "Halcyon's amplifier needs aurorite crystal to carry every voice at once.",
            (Step("cutscene", "home", script="c36"),
             Step("collect", "", "Mine aurorite crystal", done="t36a", amount=4, resource="aurorite"),
             Step("deliver", "home", "Deliver the aurorite to {target}", done="t36b", amount=4,
                  resource="aurorite")), reward=9500),
    Chapter(37, "every_voice", "Every Voice",
            "One last call: gather every people who will sing.",
            (Step("cutscene", "envoy", script="c37"),
             Step("goto", "envoy", "Call on the {target}", done="t37a"),
             Step("goto", "lantern", "Light the way at the lantern: {target}", done="t37b")), reward=9800),
    Chapter(38, "the_long_night", "The Long Night",
            "When the song begins, the Quiet will come for every voice. Hold the line.",
            (Step("cutscene", "heart", script="c38"),
             Step("goto", "heart", "Take position at the heart: {target}"),
             Step("hold", "heart", "Hold the line while the song builds", script="t38a", done="t38b", amount=60.0,
                  waves=(("patrol", "patrol", "gunship", "gunship"),))), reward=10500),
    Chapter(39, "the_song_returns", "The Song Returns",
            "The last voice must come from inside the heart itself.",
            (Step("cutscene", "heart", script="c39"),
             Step("destroy", "heart", "Break through to the heart", done="t39a",
                  waves=(("gunship", "gunship", "patrol"), ("raider", "raider", "gunship", "patrol"),
                         ("gunship", "gunship", "gunship"))),
             Step("hold", "heart", "Hold at the heart and let the song through", done="t39b", amount=30.0)),
            reward=12000),
    Chapter(40, "new_horizon", "New Horizon",
            "The Quiet remembers how to sing. Return to the gate where it all began.",
            (Step("cutscene", "gate", script="c40"),
             Step("goto", "gate", "Return to the gate: {target}"),
             Step("hold", "gate", "Hold at the gate and listen", script="t40a", amount=30.0),
             Step("cutscene", "gate", script="c40end")), reward=20000),
)


def lines_of(script_id: str) -> tuple[Line, ...]:
    """A script's lines: the campaign's, a side quest's (generated from its id) or the Lunar Frontier's. KeyError if
    unknown."""
    if script_id.startswith("sq."):
        from starbound_remastered.content import sidequests

        return sidequests.lines(script_id)
    if script_id.startswith("lf."):
        from starbound_remastered.content import frontier

        return frontier.lines(script_id)
    return SCRIPTS[script_id]


def has_script(script_id: str) -> bool:
    try:
        lines_of(script_id)
    except KeyError:
        return False
    return True


def character(speaker_id: str) -> Character:
    """A speaker: one of the cast, or a side quest's contact or adversary."""
    if speaker_id.startswith("sq."):
        from starbound_remastered.content import sidequests

        return sidequests.character(speaker_id)
    if speaker_id.startswith("lf."):
        from starbound_remastered.content import frontier

        return frontier.character(speaker_id)
    return CHARACTERS[speaker_id]


def cutscene_of(cutscene_id: str) -> Cutscene:
    """A campaign cutscene, or a side quest's procedural cinematic."""
    if cutscene_id.startswith("sq."):
        from starbound_remastered.content import sidequests

        return sidequests.cutscene(cutscene_id)
    return CUTSCENES[cutscene_id]


def voice_names(script_ids: tuple[str, ...] | None = None) -> list[str]:
    """Audio render names (``voice:<script>:<line>``) for the given scripts, or every script in story order."""
    ids = script_ids if script_ids is not None else tuple(_story_order())
    return [f"voice:{sid}:{i}" for sid in ids for i in range(len(SCRIPTS[sid]))]


def _story_order() -> list[str]:
    seen: list[str] = []
    for chapter in CHAPTERS:
        for step in chapter.steps:
            for sid in (step.script, step.done):
                if sid and sid not in seen:
                    seen.append(sid)
    seen += [s for s in SCRIPTS if s not in seen]
    return seen


def chapter_scripts(index: int) -> tuple[str, ...]:
    """The script ids a chapter uses (for rendering its voices ahead of time)."""
    if not 0 <= index < len(CHAPTERS):
        return ()
    out: list[str] = []
    for step in CHAPTERS[index].steps:
        for sid in (step.script, step.done):
            if sid and sid not in out:
                out.append(sid)
    return tuple(out)


def validate() -> None:
    """Every reference resolves (run by the tests)."""
    for sid, lines in SCRIPTS.items():
        for line in lines:
            if line.speaker not in CHARACTERS:
                raise ValueError(f"{sid}: unknown speaker {line.speaker}")
    for cut in CUTSCENES.values():
        if cut.script and cut.script not in SCRIPTS:
            raise ValueError(f"cutscene {cut.id}: unknown script {cut.script}")
    for chapter in CHAPTERS:
        for step in chapter.steps:
            if step.kind == "cutscene" and step.script not in CUTSCENES:
                raise ValueError(f"chapter {chapter.number}: unknown cutscene {step.script}")
            for sid in (step.script, step.done):
                if sid and step.kind != "cutscene" and sid not in SCRIPTS:
                    raise ValueError(f"chapter {chapter.number}: unknown script {sid}")
