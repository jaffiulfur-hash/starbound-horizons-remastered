"""Procedural side quests: who asks, what they want, what they say, and the cinematic that plays when a quest
is received.

A side quest is wholly described by its id, ``sq.<kind>.<seed>`` (the seed in hex). From the id alone,
:func:`quest` rebuilds the same quest every time: the contact who gives it (a generated name, title, voice
and portrait colour), any adversary, the voiced lines (:data:`PARTS`), the cinematic's shot list and the
objective steps. That matters because voices render in a separate process that has no world: it only has
the line's name, ``voice:<quest id>.<part>:<line>``, and asks :func:`starbound_remastered.content.story.lines_of`
for the text.

As in the campaign, voiced lines never name places, which belong to the player's galaxy. Steps point at
roles that ``sim/sidequests.py`` binds to real places when the quest is offered:

* ``giver``: the station where it is offered, or the station nearest a hail; quests are turned in there;
* ``site``: where the job is (a point of interest, or open space);
* ``site2``: a second place, a station or a landable world, for the kinds that need one.

Kinds (:data:`KINDS`): bounty, salvage, defend, missing, courier, research, anomaly and intercept.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

from starbound_remastered.content.story import Chapter, Character, Cutscene, Line, Shot, Step

PREFIX = "sq."
#: Speakers from the voice model kept for side-quest contacts: none of them is used by the campaign's cast.
VOICE_POOL = (12, 27, 45, 58, 79, 103, 118, 152, 176, 199, 214, 260, 301, 333, 361, 388, 402, 437, 466, 489, 533,
              561, 588, 612, 640, 671, 699, 722, 755, 781, 799, 826, 851, 877, 893)
COLORS = ("amber", "teal", "sky", "lime", "orchid", "sand", "ice", "nebula_pink", "orange", "silver")
KINDS = ("bounty", "salvage", "defend", "missing", "courier", "research", "anomaly", "intercept")
#: The resources a research quest may ask for: all of them come from common asteroids.
RESEARCH_RESOURCES = (("water_ice", "water ice", "icy"), ("nickel", "nickel", "metallic"),
                      ("copper", "copper", "metallic"), ("carbon", "carbon", "dark carbonaceous"),
                      ("silicates", "silicates", "pale silicate"))
#: Where the ``site`` of each kind is looked for (point-of-interest kinds; "point" = open space), and the
#: place kind of ``site2`` ("station" or "landable"), if the quest has one.
SITE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    "bounty": (("asteroid_field", "comet", "point"), ""),
    "salvage": (("derelict", "comet", "asteroid_field"), ""),
    "defend": (("asteroid_field", "signal", "point"), ""),
    "missing": ((), "landable"),
    "courier": ((), "station"),
    "research": ((), ""),
    "anomaly": (("anomaly", "nebula_pocket", "signal", "rogue_planet"), ""),
    "intercept": (("point",), ""),
}
#: What a kind's cinematic looks towards (the place the job is).
CINEMATIC_TARGET = {"research": "giver", "missing": "site2", "courier": "site2"}
BASE_REWARD = {"bounty": 900, "salvage": 700, "defend": 850, "missing": 650, "courier": 600, "research": 550,
               "anomaly": 600, "intercept": 800}

_TITLES = ("Captain", "Chief", "Doctor", "Prospector", "Foreman", "Warden", "Navigator", "Quartermaster",
           "Engineer", "Pilot")
_FOE_EPITHETS = ("the Knife", "Cold Hand", "the Rattler", "Two-Suns", "the Undertaker", "Grin", "the Magpie",
                 "Ash", "the Widow", "Long Shot")
_SHIP_CLASSES = ("freighter", "ore hauler", "survey tender", "pilgrim ship", "tug", "courier")
_SYLLABLES = ("ka", "ren", "to", "vi", "sa", "mor", "el", "da", "nu", "ri", "an", "zo", "bel", "ty", "ash", "ko",
              "mi", "lo", "ves", "ar", "un", "ira", "jun", "ol", "pe", "qua", "sel", "tor", "ya", "dre")


def _name(rng: random.Random, low: int = 2, high: int = 3) -> str:
    return "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(low, high))).capitalize()


@dataclass(frozen=True)
class SideQuestDef:
    id: str
    kind: str
    title: str
    summary: str  # for the station board, the hail and the journal
    giver: Character
    foe: Character | None
    scripts: dict[str, tuple[Line, ...]]  # part -> lines (script id: "<quest id>.<part>")
    cutscene: Cutscene
    chapter: Chapter
    base_reward: int
    resource: str = ""
    amount: int = 0
    site_kinds: tuple[str, ...] = ()
    site2_kind: str = ""


def make_id(kind: str, seed: int) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown side quest kind {kind!r}")
    return f"{PREFIX}{kind}.{seed & 0xFFFFFFFF:08x}"


def is_side(identifier: str) -> bool:
    return identifier.startswith(PREFIX)


def quest_id_of(identifier: str) -> str:
    """The quest id inside a script, cutscene or speaker id (``sq.kind.seed.part`` -> ``sq.kind.seed``)."""
    parts = identifier.split(".")
    if len(parts) < 3 or parts[0] + "." != PREFIX:
        raise KeyError(identifier)
    return ".".join(parts[:3])


def lines(script_id: str) -> tuple[Line, ...]:
    q = quest(quest_id_of(script_id))
    part = script_id[len(q.id) + 1:]
    if part not in q.scripts:
        raise KeyError(script_id)
    return q.scripts[part]


def character(speaker_id: str) -> Character:
    q = quest(quest_id_of(speaker_id))
    if speaker_id == q.giver.id:
        return q.giver
    if q.foe is not None and speaker_id == q.foe.id:
        return q.foe
    raise KeyError(speaker_id)


def cutscene(cutscene_id: str) -> Cutscene:
    q = quest(quest_id_of(cutscene_id))
    if cutscene_id != q.cutscene.id:
        raise KeyError(cutscene_id)
    return q.cutscene


# The generator -------------------------------------------------------------------------------------------
def _pick(rng: random.Random, slots: dict[str, str], options: tuple[str, ...]) -> str:
    return rng.choice(options).format(**slots)


@lru_cache(maxsize=256)
def quest(quest_id: str) -> SideQuestDef:
    """The side quest an id stands for (always the same one)."""
    try:
        _, kind, hexseed = quest_id.split(".")
        seed = int(hexseed, 16)
    except ValueError as error:
        raise KeyError(quest_id) from error
    if kind not in KINDS:
        raise KeyError(quest_id)
    rng = random.Random(seed * 7919 + KINDS.index(kind))
    title_word = rng.choice(_TITLES)
    giver_name = f"{title_word} {_name(rng)} {_name(rng, 2, 2)}"
    voice = rng.choice(VOICE_POOL)
    giver = Character(f"{quest_id}.giver", giver_name, "Side contact", voice, "radio", rng.choice(COLORS), "human",
                      rate=round(rng.uniform(0.95, 1.1), 2))
    foe = None
    slots = {"me": giver_name.split(" ", 1)[1], "ship": f"{_name(rng)}", "foe": "", "cls": rng.choice(_SHIP_CLASSES)}
    if kind in ("bounty", "intercept", "defend"):
        foe_voice = rng.choice([v for v in VOICE_POOL if v != voice])
        foe_name = f"{_name(rng)} {rng.choice(_FOE_EPITHETS)}"
        foe = Character(f"{quest_id}.foe", foe_name, "Wanted", foe_voice, "radio", "crimson", "human",
                        rate=round(rng.uniform(1.0, 1.12), 2))
        slots["foe"] = foe_name
    builder = _BUILDERS[kind]
    title, summary, parts, steps, extra = builder(rng, quest_id, slots, giver, foe)
    scripts = {part: tuple(Line(speaker, text) for speaker, text in lines_) for part, lines_ in parts.items()}
    cut = _cinematic(rng, quest_id, kind, title, giver)
    chapter = Chapter(0, quest_id, title, summary, (Step("cutscene", cut.target, script=cut.id),) + steps,
                      reward=0, delay=0.0)
    site_kinds, site2 = SITE_KINDS[kind]
    return SideQuestDef(quest_id, kind, title, summary, giver, foe, scripts, cut, chapter, BASE_REWARD[kind],
                        extra.get("resource", ""), int(extra.get("amount", 0)), site_kinds, site2)


def _cinematic(rng: random.Random, quest_id: str, kind: str, title: str, giver: Character) -> Cutscene:
    """The scene that plays when the quest is received: a title card, then two or three shots picked for the
    kind of job, each a little different in length, while the contact's briefing plays over them."""
    pools = {
        "bounty": ("target", "chase", "flyby", "reveal"),
        "salvage": ("reveal", "orbit", "flyby", "wide"),
        "defend": ("wide", "target", "chase", "orbit"),
        "missing": ("reveal", "wide", "orbit", "target"),
        "courier": ("chase", "flyby", "orbit", "wide"),
        "research": ("orbit", "wide", "flyby"),
        "anomaly": ("reveal", "target", "wide", "orbit"),
        "intercept": ("chase", "target", "flyby", "reveal"),
    }
    pool = list(pools[kind])
    rng.shuffle(pool)
    shots = [Shot("card", 3.5, "Side Quest", title)]
    shots += [Shot(k, round(rng.uniform(4.5, 7.0), 1)) for k in pool[:rng.randint(2, 3)]]
    target = CINEMATIC_TARGET.get(kind, "site")
    return Cutscene(f"{quest_id}.cine", tuple(shots), f"{quest_id}.brief", target=target)


# Kinds -----------------------------------------------------------------------------------------------------
# Each builder returns (title, summary, {part: [(speaker, text)]}, steps after the cinematic, extras).
# The "brief" part plays over the cinematic; "pitch" is what a hail says before the player accepts.
def _bounty(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g, f = giver.id, foe.id
    title = f"Bounty: {s['foe']}"
    summary = f"{giver.name} has a price on the raider {s['foe']}. Find the gang's hideout and end it."
    parts = {
        "pitch": [(g, _pick(rng, s, ("Pilot, you look like someone who can handle a gun. I have a bounty that needs "
                                  "collecting.",
                                  "Got a minute? There's a raider out there who owes a lot of people, and I'm "
                                  "paying.")))],
        "brief": [(g, _pick(rng, s, ("{foe} hit three of our haulers this month. Crews spaced, cargo gone.",
                                  "{foe} has been bleeding this route dry for a season now. I want it stopped."))),
                  (g, _pick(rng, s, ("I've marked the hideout. Bring {foe} down, then come and collect.",
                                  "The gang lies low in the spot I've marked. Go in hard, and come back paid.")))],
        "taunt": [(f, _pick(rng, s, ("Somebody sent a hero. How sweet. Boys, make it quick.",
                                  "You picked the wrong rock to come knocking on, pilot.",
                                  "Turn around now, and I'll forget I saw you.")))],
        "won": [(g, _pick(rng, s, ("That's {foe} finished. Come and get your money.",
                                "Word travels fast. {foe} is done. Drinks are on me when you dock.")))],
        "paid": [(g, _pick(rng, s, ("As promised. The route breathes easier tonight.",
                                 "Paid in full. If you ever want steady work, you know where I am.")))],
    }
    steps = (Step("goto", "site", "Find the gang's hideout: {target}", done=f"{qid}.taunt"),
             Step("destroy", "site", f"Destroy {s['foe']}'s gang", done=f"{qid}.won",
                  waves=(("raider", "raider"), ("gunship",)) if rng.random() < 0.6 else (("raider", "raider", "raider"),)),
             Step("dock", "giver", "Collect the bounty at {target}", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


def _salvage(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g = giver.id
    ship = f"the {s['cls']} {s['ship']}"
    title = f"Salvage: The {s['ship']}"
    summary = f"{giver.name} lost {ship} and its cargo. Cut the cargo pod free from the wreck."
    ambush = rng.random() < 0.5
    parts = {
        "pitch": [(g, _pick(rng, s, ("Pilot! I lost a ship out there, and everything I own was aboard. Can you help?",
                                  "I'll be honest, I need a favour more than I need a contract. Will you listen?")))],
        "brief": [(g, _pick(rng, s, ("We lost {cls} {ship} to a reactor fault. The crew got out. The cargo didn't.",
                                  "{ship} broke up in the drift. Nobody hurt, thank the stars, but the hold is "
                                  "still out there."))),
                  (g, _pick(rng, s, ("Hold position by the wreck while your clamps cut the pod free. Gently.",
                                  "Get alongside, keep it steady, and cut the cargo pod loose.")))],
        "cut": [(g, _pick(rng, s, ("Easy now. Those clamps are older than both of us.",
                                "Steady. Don't scratch the paint. I'm joking. Mostly.")))],
        "freed": [(g, _pick(rng, s, ("The pod's free! Bring it home.", "You did it. Bring it in, carefully.")))],
        "paid": [(g, _pick(rng, s, ("Everything's here. You saved my business, pilot.",
                                 "I can't thank you enough. Well. I can pay you, which is better.")))],
    }
    steps = (Step("goto", "site", "Reach the wreck of " + ship + ": {target}"),
             Step("hold", "site", "Hold position by the wreck while the cargo is cut free", amount=20.0,
                  script=f"{qid}.cut", done=f"{qid}.freed", waves=(("raider", "raider"),) if ambush else ()),
             Step("dock", "giver", "Return the cargo to {target}", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


def _defend(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g, f = giver.id, foe.id
    title = f"Hold the Line for {s['me']}"
    summary = f"{giver.name}'s mining crew is under threat from {s['foe']}. Guard them until they can pack up."
    parts = {
        "pitch": [(g, _pick(rng, s, ("Pilot, my crew is about to get jumped and I can't reach them in time. You can.",
                                  "We need a guard. Now, not tomorrow. Are you in?")))],
        "brief": [(g, _pick(rng, s, ("My miners are out at the field I marked. {foe} wants their claim, and their "
                                  "ships.",
                                  "There's a crew out there with a full hold and {foe} sniffing around."))),
                  (g, _pick(rng, s, ("Stay close to them while they pack up. Keep {foe}'s people off them.",
                                  "Guard them until they're ready to leave. It won't take long. I hope.")))],
        "taunt": [(f, _pick(rng, s, ("A guard dog. Cute. Let's see how long you last.",
                                  "That claim is mine, pilot. Step aside.")))],
        "safe": [(g, _pick(rng, s, ("They're packed and moving! Thank you, pilot.",
                                 "Everyone's clear. I owe you more than money.")))],
        "paid": [(g, _pick(rng, s, ("Here. Every crew member asked me to say thanks.",
                                 "Paid, with interest. You earned it.")))],
    }
    steps = (Step("goto", "site", "Reach the mining crew: {target}"),
             Step("hold", "site", "Guard the crew while they pack up", amount=35.0, script=f"{qid}.taunt",
                  done=f"{qid}.safe", waves=(("raider", "raider", "raider"),)),
             Step("dock", "giver", "Report to {target}", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


def _missing(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g = giver.id
    lost = f"{_name(rng)}"
    title = f"Missing: {lost}"
    summary = f"{giver.name}'s friend {lost} went down on a world nearby and stopped answering. Find them."
    parts = {
        "pitch": [(g, _pick(rng, s, ("Please. Someone I care about is missing, and nobody else will go looking.",
                                  "I know you're busy. But a friend of mine is lost out there.")))],
        "brief": [(g, _pick(rng, s, (f"{lost} went down to survey a world nearby. That was four days ago.",
                                  f"{lost}'s lander touched down, and then the channel went quiet."))),
                  (g, _pick(rng, s, ("Land where I've marked, and find out what happened. Please.",
                                  f"I've marked the world. Bring {lost} home.")))],
        "found": [(g, _pick(rng, s, (f"You found {lost}! Broken radio, sprained ankle, and very embarrassed. "
                                  "Bring them home.",
                                  f"{lost} is alive! Get them up here, and I'll put the kettle on.")))],
        "paid": [(g, _pick(rng, s, ("Thank you. I mean it. This is all I can spare, but it's yours.",
                                 f"{lost} is home. That's worth more than this, but take it anyway.")))],
    }
    steps = (Step("land", "site2", "Land on {target} and search for " + lost, done=f"{qid}.found"),
             Step("dock", "giver", "Bring " + lost + " home to {target}", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


def _courier(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g = giver.id
    title = rng.choice(("A Discreet Delivery", "Sealed Orders", "Special Handling", "Hand Delivery Only"))
    summary = f"{giver.name} needs a sealed package carried by hand to another station, no questions asked."
    parts = {
        "pitch": [(g, _pick(rng, s, ("I have something that needs moving. Quietly. Interested?",
                                  "You don't look like you ask too many questions. I like that.")))],
        "brief": [(g, _pick(rng, s, ("This package goes to the station I've marked. Hand delivery only.",
                                  "One package, one destination, no scans. Simple."))),
                  (g, _pick(rng, s, ("Don't open it. Really. Then come back and tell me it arrived.",
                                  "It's not dangerous. Probably. Come back when it's delivered.")))],
        "delivered": [(g, _pick(rng, s, ("They've signed for it. Come back for your pay.",
                                      "Delivered. My contact says you were very polite.")))],
        "paid": [(g, _pick(rng, s, ("Good work. Forget you ever carried it.",
                                 "Here's your pay. And a little extra for not peeking.")))],
    }
    steps = (Step("dock", "site2", "Deliver the package to {target}", done=f"{qid}.delivered"),
             Step("dock", "giver", "Return to {target} for payment", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


def _research(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g = giver.id
    resource, label, rock = rng.choice(RESEARCH_RESOURCES)
    amount = rng.randint(6, 12)
    title = f"Samples for {s['me']}"
    summary = f"{giver.name} needs {amount} units of {label} for an experiment that can't wait for the market."
    parts = {
        "pitch": [(g, _pick(rng, s, ("Pilot, my experiment is about to fail for want of raw samples. Can you mine?",
                                  "I need fresh samples, not market stock. Do you have a laser?")))],
        "brief": [(g, f"I need {label}, freshly mined. {amount} units."),
                  (g, _pick(rng, s, (f"Look for the {rock} asteroids. Then bring it straight to me.",
                                  f"The {rock} rocks have it. Quick as you can, please.")))],
        "full": [(g, _pick(rng, s, ("That's enough! Bring it in.", "Perfect. Now get it here before it warms up.")))],
        "paid": [(g, _pick(rng, s, ("Wonderful. I might even get published.",
                                 "Exactly what I needed. Here, with my thanks.")))],
    }
    steps = (Step("collect", "", f"Mine {label}", done=f"{qid}.full", amount=amount, resource=resource),
             Step("deliver", "giver", f"Deliver the {label} to " + "{target}", done=f"{qid}.paid", amount=amount,
                  resource=resource))
    return title, summary, parts, steps, {"resource": resource, "amount": amount}


def _anomaly(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g = giver.id
    title = rng.choice(("Strange Readings", "Something in the Dark", "The Hum", "A Second Opinion"))
    summary = f"{giver.name} wants close-range readings of something strange nearby."
    parts = {
        "pitch": [(g, _pick(rng, s, ("My instruments are picking up something odd. I'd like a second opinion, up close.",
                                  "Have you ever heard space hum? I have. I'd like to know why.")))],
        "brief": [(g, _pick(rng, s, ("There's a reading out there that doesn't match anything in my books.",
                                  "Something nearby is humming at a frequency nothing natural should make."))),
                  (g, _pick(rng, s, ("Sit close to it for a while and let your sensors drink it in.",
                                  "Hold position near it and record everything. Then come and tell me.")))],
        "recorded": [(g, _pick(rng, s, ("Got it! That's fascinating. Bring me the full log.",
                                     "Oh, that is strange. Come back, I need to see this properly.")))],
        "paid": [(g, _pick(rng, s, ("Thank you. I'm going to be up all night with this.",
                                 "Remarkable. Here's your fee, and my eternal curiosity.")))],
    }
    steps = (Step("goto", "site", "Fly to the strange readings: {target}"),
             Step("hold", "site", "Hold position and record the readings", amount=30.0, done=f"{qid}.recorded"),
             Step("dock", "giver", "Bring the readings to {target}", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


def _intercept(rng, qid, s, giver, foe):  # type: ignore[no-untyped-def]
    g, f = giver.id, foe.id
    title = f"Intercept: {s['foe']}"
    summary = f"{giver.name} knows where {s['foe']}'s smugglers will meet. Get there first."
    parts = {
        "pitch": [(g, _pick(rng, s, ("I know where a smuggling run will be tonight. Want to ruin someone's evening?",
                                  "There's a meet happening out in the dark, and I'd love it to go badly.")))],
        "brief": [(g, _pick(rng, s, ("{foe}'s smugglers are meeting at the point I've marked.",
                                  "{foe} is moving contraband tonight. I know exactly where."))),
                  (g, _pick(rng, s, ("Break up the meeting, then come back for your fee.",
                                  "Get there, scatter them, and let me know it's done.")))],
        "taunt": [(f, _pick(rng, s, ("Who tipped you off? Never mind. You won't be telling anyone.",
                                  "Wrong place, wrong time, pilot.")))],
        "won": [(g, _pick(rng, s, ("That's the run broken up. Nicely done.",
                                "They'll think twice before using that route again.")))],
        "paid": [(g, _pick(rng, s, ("Here's your fee. This never happened.", "Pleasure doing business, pilot.")))],
    }
    steps = (Step("goto", "site", "Reach the smugglers' meeting point: {target}", done=f"{qid}.taunt"),
             Step("destroy", "site", f"Scatter {s['foe']}'s smugglers", done=f"{qid}.won",
                  waves=(("raider", "raider"),) if rng.random() < 0.5 else (("raider",), ("raider", "gunship"))),
             Step("dock", "giver", "Report to {target}", done=f"{qid}.paid"))
    return title, summary, parts, steps, {}


_BUILDERS = {"bounty": _bounty, "salvage": _salvage, "defend": _defend, "missing": _missing, "courier": _courier,
             "research": _research, "anomaly": _anomaly, "intercept": _intercept}


def validate(quest_id: str) -> None:
    """Every script and speaker of a quest resolves (run by the tests over many seeds)."""
    q = quest(quest_id)
    for part, lines_ in q.scripts.items():
        assert lines_, f"{quest_id}.{part} is empty"
        for line in lines_:
            character(line.speaker)
            assert "{" not in line.text, f"unfilled slot in {quest_id}.{part}: {line.text}"
    assert q.cutscene.script == f"{quest_id}.brief" and "brief" in q.scripts and "pitch" in q.scripts
    for step in q.chapter.steps[1:]:
        for sid in (step.script, step.done):
            if sid:
                lines(sid)
