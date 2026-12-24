"""Building blocks for procedurally generated alien civilisations (SH-014). Pure data, all original.

A civilisation is assembled from a body plan, a temperament and a form of
government, plus a generated name, tech level and colour. The temperament
does the most work: it sets how strangers are first regarded, how each
first-contact answer lands, how gifts are received and whether mining in
their space offends them.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Ways to answer a first-contact hail. Ids are used in code; labels are shown.
FIRST_CONTACT_OPTIONS: tuple[tuple[str, str], ...] = (
    ("peace", "ANSWER IN PEACE"),
    ("charts", "SHARE YOUR STAR CHARTS"),
    ("gift", "OFFER A GIFT ({gift} CR)"),
    ("silence", "STAY SILENT"),
)
FIRST_CONTACT_GIFT = 400


@dataclass(frozen=True)
class BodyPlan:
    id: str
    noun: str  # "a colonial swarm"
    description: str
    palette: tuple[str, str]  # portrait colours (palette names), body then detail
    shape: str  # portrait generator style: blob | lattice | tendril | shell | machine | drifter


@dataclass(frozen=True)
class Temperament:
    id: str
    adjective: str
    base_reputation: int  # standing towards a stranger after first contact, before the answer
    contact: dict[str, int]  # first-contact answer -> reputation change
    gift_factor: float  # reputation per 100 credits of gifts
    dislikes_mining: bool
    greeting: tuple[str, ...]  # hail lines; {player} {name} {species} are filled in
    replies: dict[str, str]  # first-contact answer -> their reply


BODY_PLANS: tuple[BodyPlan, ...] = (
    BodyPlan("swarm", "a colonial swarm", "Thousands of small bodies sharing one slow mind.", ("amber", "gold"),
             "blob"),
    BodyPlan("lattice", "a crystalline lattice", "Living mineral that grows its thoughts in facets.", ("ice", "cyan"),
             "lattice"),
    BodyPlan("cephaloid", "bioluminescent cephaloids", "Soft-bodied, many-armed, speaking in light.",
             ("orchid", "nebula_pink"), "tendril"),
    BodyPlan("burrower", "silicate burrowers", "Armoured diggers from high-gravity worlds.", ("clay", "sand"), "shell"),
    BodyPlan("choir", "a machine choir", "Self-built machines whose ancestors are long forgotten.",
             ("steel", "lime"), "machine"),
    BodyPlan("drifter", "gas-bag drifters", "Buoyant giants that grew up in the clouds of gas worlds.",
             ("teal", "sky"), "drifter"),
)

TEMPERAMENTS: tuple[Temperament, ...] = (
    Temperament("curious", "curious", 5, {"peace": 10, "charts": 20, "gift": 8, "silence": -10}, 1.0, False,
                ("UNKNOWN VESSEL. WE ARE {name}. WHAT ARE YOU?", "TELL US WHERE YOU HAVE BEEN."),
                {"peace": "YOU ARE WELCOME. WE HAVE SO MANY QUESTIONS.",
                 "charts": "SUCH STARS! WE WILL STUDY THESE FOR A LONG TIME.",
                 "gift": "A STRANGE CUSTOM. WE ACCEPT IT.",
                 "silence": "SILENCE? HOW DISAPPOINTING."}),
    Temperament("mercantile", "mercantile", 5, {"peace": 8, "charts": 10, "gift": 18, "silence": -8}, 1.6, False,
                ("VESSEL, YOU ARE IN {name} SPACE.", "STATE YOUR BUSINESS. TRADE IS WELCOME."),
                {"peace": "PEACE IS GOOD FOR BUSINESS.",
                 "charts": "NEW ROUTES. USEFUL. OUR TRADERS THANK YOU.",
                 "gift": "A GENEROUS OPENING. LET US DO BUSINESS.",
                 "silence": "NO BUSINESS, THEN. MOVE ALONG."}),
    Temperament("territorial", "territorial", -10, {"peace": 12, "charts": -5, "gift": 6, "silence": -15}, 0.8, True,
                ("YOU HAVE CROSSED INTO {name} SPACE.", "IDENTIFY YOURSELF. DO NOT TAKE WHAT IS OURS."),
                {"peace": "VERY WELL. KEEP TO OUR LAWS AND YOU MAY PASS.",
                 "charts": "YOU MAPPED OUR STARS? WE WILL REMEMBER THAT.",
                 "gift": "TRIBUTE. ACCEPTABLE.",
                 "silence": "SILENCE IS AN ANSWER. WE ARE WATCHING YOU."}),
    Temperament("contemplative", "contemplative", 0, {"peace": 15, "charts": 8, "gift": 2, "silence": 4}, 0.5,
                False,
                ("A NEW VOICE IN THE DARK.", "WE ARE {name}. BE STILL A MOMENT, AND LISTEN."),
                {"peace": "PEACE. THE STARS ARE WIDE ENOUGH FOR ALL.",
                 "charts": "YOUR PATH IS NOW PART OF OURS.",
                 "gift": "WE HAVE NO USE FOR THIS. BUT THE THOUGHT IS SEEN.",
                 "silence": "YOU LISTEN. GOOD."}),
    Temperament("zealous", "zealous", -5, {"peace": 10, "charts": 4, "gift": 10, "silence": -12}, 1.0, True,
                ("THESE STARS ARE SACRED TO {name}.", "WHO ENTERS THE HOLY DARK?"),
                {"peace": "THEN TRAVEL HUMBLY AMONG THE SACRED STARS.",
                 "charts": "YOU COUNTED THE HOLY LIGHTS. BOLD.",
                 "gift": "AN OFFERING. IT IS RECEIVED.",
                 "silence": "SILENCE IS DISRESPECT."}),
    Temperament("reclusive", "reclusive", -5, {"peace": 5, "charts": -8, "gift": -4, "silence": 10}, 0.4, False,
                ("...", "YOU ARE IN {name} SPACE. PASS QUICKLY."),
                {"peace": "NOTED. NOW PLEASE GO.",
                 "charts": "WE DID NOT ASK FOR THIS.",
                 "gift": "WE DO NOT WANT YOUR THINGS.",
                 "silence": "GOOD. WE UNDERSTAND EACH OTHER."}),
)

#: Forms of government: the name format and how strongly they hold their borders.
GOVERNMENTS: tuple[tuple[str, str], ...] = (
    ("hegemony", "{name} HEGEMONY"),
    ("concord", "{name} CONCORD"),
    ("collective", "{name} COLLECTIVE"),
    ("dominion", "{name} DOMINION"),
    ("synod", "{name} SYNOD"),
    ("consortium", "{name} CONSORTIUM"),
    ("assembly", "{name} ASSEMBLY"),
)

CIV_COLORS: tuple[str, ...] = ("amber", "cyan", "orchid", "lime", "nebula_pink", "gold", "sky", "orange", "ice")

TECH_LABELS: dict[int, str] = {1: "PRE-WARP", 2: "SPACEFARING", 3: "INTERSTELLAR", 4: "ADVANCED", 5: "ASCENDANT"}

#: Talking topics (the comms screen once contact is made).
TALK_TOPICS: tuple[tuple[str, str], ...] = (
    ("greet", "EXCHANGE GREETINGS"),
    ("people", "ASK ABOUT THEIR PEOPLE"),
    ("neighbours", "ASK ABOUT THEIR NEIGHBOURS"),
    ("gift", "OFFER A GIFT ({gift} CR)"),
    ("leave", "CLOSE CHANNEL"),
)
TALK_GIFT = 250


def body_plan(plan_id: str) -> BodyPlan:
    for plan in BODY_PLANS:
        if plan.id == plan_id:
            return plan
    raise KeyError(f"unknown body plan {plan_id!r}")


def temperament(temperament_id: str) -> Temperament:
    for t in TEMPERAMENTS:
        if t.id == temperament_id:
            return t
    raise KeyError(f"unknown temperament {temperament_id!r}")


def _validate() -> None:
    answers = {o for o, _ in FIRST_CONTACT_OPTIONS}
    for t in TEMPERAMENTS:
        if set(t.contact) != answers or set(t.replies) != answers:
            raise ValueError(f"temperament {t.id} must cover every first-contact answer")


_validate()
