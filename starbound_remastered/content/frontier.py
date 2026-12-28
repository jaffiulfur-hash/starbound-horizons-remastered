"""The Lunar Frontier's campaign: the places on the Moon, the missions, the base's modules, the cast and what they say.

The rules are ``sim.sol.frontier``. Places are the real ones (selenographic degrees, east positive): the Apollo
landing sites and the robots' (NASA and NSSDCA coordinates), and the south pole's ice, high ground and craters that
today's plans for a base are drawn around. The people, the base and what happens there are this game's.

A site has *spots*: a bearing (degrees clockwise from north) and a distance (m) from its landing pad. ``landmark`` is
the one at the site's own coordinates; the pad is found on flat ground a short walk from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from starbound_remastered.content.story import Character, Line

BASE = "selene"


@dataclass(frozen=True)
class Spot:
    bearing: float
    distance: float
    label: str


@dataclass(frozen=True)
class Site:
    id: str
    name: str
    lat: float
    lon: float
    text: str
    geology: str  # what a sample within a few kilometres is
    landmark: str = ""  # a prop (``sim.sol.frontier.PROPS``) at the coordinates
    landmark_name: str = ""
    heritage: str = ""  # a historic site: what the visitor reads there
    spots: dict[str, Spot] = field(default_factory=dict)


SITES: dict[str, Site] = {s.id: s for s in (
    Site("tranquility", "Tranquility Base", 0.67416, 23.47314,
         "Where people first stood on another world: Apollo 11, 20 July 1969.", "mare basalt", "lm", "Eagle",
         "Apollo 11, 1969. The descent stage of Eagle stands where Armstrong and Aldrin left it.",
         {"quake": Spot(150.0, 60.0, "Seismometer site")}),
    Site("tycho", "Tycho's Rays", -40.98, -11.51,
         "The ejecta blanket of the Moon's brightest crater, 108 million years old. Surveyor 7 landed here in 1968.",
         "impact breccia", "surveyor", "Surveyor 7",
         "Surveyor 7, 1968. The last of the robots that proved the ground would hold a lander."),
    Site("hadley", "Hadley Rille", 26.13222, 3.63386,
         "A lava channel a kilometre wide under the Apennine front. Apollo 15 brought the first rover.", "mare basalt",
         "lm_rover", "Falcon and Rover 1",
         "Apollo 15, 1971. Falcon's descent stage, and the first car driven on another world.",
         {"rille": Spot(265.0, 620.0, "The rille's edge"), "ridge": Spot(195.0, 420.0, "The ridge")}),
    Site("fra_mauro", "Fra Mauro", -3.64530, -17.47136,
         "Hills thrown out by the impact that dug the Imbrium basin. Apollo 14.", "impact breccia", "lm", "Antares",
         "Apollo 14, 1971. Two golf balls are out here somewhere."),
    Site("procellarum", "Ocean of Storms", -3.01239, -23.42157,
         "Dark lava plains rich in titanium. Apollo 12 walked to Surveyor 3 from here.", "mare basalt", "lm",
         "Intrepid", "Apollo 12, 1969. Intrepid set down 160 metres from Surveyor 3."),
    Site("descartes", "Descartes Highlands", -8.97301, 15.50019,
         "Old, bright highland crust, four billion years old. Apollo 16.", "highland anorthosite", "lm_rover", "Orion",
         "Apollo 16, 1972. The first landing in the lunar highlands."),
    Site("taurus", "Taurus-Littrow", 20.19080, 30.77168,
         "A valley deeper than the Grand Canyon. The last crew of Apollo left from here in 1972.", "mare basalt",
         "lm_rover", "Challenger", "Apollo 17, 1972. The last footprints of the first age of exploration."),
    Site("lunokhod", "Sea of Rains", 38.2378, -35.0017,
         "Luna 17 set the first robotic rover, Lunokhod 1, down here in 1970.", "mare basalt", "lunokhod",
         "Lunokhod 1", "Lunokhod 1, 1970. It drove ten kilometres and worked for ten months."),
    Site("selene", "Port Selene", -86.0, 2.0,
         "High ground near the south pole. The Earth never sets here, and there is ice within reach.",
         "highland anorthosite"),
    Site("shackleton", "Shackleton Cold Trap", -89.62, 128.0,
         "Ground near the pole that has not seen the Sun in two billion years. There is water ice in the soil.",
         "icy regolith", spots={"drill": Spot(80.0, 70.0, "Drill site")}),
    Site("daedalus", "Daedalus Plain", -5.9, 179.4,
         "The middle of the far side: the only place near Earth that never hears its radio noise.",
         "highland anorthosite", spots={"dish": Spot(40.0, 90.0, "Telescope site"),
                                         "relay": Spot(110.0, 360.0, "Relay site")}),
    Site("aristarchus", "Aristarchus Plateau", 23.7, -47.4,
         "The brightest crater on the near side, beside old volcanic vents.", "impact breccia",
         spots={"wreck": Spot(330.0, 110.0, "Hopper Nine"), "shelter": Spot(300.0, 430.0, "Suit beacon")}),
    Site("copernicus", "Copernicus Rim", 9.62, -23.0,
         "A young crater 93 kilometres across, with terraces like a staircase.", "impact breccia"),
)}

#: The historic sites, in the order they were made (the Heritage Trail).
HERITAGE = tuple(s.id for s in SITES.values() if s.heritage)


# The base ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Module:
    id: str
    name: str
    text: str
    credits: int
    materials: int
    spot: Spot
    needs: str = ""
    crew: int = 0  # people it houses
    income: int = 0  # credits a day of the game's clock


MODULES: dict[str, Module] = {m.id: m for m in (
    Module("habitat", "Habitat", "Air, beds and a galley. Refills your suit and repairs your ship at the base.",
           1500, 20, Spot(15.0, 72.0, "Habitat"), crew=4),
    Module("solar", "Solar Array", "Tall panels that follow the low polar Sun. Recharges ships at the base.",
           800, 12, Spot(75.0, 88.0, "Solar array")),
    Module("isru", "Oxygen Plant", "Bakes oxygen and metal out of the soil. Free fuel and air at the base.",
           2500, 30, Spot(125.0, 100.0, "Oxygen plant"), "solar", income=300),
    Module("reactor", "Fusion Reactor", "Burns helium-3 from the soil. Keeps the lights on through the long night.",
           4000, 45, Spot(200.0, 165.0, "Fusion reactor"), "isru", income=500),
    Module("mast", "Beacon Mast", "Talks to Earth and guides ships in. More contracts, better paid.",
           1800, 18, Spot(290.0, 86.0, "Beacon mast"), "habitat"),
    Module("pad", "Landing Pad", "Sintered soil and lights: no more dust storms over the windows.",
           1500, 25, Spot(0.0, 0.0, "Landing pad"), "mast"),
    Module("dome", "Greenhouse Dome", "Wheat, tomatoes and one stubborn orange tree. Room for more people.",
           5000, 50, Spot(335.0, 130.0, "Greenhouse"), "reactor", crew=12, income=600),
    Module("garage", "Rover Garage", "Bigger motors and better springs: the rover goes half as fast again.",
           2200, 24, Spot(48.0, 125.0, "Rover garage"), "habitat"),
    Module("observatory", "Observatory", "Looks at the sky through no air at all.",
           6000, 40, Spot(245.0, 120.0, "Observatory"), "reactor", crew=4, income=700),
)}

#: Better suits, sold at the base: (name, oxygen and battery factor, credits).
SUITS = (("Standard suit", 1.0, 0), ("Long-walk suit", 1.6, 1800), ("Prospector suit", 2.4, 4500))


# Missions ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Step:
    """One thing to do. ``kind``: ``orbit`` (``body``, for ``amount`` seconds), ``land`` (``site``), ``eva``,
    ``visit`` (``spot``), ``sample`` (``amount``, of ``geology`` or ``resource`` if given), ``work`` (at ``spot``:
    leaves ``prop`` there, or does ``task``), ``drive`` (``amount`` metres), ``build`` (``module``), ``board``."""

    kind: str
    text: str
    site: str = ""
    spot: str = ""
    amount: float = 0.0
    body: str = "moon"
    geology: str = ""
    resource: str = ""
    prop: str = ""
    task: str = ""  # the prompt of a ``work`` step
    module: str = ""
    done: str = ""  # a script when it is finished


@dataclass(frozen=True)
class Mission:
    id: str
    name: str
    text: str
    steps: tuple[Step, ...]
    credits: int = 0
    materials: int = 0
    intro: str = ""
    outro: str = ""
    gives: str = ""  # "rover": the rover comes with the mission
    crew: int = 0  # people who join the base at its end


MISSIONS: tuple[Mission, ...] = (
    Mission("outbound", "Outbound", "The Moon is three days away for a rocket and half a minute for you.",
            (Step("orbit", "Fly to the Moon and enter orbit"),),
            400, intro="lf.outbound", outro="lf.outbound.end"),
    Mission("footfall", "Footfall", "Land where the first people landed, and pay your respects.",
            (Step("land", "Land at Tranquility Base", "tranquility"),
             Step("eva", "Go outside", "tranquility", done="lf.footfall.out"),
             Step("visit", "Walk to the Apollo 11 descent stage", "tranquility", "landmark", done="lf.footfall.eagle"),
             ),
            500, intro="lf.footfall", outro="lf.footfall.end"),
    Mission("regolith", "Moonquake", "Before anyone builds here, find out how much the ground shakes.",
            (Step("sample", "Take rock samples from the mare", "tranquility", amount=3, geology="mare basalt"),
             Step("work", "Set up the seismometer", "tranquility", "quake", prop="seismometer",
                  task="SET UP THE SEISMOMETER", done="lf.regolith.quake"),
             Step("board", "Climb back aboard the ship", "tranquility")),
            600, 6, intro="lf.regolith", outro="lf.regolith.end"),
    Mission("rays", "The Rays of Tycho", "The youngest great crater threw its insides across half the Moon.",
            (Step("land", "Land on Tycho's rays", "tycho"),
             Step("visit", "Find Surveyor 7", "tycho", "landmark", done="lf.rays.robot"),
             Step("sample", "Collect impact breccia", "tycho", amount=3, geology="impact breccia"),
             Step("board", "Bring the samples aboard", "tycho")),
            700, 6, intro="lf.rays", outro="lf.rays.end"),
    Mission("wheels", "Four Wheels", "A rover, and a canyon to drive it to.",
            (Step("land", "Land at Hadley Rille", "hadley"),
             Step("eva", "Go outside: the rover unloads itself", "hadley", done="lf.wheels.rover"),
             Step("drive", "Drive the rover", "hadley", amount=150),
             Step("visit", "Drive to the rille's edge", "hadley", "rille", done="lf.wheels.rille"),
             Step("sample", "Sample the old lava", "hadley", amount=2),
             Step("board", "Drive back and board", "hadley")),
            900, 8, intro="lf.wheels", outro="lf.wheels.end", gives="rover"),
    Mission("coldtrap", "Cold Trap", "Without water there is no base. Look where the Sun has never been.",
            (Step("land", "Land in the Shackleton cold trap", "shackleton"),
             Step("work", "Start the ice drill", "shackleton", "drill", prop="drill", task="START THE DRILL",
                  done="lf.coldtrap.drill"),
             Step("sample", "Collect icy soil", "shackleton", amount=3, resource="water_ice"),
             Step("board", "Bring the ice aboard before it warms", "shackleton")),
            1200, 12, intro="lf.coldtrap", outro="lf.coldtrap.end"),
    Mission("groundbreaking", "Groundbreaking", "High ground, constant Earth, ice next door. This is the place.",
            (Step("land", "Land at Port Selene", BASE, done="lf.ground.site"),
             Step("build", "Build the Habitat", BASE, module="habitat", done="lf.ground.habitat"),
             Step("build", "Build the Solar Array", BASE, module="solar")),
            1500, 20, intro="lf.ground", outro="lf.ground.end", crew=2),
    Mission("farside", "The Quiet Side", "Behind the Moon there is no radio from Earth: no noise, and no help.",
            (Step("land", "Land on the Daedalus plain", "daedalus", done="lf.farside.quiet"),
             Step("work", "Raise the radio telescope", "daedalus", "dish", prop="dish", task="RAISE THE TELESCOPE"),
             Step("work", "Place the relay", "daedalus", "relay", prop="relay", task="PLACE THE RELAY",
                  done="lf.farside.relay"),
             Step("land", "Take the recordings to Port Selene", BASE)),
            1600, 14, intro="lf.farside", outro="lf.farside.end"),
    Mission("distress", "Hopper Nine", "A prospector is down near Aristarchus, and their air is running out.",
            (Step("land", "Land near the distress beacon", "aristarchus"),
             Step("visit", "Search the wreck of Hopper Nine", "aristarchus", "wreck", done="lf.distress.wreck"),
             Step("work", "Reach the prospector", "aristarchus", "shelter", task="SHARE YOUR AIR",
                  done="lf.distress.found"),
             Step("board", "Bring them aboard", "aristarchus"),
             Step("land", "Fly them to Port Selene", BASE)),
            2000, 16, intro="lf.distress", outro="lf.distress.end", crew=1),
    Mission("fuel", "Fuel from Stone", "Half the weight of Moon rock is oxygen. Take it out and you can fly on it.",
            (Step("land", "Land on the Ocean of Storms", "procellarum"),
             Step("sample", "Collect titanium-rich basalt", "procellarum", amount=4, geology="mare basalt"),
             Step("board", "Bring the ore aboard", "procellarum"),
             Step("build", "Build the Oxygen Plant at Port Selene", BASE, module="isru", done="lf.fuel.plant")),
            2200, 24, intro="lf.fuel", outro="lf.fuel.end", crew=1),
    Mission("longnight", "The Long Night", "Night here lasts two weeks. Solar panels don't.",
            (Step("sample", "Find helium-3 in the soil: walk and keep sampling", amount=2, resource="helium3"),
             Step("board", "Bring the helium-3 aboard"),
             Step("build", "Build the Fusion Reactor at Port Selene", BASE, module="reactor",
                  done="lf.night.lights")),
            2600, 26, intro="lf.night", outro="lf.night.end", crew=2),
    Mission("harbour", "Open Harbour", "A light in the window, so people can find the way.",
            (Step("build", "Build the Beacon Mast", BASE, module="mast", done="lf.harbour.mast"),
             Step("build", "Build the Landing Pad", BASE, module="pad")),
            2800, 26, intro="lf.harbour", outro="lf.harbour.end"),
    Mission("citizens", "First Citizens", "Twelve people are waiting in Earth orbit with one bag each.",
            (Step("orbit", "Meet the passenger ferry in Earth orbit", body="earth", amount=8,
                  done="lf.citizens.aboard"),
             Step("land", "Land them at Port Selene", BASE, done="lf.citizens.down"),
             Step("visit", "Walk them to the Habitat", BASE, "habitat")),
            6000, 40, intro="lf.citizens", outro="lf.citizens.end", crew=12),
)


# The cast ------------------------------------------------------------------------------------------------------
CHARACTERS: dict[str, Character] = {c.id: c for c in (
    Character("lf.control", "Director Noor Haddad", "Selene Programme", 657, "radio", "sky", "human", rate=1.02),
    Character("lf.geo", "Dr. Mateus Viana", "Lunar Geology", 414, "radio", "gold", "human", rate=1.02),
    Character("lf.eng", "Wren Castellan", "Base Engineering", 450, "radio", "lime", "human", rate=0.97),
    Character("lf.joss", "Joss Albrecht", "Hopper Nine", 233, "distress", "orange", "human", rate=1.05),
    Character("lf.joss2", "Joss Albrecht", "Port Selene", 233, "radio", "orange", "human", rate=1.0),
    Character("lf.ferry", "Ferry Captain Imai", "Passenger Ferry Lark", 512, "radio", "green", "human", rate=1.0),
)}


def _s(*lines: tuple[str, str]) -> tuple[Line, ...]:
    return tuple(Line(f"lf.{who}", text) for who, text in lines)


SCRIPTS: dict[str, tuple[Line, ...]] = {
    "lf.outbound": _s(
        ("control", "Pilot, this is Noor Haddad at the Selene Programme. Welcome to the Solar System. The original one."),
        ("control", "We are going back to the Moon, and this time we mean to stay. You have the ship. We have the plan."),
        ("control", "Open the Frontier screen, set your course, and let the drive do the walking.")),
    "lf.outbound.end": _s(
        ("control", "Good orbit. Take a second and look down. Twelve people had walked there when I was born.")),
    "lf.footfall": _s(
        ("control", "Before we break new ground, I want you to stand on some old ground. Tranquility Base."),
        ("control", "Set course for the site. Your computer will bring you down on a clear patch a short walk away.")),
    "lf.footfall.out": _s(
        ("geo", "Mateus Viana, geology. Mind your step out there. You weigh a sixth of what your legs expect.")),
    "lf.footfall.eagle": _s(
        ("control", "There it is. Eagle's lower half, right where they left it."),
        ("control", "Look, but do not touch. Those bootprints are older than anyone on this channel.")),
    "lf.footfall.end": _s(
        ("control", "Thank you for that. Now let us go to work.")),
    "lf.regolith": _s(
        ("geo", "While you are there, I would like three samples and one very quiet minute."),
        ("geo", "The Apollo seismometers heard moonquakes for eight years. Set up a new one and we can listen again.")),
    "lf.regolith.quake": _s(
        ("geo", "Signal is good. I can hear your footsteps. Oh, and something a long way down. She is still awake.")),
    "lf.regolith.end": _s(
        ("eng", "Wren Castellan, engineering. Quakes that size, I can build for. Consider me interested.")),
    "lf.rays": _s(
        ("geo", "Next stop, Tycho. When it formed, dinosaurs could have looked up and seen the flash."),
        ("geo", "The rock there came from kilometres down. It is the cheapest deep drill hole in the Solar System.")),
    "lf.rays.robot": _s(
        ("geo", "Surveyor Seven. It dug trenches with a little arm and sent back pictures of its own feet.")),
    "lf.rays.end": _s(
        ("geo", "Beautiful. Shocked, melted and welded back together. I know how it feels.")),
    "lf.wheels": _s(
        ("eng", "I have bolted something to your hold. It has four wheels, two motors and no brakes to speak of."),
        ("eng", "Take it to Hadley Rille. The first one ever driven up here is still parked there.")),
    "lf.wheels.rover": _s(
        ("eng", "There she is. Walk up to it and climb on. If it tips, that is a feature.")),
    "lf.wheels.rille": _s(
        ("geo", "Stop there. Stop well there. That channel is three hundred metres deep, and lava cut it.")),
    "lf.wheels.end": _s(
        ("eng", "And you brought it back in one piece. The rover rides with you from now on.")),
    "lf.coldtrap": _s(
        ("control", "A base needs water. Hauling it from Earth costs more than gold does."),
        ("geo", "There are places at the south pole that have been dark for two billion years. Comets left ice there."),
        ("geo", "It will be black as ink and colder than Pluto. Keep your lamp on.")),
    "lf.coldtrap.drill": _s(
        ("geo", "Drill is turning. Wait. Wait. That is frost on the bit. Pilot, that is water.")),
    "lf.coldtrap.end": _s(
        ("control", "Water. Do you know what that means? It means we can stay.")),
    "lf.ground": _s(
        ("control", "We have picked the ground. High, level, an hour's drive from the ice, and the Earth never sets."),
        ("control", "It is called Port Selene. At the moment it is a flat piece of dust. Go and fix that."),
        ("eng", "Order modules on the Frontier screen. I drop the crates, you put them together.")),
    "lf.ground.site": _s(
        ("eng", "Good spot. Habitat first. Everything else can wait outside.")),
    "lf.ground.habitat": _s(
        ("eng", "Pressure is holding. Pilot, there is a room on the Moon, and you built it.")),
    "lf.ground.end": _s(
        ("control", "Lights on at Port Selene. Wren and Mateus are packing. You will have company tonight.")),
    "lf.farside": _s(
        ("geo", "I have wanted this one all my life. A radio telescope where the Earth cannot shout over the stars."),
        ("control", "Behind the Moon you will have no contact with us until the relay is up. Do take care.")),
    "lf.farside.quiet": _s(
        ("control", "Pilot, we are losing you. Good l")),
    "lf.farside.relay": _s(
        ("control", "Pilot? Pilot! There you are. You would not believe how long that felt."),
        ("geo", "I am getting it. Hydrogen, from before there were any stars. It sounds like rain.")),
    "lf.farside.end": _s(
        ("geo", "I have been sitting here with the headphones on for an hour. Thank you.")),
    "lf.distress": _s(
        ("joss", "Mayday, mayday. Hopper Nine, down on the Aristarchus plateau. Tank's cracked. I am walking away from it."),
        ("control", "That is Joss Albrecht. A prospector, out there alone. You are the only ship within a day of them."),
        ("control", "Go.")),
    "lf.distress.wreck": _s(
        ("eng", "Nobody aboard. The seat is empty and the spare air is gone. Good. That means they are walking."),
        ("eng", "I have a suit beacon to the west. It is faint. Take the rover.")),
    "lf.distress.found": _s(
        ("joss", "Oh, you beautiful lunatic. I had started talking to a rock. It was winning."),),
    "lf.distress.end": _s(
        ("joss2", "They have a galley here. Pilot, they have soup. I may never leave."),
        ("control", "Welcome to Port Selene, Joss. We could use a prospector.")),
    "lf.fuel": _s(
        ("joss2", "You are burning fuel you hauled from Earth? That is adorable. You are standing on fuel."),
        ("eng", "They are right. Bring me titanium basalt from the Ocean of Storms and I can cook the oxygen out of it.")),
    "lf.fuel.plant": _s(
        ("eng", "First litre. Clean, cold and made of Moon. Your tanks are on the house from now on.")),
    "lf.fuel.end": _s(
        ("control", "No other place off the Earth has ever fed itself. Remember today.")),
    "lf.night": _s(
        ("eng", "Trouble is coming, on schedule. Night. Two weeks of it, and our panels will be ornaments."),
        ("joss2", "The Sun has been blowing helium-3 into this dust for four billion years. Keep digging and you will find some."),
        ("eng", "Two good samples will start a reactor. Any flat ground will do, but not the young craters.")),
    "lf.night.lights": _s(
        ("eng", "Bringing it up. Three. Two. One. There. Look at the windows."),),
    "lf.night.end": _s(
        ("control", "I can see you from my balcony. I know I cannot. I am telling you I can.")),
    "lf.harbour": _s(
        ("control", "People are asking when they can come. I have not had to answer that before."),
        ("eng", "Then we need a harbour. A mast to call them in, and a pad so they do not sandblast my greenhouse plans.")),
    "lf.harbour.mast": _s(
        ("eng", "Beacon is lit. Any ship this side of Mars can find us now.")),
    "lf.harbour.end": _s(
        ("control", "Port Selene is open. Pilot, there is one more flight I want you to make.")),
    "lf.citizens": _s(
        ("control", "Twelve people. A baker, two teachers, a family of four. They are not astronauts. They are neighbours."),
        ("control", "The ferry Lark is waiting in Earth orbit. Bring them home.")),
    "lf.citizens.aboard": _s(
        ("ferry", "Lark to Frontier ship. Twelve souls transferred, and one cat nobody declared. Fly gently.")),
    "lf.citizens.down": _s(
        ("control", "Touchdown. They are very quiet back there. Give them a moment. Then show them the way in.")),
    "lf.citizens.end": _s(
        ("control", "For as long as there have been people, everyone alive slept under the same sky."),
        ("control", "Not tonight. Well done, pilot. Well done.")),
    # Free play: the contracts.
    "lf.contract": _s(
        ("control", "Contract confirmed. The details are on your Frontier screen. Safe flight.")),
    "lf.contract.end": _s(
        ("control", "Contract closed and paid. Good work out there.")),
    "lf.rescue": _s(
        ("joss2", "Suit beacon, no voice. I know how that feels. Go and get them.")),
    "lf.tow": _s(
        ("eng", "You gave us a fright. The tug has you. Try to bring the next one back with the engines on the outside.")),
}


def lines(script_id: str) -> tuple[Line, ...]:
    return SCRIPTS[script_id]


def character(speaker_id: str) -> Character:
    return CHARACTERS[speaker_id]


# Contracts -------------------------------------------------------------------------------------------------------
#: Free play's repeatable work: (kind, name, text, credits, materials). ``{site}`` is the place's name.
CONTRACTS = (
    ("survey", "Survey: {site}", "The university wants fresh rock from {site}.", 700, 7),
    ("station", "Weather Station: {site}", "Set up a solar-wind monitor at {site}.", 800, 8),
    ("supplies", "Supply Drop: {site}", "A field team at {site} is short of air and coffee.", 750, 8),
    ("rescue", "Rescue: {site}", "A hopper is down near {site}. Find the pilot and bring them in.", 1200, 10),
    ("tour", "Tour: {site}", "Six visitors from Earth orbit want to see {site}, then sleep at the port.", 1100, 9),
)


def contract(kind: str, site_id: str, bearing: float, distance: float) -> Mission:
    """The mission a contract is. Its far spot (a rescue's walker) stands at ``bearing`` and ``distance`` from the
    pad: the spot id carries them (``@bearing,distance``)."""
    site = SITES[site_id]
    _, name, text, credits, materials = next(c for c in CONTRACTS if c[0] == kind)
    far = f"@{bearing:.0f},{distance:.0f}"
    near = f"@{bearing:.0f},60"
    steps: tuple[Step, ...]
    if kind == "survey":
        steps = (Step("land", f"Land at {site.name}", site_id),
                 Step("sample", "Take rock samples", site_id, amount=4),
                 Step("board", "Bring them aboard", site_id))
    elif kind == "station":
        steps = (Step("land", f"Land at {site.name}", site_id),
                 Step("work", "Set up the monitor", site_id, far, prop="seismometer", task="SET UP THE MONITOR"),
                 Step("board", "Return to the ship", site_id))
    elif kind == "supplies":
        steps = (Step("land", f"Land at {site.name}", site_id),
                 Step("work", "Unload the supplies", site_id, near, prop="crates", task="UNLOAD THE SUPPLIES"),
                 Step("board", "Return to the ship", site_id))
    elif kind == "rescue":
        steps = (Step("land", f"Land at {site.name}", site_id),
                 Step("work", "Reach the stranded pilot", site_id, far, task="SHARE YOUR AIR"),
                 Step("board", "Bring them aboard", site_id),
                 Step("land", "Fly them to Port Selene", BASE))
    else:
        steps = (Step("orbit", "Meet the ferry in Earth orbit", body="earth", amount=6),
                 Step("land", f"Land the visitors at {site.name}", site_id),
                 Step("land", "Bring them to Port Selene", BASE))
    return Mission(f"contract:{kind}:{site_id}:{bearing:.0f}:{distance:.0f}", name.format(site=site.name),
                   text.format(site=site.name), steps, credits, materials,
                   intro="lf.rescue" if kind == "rescue" else "lf.contract", outro="lf.contract.end")


def contract_from_id(mission_id: str) -> Mission:
    """KeyError or ValueError for an id that isn't one."""
    tag, kind, site_id, bearing, distance = mission_id.split(":")
    if tag != "contract" or kind not in {c[0] for c in CONTRACTS} or site_id not in SITES:
        raise KeyError(mission_id)
    return contract(kind, site_id, float(bearing), float(distance))


__all__ = ["BASE", "CHARACTERS", "CONTRACTS", "HERITAGE", "MISSIONS", "MODULES", "Mission", "Module", "SCRIPTS",
           "SITES", "SUITS", "Site", "Spot", "Step", "character", "contract", "contract_from_id", "lines"]
