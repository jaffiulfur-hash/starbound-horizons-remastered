# Starbound Horizons Online

A multiplayer top-down space game for Windows 11 and Linux. Fly out from a shared station, pull salvage out of wrecks, and decide each time:
leave now with what you have, or stay through a worse storm for more. It is a game of its own: it doesn't need the original Starbound Horizons, its
saves or its assets, and shares nothing with it but this repository.

| Mode | | Who runs the match | Rewards |
|---|---|---|---|
| **Blackout Run** | co-op, 1–4 pilots; find and tow research pods through storms | one pilot's machine; a match server checks it | when checked |
| **Signal Heist** | casual, 2 v 2; steal the core, first to three | the same | when checked |
| **Signal Heist, 1 v 1** and private heists | practice | one pilot's machine | never |
| **Ranked Signal Heist** | 2 v 2, equal equipment, rating and seasons | a match server | always |

There is **no public server**. You run one: on your own machine to try it (below), or on real machines ([docs/deploying-a-country.md](docs/deploying-a-country.md)).

## Play it on your own machine

You need Python 3.12 or newer and Docker (Docker Desktop on Windows). From this folder:

| | Windows (PowerShell) | Linux (Bash) |
|---|---|---|
| once | `.\scripts\dev.ps1 setup` | `scripts/dev.sh setup` |
| start the service, and leave it running | `.\scripts\dev.ps1 services` | `scripts/dev.sh services` |
| in a second terminal: two game windows | `.\scripts\dev.ps1 clients` | `scripts/dev.sh clients` |
| or watch two play by themselves | `.\scripts\dev.ps1 clients --auto` | `scripts/dev.sh clients --auto` |

In each window: *Create account* with any address (nothing is really sent), read the code at http://127.0.0.1:8025, name a pilot, choose Iceland under
*Network*. Under *Crew*, one makes a crew and the other joins with its code. The leader picks a contract at the *Station*.

If PowerShell refuses to run the script: `powershell -ExecutionPolicy Bypass -File scripts\dev.ps1 setup`.
In VS Code, open this folder; the launch menu has *Services*, *Game* and *Two clients*.
Without Docker, on Linux with PostgreSQL and coturn installed: `.venv/bin/python -m devtools.stack`. Mail is then at http://127.0.0.1:8625.

To fill seats while you try a mode alone, start scripted pilots:

```bash
python -m starbound_online.client.headless --email bot1@test.example --password "a long password" --register --mail http://127.0.0.1:8025 --profile bot1 --preset heist
```

## Controls

| | |
|---|---|
| W A S D | thrust (there is no friction: you drift) |
| Left Shift | brake |
| Mouse, left button | aim, fire (watch the heat) |
| Right button | your utility module: repair beam, dash or shockwave |
| F (hold) | scan a wreck |
| E | tow or let go; restart a downed teammate; pass the core; hold at the gate to leave |
| F3 | connection details |
| Esc | menu |

All can be changed under *Settings*. There are also high-contrast colours, effect levels, and switches for shaking and flashes.

## More

- [PLAN.md](PLAN.md): what is done, what was tested and how, and what is not
- [docs/architecture.md](docs/architecture.md): the parts, and who owns which state
- [docs/protocol.md](docs/protocol.md): messages, rates, limits, recovery
- [docs/trust-and-costs.md](docs/trust-and-costs.md): what is checked, what can't be, and what it costs to run
- [docs/operations.md](docs/operations.md): settings, health, logs, backup and restore, versions and rollback
- [docs/deploying-a-country.md](docs/deploying-a-country.md)
- [CREDITS.md](CREDITS.md), [CHANGELOG.md](CHANGELOG.md)
