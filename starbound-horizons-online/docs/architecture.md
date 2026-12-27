# How it fits together

```
 desktop client ──HTTPS + WebSocket──▶ backend ──▶ PostgreSQL
   │   ▲                                 ▲
   │   └──WebRTC (host ⇄ guests)         │ WebSocket (orders, results)
   │         direct or through coturn    │
   └──────────WebSocket (inputs)──────▶ match worker (one or more in each region)
```

| Folder | What | May use |
|---|---|---|
| `simulation/` | the rules of the game: fixed 30 steps a second, seeded, no clock, screen or network | nothing else here |
| `protocol/` | framing, limits, snapshots, signed tickets | simulation |
| `netplay/` | the match host's logic, and a player's prediction and interpolation; no sockets | simulation, protocol |
| `client/` | the desktop game. The network has a thread of its own; drawing never waits for it | the above |
| `worker/` | match rooms: *judge* (checks a peer match) and *authority* (runs a ranked one) | simulation, protocol, netplay |
| `backend/` | accounts, items, parties, matchmaking, signaling, settlement, boards | protocol, simulation (presets) |
| `devtools/`, `infra/`, `packaging/`, `scripts/` | local stack, launchers, load measurement; containers and deployment; standalone builds | |

A test (`no_clock_display_or_network_in_the_simulation`) keeps the first row true.

## Who owns what

| State | Owner | Everyone else |
|---|---|---|
| Accounts, items, currency, XP, rating | the database, changed only by the backend | read it |
| What was earned in a match | the worker's simulation; written once by the backend | the host's word is never used |
| A live peer match | the host of the current generation, corrected by the judge | predict and interpolate |
| A ranked match | the worker | predict and interpolate |
| Who hosts, and the generation number | the backend | |
| Preferences, tutorials, saved fittings | the cloud save, with a revision number | a stale write is refused with the newer save |
| Graphics, keys, sound, server address | this device (`settings.json`) | |
| The way back into the account | the system's credential store, or memory only if there is none | |

## One backend process

Matchmaking, parties' live links and signaling are in one process with the database behind it. The database's own constraints keep one ticket and
one active match for each account, and advisory locks keep matchmaking and seasons single-file, so a second process can't corrupt anything; but it would
not see the first one's live connections. Going past one process needs a shared channel (that is when Redis would earn its place). Workers scale freely.

A restarted backend picks matches up again: players and workers reconnect by themselves, and a worker keeps results in its outbox until they are taken.

## Settling a match

The worker sends a signed-in result. In one transaction the backend locks the match, checks that it is waiting and that the digest is the one first seen,
and for every pilot writes ledger rows under a unique key (`match, pilot, kind`), balances, stacks, XP, unlocks, career, season entry and rating. The same
result again finds the match settled and changes nothing; a different one is refused and logged. A receipt can be asked for at any time.

## Numbers with a definition

- **Completion rate**: runs a pilot came home from ÷ runs begun. **Win rate**: wins ÷ finished matches, draws in the denominator. With no games both are
  empty (shown as –), not 0 %.
- **Ranked order**: rating, then wins, then who got there first (then account number, so that ties never flicker). Pilots without five placement games aren't listed.
- **Season**: the one a match *began* in. A new season starts halfway between the last rating and 1200.
- Invalidated matches count nowhere; `starbound-online-admin recalculate` works a season out again from the matches, and is written in the audit log.
