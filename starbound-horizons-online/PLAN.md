# Plan and record

## Milestones

| | What | State |
|---|---|---|
| 01 | Clean start, two desktop clients, accounts, Iceland, a crew, a real peer session, a rescue, home again | done |
| 02 | Trusted verification, one receipt, items, cloud sync, career; the same pilot on a second device | done |
| 03 | Country matchmaking, strict queues, consent, lobbies, casual heist, relays, a new host, rejoining | done |
| 04 | Ranked on dedicated workers, placements, seasons, friends, boards | done |
| 05 | Standalone builds, Compose, health, logs, metrics, CI, backup, guides, rollback | done, except what is listed as untested below |

## Tests

Everything here ran on simulated or local networks: loopback, or network namespaces with the Linux kernel's own NAT. **Nothing has been tested over a
real internet connection between different homes.**

| Suite | How | Linux | Windows (GitHub's Windows Server 2022) |
|---|---|---|---|
| Rules, protocol, netplay with delay, jitter and loss | unit | pass | pass |
| Accounts, items, saves, queues, settlement, boards, seasons | against PostgreSQL | pass | pass |
| Migrations up, equal to the models, down, up | against PostgreSQL | pass | pass |
| WebRTC: direct; forced relay with no address given away | real aiortc, real coturn | pass | direct passes; coturn doesn't run there |
| Two pilots behind symmetric NAT; UDP blocked | network namespaces, iptables, coturn | pass | not possible there |
| Desktop: tutorials, keys, windows of five shapes, offline | real client, no screen | pass | pass |
| **01** two desktop clients through their own buttons | separate processes | pass | pass |
| **02** verified rescue, backend killed and restarted mid-flight, one receipt, crafted and fitted, second device | separate processes | pass | pass |
| **03** four strangers through a relay, host process killed, recovery, receipts, no secrets in the logs | separate processes | pass | needs coturn |
| **04** ranked result on the boards; a practice match leaves them as they were | separate processes | pass | pass |
| Four desktop clients from a fresh clone, by the README's own steps, with Docker | `dev.sh setup`, `services`, `clients --auto -n 4` | pass | not tried |
| The service in containers: a relayed match, backup, check, restore | Compose | pass | not tried |
| Standalone build: opens, WebRTC, a tutorial flown | the packed program | pass | pass |

The first CI run failed four end-to-end tests on Linux and three on Windows: the tests made more than ten accounts an hour from one address, and the
sign-up limit refused them. The local stack now runs without rate limits (they have tests of their own), and the run after that passed everywhere.

Found by these tests and fixed: a missing foreign key (Alembic had skipped it silently); a client that never tried TCP when UDP was blocked; Settings before
signing in threw you out again. Load and frame times: [docs/trust-and-costs.md](docs/trust-and-costs.md).

## Not tested, or not there

- Real internet connections between homes, and real distances.
- Windows 11 itself with a person at the keyboard, a real graphics card and real sound. The Windows runs above have no screen.
- Whether it is *fun*, and whether the numbers are balanced: only scripts have flown it.
- The files in `infra/deploy/` on real machines, with real certificates and mail.
- More than 40 matches on one worker, and more than one backend process (not supported: docs/architecture.md).
- Matches longer than a few minutes between real clients; full-length ones only ran in the simulation.
- The programs aren't signed, so Windows warns about them. There is no self-update.
- Deleting an account is an operator's job in the database; there is no button for it.
- One list of relays for everyone, not the nearest first.
- Collusion, and the other limits in docs/trust-and-costs.md.

## Next

1. An internet test: a small server, two homes, measured ping, loss and frame times.
2. A person playing each mode, and tuning after that.
3. Account deletion from the game.
4. The nearest relay first.
