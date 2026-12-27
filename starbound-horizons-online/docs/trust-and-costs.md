# Trust, and what it costs

## What decides rewards

Every pilot sends their inputs twice: to the host, which runs the live match, and straight to the worker, signed in with a ticket of their own. The worker runs
the same seed and rules. A tick waits at most half a second for inputs; after that a missing one counts as the last one again for 8 ticks, and then as hands off.
Every 45 ticks the worker's own state goes to the host, which corrects itself if it differs. **Only the worker's result is paid.** What the host, or a majority
of players, says about the result is not read. Without a free worker the match is labelled practice before anyone accepts, and pays nothing.

Ranked matches only exist on a worker. If none is free, the ticket stays in the queue and says so.

## What this doesn't stop

- **Collusion.** Friends who queue apart and happen to meet can hand each other wins. Matchmaking picks the opponents, which makes that slow, not impossible.
- **Aim and reaction help.** An allowed input is allowed whoever made it. Only impossible inputs are refused.
- **Seeing too much.** A peer host's machine has the whole match in memory, hidden carriers included. In ranked, hidden ships aren't sent at all.
- **A host slowing others down.** It can delay the live match, and its guests' inputs still reach the worker in time. It gains nothing it can keep, but it can
  spoil a match.
- **Several accounts.** One mailbox, one account; nothing more.
- **A country is a preference**, never proof of where someone is.
- The backend's operator can do anything. Admin actions are audited.

## Measured

`python -m devtools.load`, one worker process, four scripted pilots a room, all on one 4-core cloud machine over loopback. A simulated network: it measures
computing, not internet lines.

| Rooms | Kind | One core used | A tick | Loop late (99 %) | To each pilot | From each pilot |
|---|---|---|---|---|---|---|
| 1 | ranked | 4 % | 0.12 ms | 1.8 ms | 12 kbit/s | 6 kbit/s |
| 10 | ranked | 14 % | 0.06 ms | 2.1 ms | 12 | 6 |
| 25 | ranked | 29 % | 0.07 ms | 4.3 ms | 12 | 6 |
| 40 | ranked | 42 % | 0.06 ms | 6.5 ms | 12 | 6 |
| 10 | judged | 18 % | 0.23 ms | 2.8 ms | 12 | 6 |
| 25 | judged | 35 % | 0.21 ms | 5.0 ms | 12 | 6 |

Those pilots flew in simple patterns. A real ranked match has more in sight: 36 s of one used 97 KB in and 358 KB out at the worker, about 20 kbit/s for each
pilot. Payload only: packet headers add roughly as much again. The largest snapshot was under 1200 bytes in every test, which is enforced.

| Snapshots a second | To each pilot | Gap between two (99 %) |
|---|---|---|
| 10 | 8 kbit/s | 102 ms |
| **15** | **12 kbit/s** | **69 ms** |
| 30 | 24 kbit/s | 51 ms |

The interpolation delay is 133 ms: at 15 a second it covers a lost snapshot, at 10 it doesn't.

The default of 40 matches for each worker leaves half a core spare. Run one worker process for each core. A relayed match also passes through coturn: for four
pilots roughly 100–250 kbit/s.

The game itself: a storm costs 6 ms a frame at 1280×720 and 11 ms at 1920×1080 on that machine's processor (no graphics card is used).
