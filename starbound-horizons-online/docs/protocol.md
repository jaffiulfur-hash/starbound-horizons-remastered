# Protocol

Version 1. A match only forms between identical builds (`BUILD` in `starbound_online/__init__.py`), so a change to the simulation needs no
compatibility code: it needs a new version number.

## Rates and sizes

| | |
|---|---|
| Simulation | 30 steps a second |
| Snapshots | 15 a second to each pilot |
| Inputs | 30 a second, each with the 4 before it, so four lost in a row cost nothing |
| Transient message | at most 1200 bytes (one datagram) |
| Reliable message | at most 48 KB |
| Session description | at most 12 KB |
| One pilot to a worker | at most 90 messages a second, then 40 faults and out |

Why 30 and 15: see the measurements in [trust-and-costs.md](trust-and-costs.md). At 10 snapshots a second the gaps grow past the interpolation delay;
30 doubles the traffic and the picture is interpolated anyway.

## Messages

A msgpack array: `[kind, generation, …]`. Everything is checked before use; anything malformed is dropped and counted against the sender.

| Lane | Kinds |
|---|---|
| Transient (unordered, no resends) | INPUT, SNAPSHOT, PING, PONG |
| Reliable (ordered) | HELLO, WELCOME, BEGIN, EVENTS, CHECKPOINT, PAUSE, RESUME, RESULT, BYE |

Peers use two WebRTC data channels, one for each lane. To a worker both go over one WebSocket.

- An input names its tick. The first one accepted for a tick stands. One more than 45 ticks ahead, or for a tick already played, is refused.
- Snapshots older than the newest seen, and anything from another generation, are thrown away.
- A pilot's own ship is predicted and corrected from snapshots; others are drawn 4 ticks late, between two snapshots.

## Tickets

Ed25519-signed, 90 seconds, for one audience: a **peer** ticket (other pilots check it) and a **worker** ticket. Each names the account, match, seat, role,
build, a digest of the roster and rules, and the generation. Peers receive neither account names nor any other credential.

## Losing people

| What | Then |
|---|---|
| The host is silent for 2 s | the match freezes, and guests report it |
| Most guests agree, or the backend sees it gone | the backend names another host and raises the generation; the old one's messages no longer count |
| A judged match | the worker holds at one tick and gives the new host its own checkpoint |
| A practice match | the new host's checkpoint is used only if the old host had announced its digest; otherwise the match ends without a result |
| A new host says nothing for 9 s | it is reported too |
| A pilot is gone | 60 s to come back. Their ship is idle meanwhile |
| Nothing works for 45 s | the match is closed. Nobody wins, loses or is paid |
| Ranked, a pilot is gone for good | they lose; the match goes on for the rest |

## Connections

Descriptions (with their candidates) pass through the backend, only between the host and its guests, and are never logged. In a relay-only match the client
gathers relay addresses only, checks the text before sending it, and checks again what it receives. Relay-only is used unless everyone came by the same
crew or lobby code **and** nobody asked for a relay. Relay credentials last an hour. If the relay can't be reached over UDP, the client tries TCP.
