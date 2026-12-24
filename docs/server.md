# Dedicated multiplayer server

`starbound_server` is a separate Python 3 program that hosts a **shared galaxy**. Everyone on a server
flies in the same universe, built from the server's seed. Pilots see each other's ships live, chat, fly
and mine together, and form fleets. Each pilot's ship, cargo and credits are still simulated by their
own game. The server keeps accounts and stores each pilot's progress.

It uses only the standard library (asyncio, sqlite3, hashlib, ssl), so it does not need pygame or
ModernGL. The only part of the game it imports is the wire protocol in
`starbound_remastered/net/protocol.py`.

## Running it

From the project folder (Python 3.10 or newer):

```sh
python -m starbound_server                     # listen on every interface, port 47610
python -m starbound_server --name "Ore Haulers" --motd "Belt 4 is rich today" --max-players 16
python -m starbound_server --host 127.0.0.1    # only this PC
```

After `pip install .` the same program is also available as `starbound-server`. Stop it with Ctrl+C or
SIGTERM. Pilots who are online get a `shutdown` message before their connection closes.

| Option | Default | Meaning |
| --- | --- | --- |
| `--host` | `0.0.0.0` | Address to listen on. |
| `--port` | `47610` | TCP port. |
| `--data-dir` | `~/.local/share/starbound-server` | Folder for accounts, settings and logs. |
| `--seed` | random | Galaxy seed. It only takes effect on the first run, then it is fixed (see below). |
| `--galaxy` | `0` | The galaxy new pilots start in. |
| `--name`, `--motd` | | Server name and message of the day, both shown on joining. |
| `--max-players` | `32` | How many pilots can be online at once. |
| `--tls-cert`, `--tls-key` | | PEM certificate and key. When given, the server speaks TLS. |
| `--log-level` | `INFO` | `DEBUG` also logs local, fleet and whisper chat. |

**Where to run it:**

* **This PC:** start the server, then in the game's Multiplayer menu connect to `127.0.0.1`.
* **LAN:** start it on any machine in the network, and players connect to that machine's LAN address
  (for example `192.168.1.20`). You may need to allow TCP port 47610 in that machine's firewall, for
  example `sudo ufw allow 47610/tcp`.
* **Home server over the internet:** forward TCP port 47610 on the router to the server machine. Use
  TLS (see below).
* **VPS:** open TCP 47610 in the provider's firewall and in the host's firewall, and use TLS. To keep
  the server running after logout, a systemd unit works well:

  ```ini
  [Service]
  ExecStart=/usr/bin/python3 -m starbound_server --tls-cert /etc/starbound/cert.pem --tls-key /etc/starbound/key.pem
  WorkingDirectory=/opt/starbound-horizons-remastered
  User=starbound
  Restart=on-failure
  ```

## TLS

Without TLS, names, passwords, chat and saves cross the network as plain text. That is acceptable on
your own PC, on a LAN you trust, or through a VPN such as WireGuard or Tailscale. Anywhere else, turn
TLS on. The server logs a warning when TLS is off and it listens beyond loopback.

A self-signed certificate is enough for a private server:

```sh
# Put the address players will type into subjectAltName: an IP, a DNS name, or both.
openssl req -x509 -newkey rsa:3072 -nodes -days 825 -subj "/CN=my-server" \
    -addext "subjectAltName=IP:203.0.113.10,DNS:play.example.org" \
    -keyout key.pem -out cert.pem
python -m starbound_server --tls-cert cert.pem --tls-key key.pem
```

The game checks that the certificate names the address you connect to, so the `subjectAltName` must
include it. Otherwise players see "the server's certificate is not trusted".

Give players `cert.pem`, **never `key.pem`**, so their game can trust the server. Each player saves it
somewhere and adds its path to the `network` section of the game's `settings.json`, then sets
**Encryption: TLS** in the Multiplayer screen:

```json
"network": {"server": "203.0.113.10", "pilot": "Vega", "tls": "on", "ca_file": "/home/me/cert.pem"}
```

The game's settings file is in `~/.local/share/starbound-horizons-remastered/`. If the server has a
domain name, a Let's Encrypt certificate also works: use `fullchain.pem` and `privkey.pem`. The server
accepts TLS 1.2 or newer.

## The data folder

| File | What it holds |
| --- | --- |
| `server.json` | Seed, starting galaxy, name, motd, max players, creation date. |
| `accounts.sqlite3` (and `-wal`, `-shm`) | Pilots: name, password hash, last login, saved game. |
| `logs/server.log` | Rotating log (5 × 5 MiB): joins, leaves, failed sign-ins, `all` chat. |

**The seed is fixed when the folder is created.** Every saved game belongs to that universe, so the
server refuses to start if `--seed` names a different one. To start a different galaxy, use another
`--data-dir`. Name, motd and max players follow the latest command line.

**Backups:** copy the whole folder while the server is stopped. While it runs, use
`sqlite3 accounts.sqlite3 ".backup backup.sqlite3"` instead, because a plain copy of a database in WAL
mode can miss recent writes.

## How it works

Messages are lines of JSON, one object per line. The whole protocol, with its limits and error codes,
is documented in the docstring of `starbound_remastered/net/protocol.py`. In short:

1. `hello`: the protocol version is checked, and the server sends back its name, motd, seed and galaxy.
2. `register` or `login`, answered by `welcome` with the pilot's id, the stored save (or `null`) and who
   is online.
3. In play:
   * Each client sends its ship `state` 10 times a second. Since protocol 2 (the Lunar Frontier update)
     positions are exact anywhere in the real-scale galaxy: `cx, cy` is the galactic cell (2^40 m on a
     side) and `x, y` the offset in it, in metres. Servers and clients must be upgraded together: a
     protocol 1 client is refused at `hello` with a message saying which version the server speaks.
   * The server sends each pilot a `states` list 10 times a second. It holds the ships in the same galaxy
     within 2 sectors (Chebyshev distance).
   * `joined` and `left` are announced to everyone on the server.
   * Chat channels:
     * `all`: the whole server.
     * `local`: pilots within 1,000,000 km (`LOCAL_CHAT_RANGE`).
     * `fleet`: your fleet.
     * `whisper`: one pilot.

     The server sets the sender and echoes the line back to the sender.
   * Fleets:
     * Up to 8 pilots.
     * The leader, or a pilot who is not in a fleet, invites. An invitation is valid for 60 s.
     * When the leader leaves, the next member leads.
     * A fleet reduced to one pilot dissolves.
   * `save` stores the pilot's snapshot (at most 2 MiB, and it must belong to this server's seed). The
     server answers `saved`.
   * Each `ping` gets a `pong`. A client that is silent for 30 s is dropped.

**Signing in from a second game:** if a pilot signs in while already online, the old session is closed
with `duplicate_login` and the new one is let in. This way, a pilot whose game crashed or lost its
connection can get straight back in. The alternative, refusing the new sign-in, would lock them out
until the idle timeout.

## Security notes

* **Passwords** are stored as salted scrypt hashes (n = 2¹⁴, r = 8, p = 1, 32-byte random salt). If the
  Python build has no scrypt, PBKDF2-SHA256 with 600,000 iterations is used instead. Hashes are compared
  in constant time and computed off the event loop. An unknown name is checked against a dummy hash, so
  it takes as long to refuse as a wrong password does.
* **Failed sign-ins:**
  * Counted per name (5) and per address (20).
  * Past the limit, that name or address is locked for 30 s, doubling with each further failure up to
    15 min.
  * A successful sign-in clears the count.
  * Each address may register at most 10 new pilots an hour.
* **Rate limits:**
  * `state` messages beyond 30 a second are dropped.
  * Chat allows a burst of 5, then one message every 2 s, and answers `rate_limited` beyond that.
* **Limits:**
  * Lines are at most 4 MiB, and a longer one closes the connection.
  * The server accepts at most `max_players × 2 + 16` open connections.
  * A client that stops reading is dropped once 8 MiB of output has piled up for it.
* **Trust:** the server trusts each game with its own ship, cargo and credits. It checks that states and
  saves are well formed, but it does not re-simulate them. Only invite people you trust to a private
  server.
