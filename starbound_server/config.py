"""Server settings (command line plus the values tests shorten)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from starbound_remastered.net import protocol

from starbound_server.accounts import HashParams


@dataclass
class ServerConfig:
    data_dir: Path
    seed: int
    galaxy: int = 0
    host: str = "0.0.0.0"
    port: int = protocol.DEFAULT_PORT
    name: str = "Starbound server"
    motd: str = "Fly safe, pilot."
    max_players: int = 32
    tls_cert: Path | None = None
    tls_key: Path | None = None

    # Limits. The defaults are the protocol's; tests shorten them.
    max_line: int = protocol.MAX_LINE
    idle_timeout: float = protocol.IDLE_TIMEOUT
    state_hz: float = protocol.STATE_HZ
    state_rate: float = 30.0          # state messages a second a client may send (extras are dropped)
    chat_burst: int = 5               # chat messages at once ...
    chat_rate: float = 0.5            # ... refilled at this many a second
    invite_seconds: float = 60.0
    max_write_buffer: int = 8 * 1024 * 1024   # a client this far behind is dropped
    hash_params: HashParams = field(default_factory=HashParams)

    # Failed-login throttling: after ``*_limit`` failures, a lock of ``throttle_base`` s that doubles with
    # every further failure, up to ``throttle_cap``.
    name_fail_limit: int = 5
    ip_fail_limit: int = 20
    throttle_base: float = 30.0
    throttle_cap: float = 900.0
    registrations_per_hour: int = 10  # new accounts per address

    @property
    def tls(self) -> bool:
        return self.tls_cert is not None

    @property
    def max_connections(self) -> int:
        """Open sockets, signed in or not."""
        return self.max_players * 2 + 16

    @property
    def db_path(self) -> Path:
        return self.data_dir / "accounts.sqlite3"
