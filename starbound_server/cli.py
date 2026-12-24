"""Command line: ``python -m starbound_server`` / ``starbound-server``."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import random
import signal
import time
from pathlib import Path

from starbound_remastered.net import protocol

from starbound_server import __version__
from starbound_server.config import ServerConfig
from starbound_server.server import GameServer

log = logging.getLogger("starbound_server")
SETTINGS_FILE = "server.json"


def default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    return (Path(base) if base else Path.home() / ".local" / "share") / "starbound-server"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="starbound-server",
                                     description="Dedicated multiplayer server for Starbound Horizons Remastered.")
    parser.add_argument("--host", default="0.0.0.0", help="address to listen on (default: all interfaces)")
    parser.add_argument("--port", type=int, default=protocol.DEFAULT_PORT,
                        help=f"TCP port (default {protocol.DEFAULT_PORT})")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir(),
                        help="accounts database, settings and logs (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=None,
                        help="galaxy seed; only on first run (it is stored in the data dir), random if left out")
    parser.add_argument("--galaxy", type=int, default=None, help="galaxy new pilots start in (default 0)")
    parser.add_argument("--name", default=None, help="server name shown to players")
    parser.add_argument("--motd", default=None, help="message of the day shown on joining")
    parser.add_argument("--max-players", type=int, default=None, help="pilots online at once (default 32)")
    parser.add_argument("--tls-cert", type=Path, default=None, help="PEM certificate: speak TLS")
    parser.add_argument("--tls-key", type=Path, default=None, help="PEM private key for --tls-cert")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--version", action="version", version=f"starbound-server {__version__}")
    return parser.parse_args(argv)


def load_settings(args: argparse.Namespace) -> ServerConfig:
    """Merge the command line with ``server.json`` in the data dir and write it back. The seed is fixed on
    first run, so the universe (and every pilot's save) stays valid; other settings follow the command line."""
    data_dir: Path = args.data_dir.expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / SETTINGS_FILE
    stored: dict = {}
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
    if "seed" in stored and args.seed is not None and args.seed != stored["seed"]:
        raise SystemExit(f"{data_dir} already holds the universe of seed {stored['seed']}; "
                         f"use another --data-dir for a new galaxy")
    seed = stored.get("seed", args.seed if args.seed is not None else random.SystemRandom().getrandbits(31))
    settings = {
        "seed": int(seed),
        "galaxy": args.galaxy if args.galaxy is not None else int(stored.get("galaxy", 0)),
        "name": args.name or stored.get("name", "Starbound server"),
        "motd": args.motd if args.motd is not None else stored.get("motd", "Fly safe, pilot."),
        "max_players": args.max_players or int(stored.get("max_players", 32)),
        "created": stored.get("created", time.strftime("%Y-%m-%dT%H:%M:%S")),
    }
    if args.tls_key is not None and args.tls_cert is None:
        raise SystemExit("--tls-key needs --tls-cert")
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return ServerConfig(data_dir=data_dir, seed=settings["seed"], galaxy=settings["galaxy"], host=args.host,
                        port=args.port, name=settings["name"], motd=settings["motd"],
                        max_players=max(1, settings["max_players"]), tls_cert=args.tls_cert, tls_key=args.tls_key)


def setup_logging(level: str, data_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s")
    root = logging.getLogger("starbound_server")
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    logs = data_dir / "logs"
    logs.mkdir(exist_ok=True)
    file = logging.handlers.RotatingFileHandler(logs / "server.log", maxBytes=5 * 1024 * 1024, backupCount=5,
                                                encoding="utf-8")
    file.setFormatter(fmt)
    root.addHandler(file)


def _loopback(host: str) -> bool:
    return host in ("localhost", "::1") or host.startswith("127.")


async def run(cfg: ServerConfig) -> None:
    server = GameServer(cfg)
    port = await server.start()
    log.info("Starbound server %r listening on %s:%d (seed %d, galaxy %d, TLS %s, max %d pilots, %d accounts, "
             "data %s)", cfg.name, cfg.host, port, cfg.seed, cfg.galaxy, "on" if cfg.tls else "off",
             cfg.max_players, server.store.count(), cfg.data_dir)
    if not cfg.tls and not _loopback(cfg.host):
        log.warning("TLS is off: passwords travel unencrypted; use TLS or a VPN/LAN")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):   # Windows: Ctrl+C raises KeyboardInterrupt instead
            pass
    try:
        await stop.wait()
    finally:
        log.info("shutting down")
        await server.stop()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_settings(args)
    setup_logging(args.log_level, cfg.data_dir)
    try:
        asyncio.run(run(cfg))
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        log.error("can't start: %s", exc)
        return 1
    return 0
