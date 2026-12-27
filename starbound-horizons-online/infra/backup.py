"""Back the database up, check a backup, or put one back. Works with pg_dump on this machine, or the one in the Compose database.

    python infra/backup.py backup  backups/today.dump
    python infra/backup.py check   backups/today.dump           restore into a scratch database, count, and drop it
    python infra/backup.py restore backups/today.dump --into sho_restored

``restore`` never writes over a database that exists: it makes a new one, and you point SHO_DATABASE_URL at it once you are
satisfied (docs/operations.md). Uses PGHOST, PGUSER, PGPASSWORD and so on; or --compose FILE for the database in Compose.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

COUNTED = ("accounts", "characters", "items", "matches", "reward_ledger", "season_entries")


class Database:
    def __init__(self, compose: str | None, name: str, user: str) -> None:
        self.prefix = ["docker", "compose", "-f", compose, "exec", "-T", "postgres"] if compose else []
        self.name, self.user = name, user

    def run(self, *command: str, feed: Path | None = None, into: Path | None = None) -> bytes:
        source = feed.open("rb") if feed else subprocess.DEVNULL
        target = into.open("wb") if into else subprocess.PIPE
        try:
            done = subprocess.run([*self.prefix, *command], stdin=source, stdout=target, stderr=subprocess.PIPE)
        finally:
            for f in (source, target):
                if not isinstance(f, int):
                    f.close()
        if done.returncode:
            sys.exit(f"{command[0]} failed: {done.stderr.decode(errors='replace').strip()}")
        return done.stdout or b""

    def sql(self, text: str, database: str | None = None) -> str:
        return self.run("psql", "-U", self.user, "-d", database or self.name, "-v", "ON_ERROR_STOP=1", "-Atc", text).decode().strip()

    def backup(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        self.run("pg_dump", "-U", self.user, "-d", self.name, "--format=custom", "--no-owner", into=part)
        if os.name == "posix":
            part.chmod(0o600)
        part.replace(path)
        Path(f"{path}.sha256").write_text(f"{digest(path)}  {path.name}\n", encoding="utf-8")
        print(f"backed up {self.name} to {path} ({path.stat().st_size / 1e6:.1f} MB)")

    def restore(self, path: Path, into: str) -> None:
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", into):
            sys.exit("the new database's name may only have small letters, digits and _")
        note = Path(f"{path}.sha256")
        if note.exists() and note.read_text(encoding="utf-8").split()[0] != digest(path):
            sys.exit(f"{path} isn't what was backed up: its checksum differs")
        if self.sql(f"select 1 from pg_database where datname = '{into}'"):
            sys.exit(f"{into} exists already; choose another name")
        self.sql(f'create database "{into}"')
        self.run("pg_restore", "-U", self.user, "-d", into, "--no-owner", "--exit-on-error", "--single-transaction", feed=path)
        self.count(into)

    def count(self, database: str) -> None:
        print(f"{database}: schema {self.sql('select version_num from alembic_version', database)}, "
              + ", ".join(f"{t} {self.sql(f'select count(*) from {t}', database)}" for t in COUNTED))


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("backup", "check", "restore"))
    p.add_argument("file", type=Path)
    p.add_argument("--into", help="restore: the new database's name")
    p.add_argument("--database", default=os.environ.get("PGDATABASE", "sho"))
    p.add_argument("--user", default=os.environ.get("PGUSER", "sho"))
    p.add_argument("--compose", help="use the database of this Compose file")
    a = p.parse_args()
    db = Database(a.compose, a.database, a.user)
    if a.what == "backup":
        db.backup(a.file)
        db.count(a.database)
    elif a.what == "restore":
        if not a.into:
            p.error("restore needs --into NEW_NAME")
        db.restore(a.file, a.into)
    else:
        scratch = f"sho_check_{os.getpid()}"
        try:
            db.restore(a.file, scratch)
        finally:
            db.sql(f'drop database if exists "{scratch}"')
        print("the backup restores")


if __name__ == "__main__":
    main()
