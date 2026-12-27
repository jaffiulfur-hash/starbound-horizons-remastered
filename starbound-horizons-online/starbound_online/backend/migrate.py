"""Bringing a database up to date, and filling in the catalogue it refers to."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from ..content import HULLS, MATERIALS, MODULES
from . import db


def alembic_config(url: str) -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
    config.attributes["url"] = url
    return config


def upgrade(url: str, revision: str = "head") -> None:
    """Runs its own event loop: call it before starting one."""
    command.upgrade(alembic_config(url), revision)


async def seed() -> None:
    """The item catalogue, and a first season if there is none. Safe to repeat."""
    rows = ([{"key": k, "kind": "module", "slot": m.slot, "name": m.name} for k, m in MODULES.items()]
            + [{"key": k, "kind": "hull", "slot": None, "name": h.name} for k, h in HULLS.items()]
            + [{"key": k, "kind": "material", "slot": None, "name": n} for k, n in MATERIALS.items()])
    async with db.tx() as s:
        add = insert(db.ItemDefinition).values(rows)
        await s.execute(add.on_conflict_do_update(index_elements=["key"], set_={"kind": add.excluded.kind, "slot": add.excluded.slot,
                                                                                "name": add.excluded.name}))
        if not await s.scalar(select(func.count()).select_from(db.Season)):
            start = db.now()
            s.add(db.Season(name="Season 1", starts_at=start, ends_at=start + timedelta(days=90)))
