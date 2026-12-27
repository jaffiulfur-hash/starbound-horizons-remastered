"""The migrations make exactly the tables the code expects, and can be taken back."""

from __future__ import annotations

import asyncio
import uuid

import asyncpg
from alembic import command

from starbound_online.backend.migrate import alembic_config

from conftest import SERVER


def test_up_matches_the_models_and_down_leaves_nothing(database):
    plain = SERVER.replace("+asyncpg", "")
    name = f"sho_mig_{uuid.uuid4().hex[:8]}"

    async def server(sql: str) -> None:
        c = await asyncpg.connect(plain)
        await c.execute(sql)
        await c.close()

    async def tables() -> int:
        c = await asyncpg.connect(plain.rsplit("/", 1)[0] + "/" + name)
        try:
            return await c.fetchval("select count(*) from pg_tables where schemaname = 'public' and tablename <> 'alembic_version'")
        finally:
            await c.close()

    asyncio.run(server(f'create database "{name}"'))
    try:
        config = alembic_config(SERVER.rsplit("/", 1)[0] + "/" + name)
        command.upgrade(config, "head")
        full = asyncio.run(tables())
        command.check(config)  # raises if the models and the tables differ
        command.downgrade(config, "base")
        assert full > 20 and asyncio.run(tables()) == 0
        command.upgrade(config, "head")
        assert asyncio.run(tables()) == full
    finally:
        asyncio.run(server(f'drop database "{name}" with (force)'))
