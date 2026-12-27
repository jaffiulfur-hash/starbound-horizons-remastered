"""The database: every table, and how to open a session. Changes go through a migration (migrations/versions)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (BigInteger, CheckConstraint, DateTime, Float, ForeignKey, Index, MetaData, String,
                        UniqueConstraint, func, text)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from ..content import STACK_LIMIT


def now() -> datetime:
    return datetime.now(UTC)


Id = Mapped[uuid.UUID]
When = Mapped[datetime]
MaybeWhen = Mapped[datetime | None]


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention={"ix": "ix_%(table_name)s_%(column_0_N_name)s", "uq": "uq_%(table_name)s_%(column_0_N_name)s",
                                           "ck": "ck_%(table_name)s_%(constraint_name)s", "pk": "pk_%(table_name)s",
                                           "fk": "fk_%(table_name)s_%(column_0_name)s"})
    type_annotation_map = {uuid.UUID: UUID(as_uuid=True), datetime: DateTime(timezone=True), dict[str, Any]: JSONB, list[Any]: JSONB}


def key() -> Any:
    return mapped_column(primary_key=True, default=uuid.uuid4)


def to(column: str, *, cascade: bool = True, **kw: Any) -> Any:
    return mapped_column(ForeignKey(column, ondelete="CASCADE" if cascade else "RESTRICT"), **kw)


# --- accounts ---
class Account(Base):
    __tablename__ = "accounts"
    id: Id = key()
    email: Mapped[str] = mapped_column(String(254), unique=True)  # lower case
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16), default="player")
    verified_at: MaybeWhen
    disabled_at: MaybeWhen
    created_at: When = mapped_column(default=now)
    visibility: Mapped[str] = mapped_column(String(8), default="public")  # public, friends, private
    connection: Mapped[str] = mapped_column(String(8), default="auto")  # auto, relay
    country: Mapped[str] = mapped_column(String(2), default="IS")  # the preferred pool; says nothing about where they live
    strict: Mapped[bool] = mapped_column(default=False)
    __table_args__ = (CheckConstraint("visibility in ('public','friends','private')", name="visibility"),
                      CheckConstraint("connection in ('auto','relay')", name="connection"),
                      CheckConstraint("role in ('player','admin')", name="role"))


class MailCode(Base):
    __tablename__ = "mail_codes"
    id: Id = key()
    account_id: Id = to("accounts.id", index=True)
    purpose: Mapped[str] = mapped_column(String(8))  # verify, reset, recover
    code_hash: Mapped[str] = mapped_column(String(64))
    expires_at: MaybeWhen
    used_at: MaybeWhen
    created_at: When = mapped_column(default=now)


class AuthSession(Base):
    __tablename__ = "auth_sessions"
    id: Id = key()
    account_id: Id = to("accounts.id", index=True)
    refresh_hash: Mapped[str] = mapped_column(String(64))
    previous_hash: Mapped[str | None] = mapped_column(String(64))
    rotated_at: When = mapped_column(default=now)
    device: Mapped[str] = mapped_column(String(64), default="")
    created_at: When = mapped_column(default=now)
    expires_at: When
    revoked_at: MaybeWhen


# --- pilots and what they own ---
class Character(Base):
    __tablename__ = "characters"
    id: Id = key()
    account_id: Id = to("accounts.id", index=True)
    callsign: Mapped[str] = mapped_column(String(16))
    level: Mapped[int] = mapped_column(default=1)
    xp: Mapped[int] = mapped_column(default=0)
    skills: Mapped[list[Any]] = mapped_column(default=list)
    paint: Mapped[str] = mapped_column(String(16), default="dusk")
    ship_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("ships.id", ondelete="SET NULL", use_alter=True))
    ranked_loadout: Mapped[dict[str, Any]] = mapped_column(default=dict)  # {"hull": ..., "modules": {...}}
    created_at: When = mapped_column(default=now)
    __table_args__ = (Index("uq_characters_callsign_lower", func.lower(text("callsign")), unique=True),
                      CheckConstraint("xp >= 0 and level >= 1", name="progress"))


class Unlock(Base):
    __tablename__ = "unlocks"
    character_id: Id = to("characters.id", primary_key=True)
    key: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: When = mapped_column(default=now)


class ItemDefinition(Base):
    __tablename__ = "item_definitions"
    key: Mapped[str] = mapped_column(String(32), primary_key=True)
    kind: Mapped[str] = mapped_column(String(12))  # module, hull, material
    slot: Mapped[str | None] = mapped_column(String(12))
    name: Mapped[str] = mapped_column(String(48))


class Item(Base):
    __tablename__ = "items"
    id: Id = key()
    character_id: Id = to("characters.id", index=True)
    def_key: Mapped[str] = to("item_definitions.key", cascade=False)
    source: Mapped[str] = mapped_column(String(48))
    created_at: When = mapped_column(default=now)


class Stack(Base):
    __tablename__ = "stacks"
    character_id: Id = to("characters.id", primary_key=True)
    def_key: Mapped[str] = to("item_definitions.key", cascade=False, primary_key=True)
    quantity: Mapped[int]
    __table_args__ = (CheckConstraint(f"quantity >= 0 and quantity <= {STACK_LIMIT}", name="quantity"),)


class Balance(Base):
    __tablename__ = "balances"
    character_id: Id = to("characters.id", primary_key=True)
    currency: Mapped[str] = mapped_column(String(12), primary_key=True)
    amount: Mapped[int] = mapped_column(BigInteger)
    __table_args__ = (CheckConstraint("amount >= 0", name="amount"),)


class Ship(Base):
    __tablename__ = "ships"
    id: Id = key()
    character_id: Id = to("characters.id", index=True)
    hull_key: Mapped[str] = to("item_definitions.key", cascade=False)
    __table_args__ = (UniqueConstraint("character_id", "hull_key"),)


class Loadout(Base):
    """What sits in each slot of a ship. One item can only be in one place."""

    __tablename__ = "loadouts"
    ship_id: Id = to("ships.id", primary_key=True)
    slot: Mapped[str] = mapped_column(String(12), primary_key=True)
    item_id: Id = to("items.id", unique=True, cascade=False)


class CloudSave(Base):
    __tablename__ = "cloud_saves"
    character_id: Id = to("characters.id", primary_key=True)
    revision: Mapped[int]
    schema_version: Mapped[int]
    data: Mapped[dict[str, Any]]
    updated_at: When = mapped_column(default=now)


class CloudHistory(Base):
    __tablename__ = "cloud_history"
    character_id: Id = to("characters.id", primary_key=True)
    revision: Mapped[int] = mapped_column(primary_key=True)
    schema_version: Mapped[int]
    data: Mapped[dict[str, Any]]
    created_at: When = mapped_column(default=now)


# --- playing together ---
class Friendship(Base):
    __tablename__ = "friendships"
    low_id: Id = to("accounts.id", primary_key=True)  # the smaller id of the two, so a pair is one row
    high_id: Id = to("accounts.id", primary_key=True, index=True)
    requested_by: Id
    accepted_at: MaybeWhen
    created_at: When = mapped_column(default=now)
    __table_args__ = (CheckConstraint("low_id < high_id", name="ordered"),)


class Block(Base):
    __tablename__ = "blocks"
    account_id: Id = to("accounts.id", primary_key=True)
    blocked_id: Id = to("accounts.id", primary_key=True, index=True)


class Party(Base):
    """A crew, or (with ``preset``) a private lobby. People join either with its code."""

    __tablename__ = "parties"
    id: Id = key()
    leader_id: Id = to("accounts.id")
    code: Mapped[str] = mapped_column(String(8), unique=True)
    preset: Mapped[str | None] = mapped_column(String(16))
    created_at: When = mapped_column(default=now)
    expires_at: When


class PartyMember(Base):
    __tablename__ = "party_members"
    account_id: Id = to("accounts.id", primary_key=True)  # so nobody is in two
    party_id: Id = to("parties.id", index=True)
    character_id: Id = to("characters.id")
    team: Mapped[int] = mapped_column(default=0)
    joined_at: When = mapped_column(default=now)


class QueueTicket(Base):
    __tablename__ = "queue_tickets"
    id: Id = key()
    leader_id: Id = to("accounts.id")
    party_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("parties.id", ondelete="CASCADE"))
    preset: Mapped[str] = mapped_column(String(16))
    build: Mapped[str] = mapped_column(String(32))
    country: Mapped[str] = mapped_column(String(2))
    strict: Mapped[bool]
    fill: Mapped[bool] = mapped_column(default=True)
    size: Mapped[int]
    rating: Mapped[float] = mapped_column(default=1200.0)
    status: Mapped[str] = mapped_column(String(10), default="waiting")
    wide: Mapped[str] = mapped_column(String(8), default="no")  # no, asked, yes, refused
    consents: Mapped[list[Any]] = mapped_column(default=list)
    enqueued_at: When = mapped_column(default=now)
    seen_at: When = mapped_column(default=now)
    __table_args__ = (Index("ix_queue_waiting", "preset", "build", "enqueued_at", postgresql_where=text("status = 'waiting'")),)


class QueueMember(Base):
    __tablename__ = "queue_members"
    ticket_id: Id = to("queue_tickets.id", primary_key=True)
    account_id: Id = to("accounts.id", primary_key=True)
    character_id: Id = to("characters.id")
    active: Mapped[bool] = mapped_column(default=True)
    rtts: Mapped[dict[str, Any]] = mapped_column(default=dict)  # region -> measured ms
    __table_args__ = (Index("uq_queue_members_one_ticket", "account_id", unique=True, postgresql_where=text("active")),)


class Match(Base):
    __tablename__ = "matches"
    id: Id = key()
    preset: Mapped[str] = mapped_column(String(16))
    build: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(10), default="ready")  # ready, launching, active, settled, practice, aborted
    seed: Mapped[int] = mapped_column(BigInteger)
    country: Mapped[str] = mapped_column(String(2))
    region: Mapped[str] = mapped_column(String(24))
    worker_id: Mapped[str | None] = mapped_column(String(64))
    config: Mapped[dict[str, Any]]
    tickets: Mapped[list[Any]] = mapped_column(default=list)  # queue tickets it was made from, to put back if someone declines
    private: Mapped[bool] = mapped_column(default=False)
    verified: Mapped[bool] = mapped_column(default=False)  # a worker checks it, so it may pay out
    relay_only: Mapped[bool] = mapped_column(default=True)
    host_slot: Mapped[int] = mapped_column(default=0)
    generation: Mapped[int] = mapped_column(default=1)
    season_id: Mapped[int | None] = mapped_column(ForeignKey("seasons.id"))
    deadline: When  # when the present status gives up
    created_at: When = mapped_column(default=now)
    started_at: MaybeWhen
    ended_at: MaybeWhen
    result: Mapped[dict[str, Any] | None]
    result_digest: Mapped[str | None] = mapped_column(String(64))
    reason: Mapped[str] = mapped_column(String(80), default="")
    invalidated_at: MaybeWhen
    __table_args__ = (Index("ix_matches_open", "deadline", postgresql_where=text("status in ('ready','launching','active')")),
                      Index("ix_matches_season", "season_id", "ended_at"))


class Participant(Base):
    __tablename__ = "match_participants"
    match_id: Id = to("matches.id", primary_key=True)
    slot: Mapped[int] = mapped_column(primary_key=True)
    account_id: Id = to("accounts.id")
    character_id: Id = to("characters.id")
    team: Mapped[int]
    ready: Mapped[bool | None]
    active: Mapped[bool] = mapped_column(default=True)
    abandoned: Mapped[bool] = mapped_column(default=False)
    receipt: Mapped[dict[str, Any] | None]
    seen_at: MaybeWhen  # when they last looked at the receipt
    __table_args__ = (Index("uq_match_participants_one_match", "account_id", unique=True, postgresql_where=text("active")),
                      Index("ix_match_participants_character", "character_id", "match_id"))


class MatchEvent(Base):
    __tablename__ = "match_events"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    match_id: Id = to("matches.id", index=True)
    tick: Mapped[int]
    kind: Mapped[str] = mapped_column(String(16))
    data: Mapped[list[Any]]


class Reward(Base):
    """The ledger. One row for each thing a match (or an unlock) gave a pilot: the unique key is what stops a second one."""

    __tablename__ = "reward_ledger"
    id: Id = key()
    character_id: Id = to("characters.id")
    source: Mapped[str] = mapped_column(String(48))  # match:<id>, level:<n>
    kind: Mapped[str] = mapped_column(String(32))
    amount: Mapped[int]
    created_at: When = mapped_column(default=now)
    __table_args__ = (UniqueConstraint("character_id", "source", "kind"),)


class Career(Base):
    __tablename__ = "careers"
    character_id: Id = to("characters.id", primary_key=True)
    pvp_wins: Mapped[int] = mapped_column(default=0)
    pvp_losses: Mapped[int] = mapped_column(default=0)
    pvp_draws: Mapped[int] = mapped_column(default=0)
    deliveries: Mapped[int] = mapped_column(default=0)
    assists: Mapped[int] = mapped_column(default=0)
    pve_runs: Mapped[int] = mapped_column(default=0)
    pve_completed: Mapped[int] = mapped_column(default=0)
    rescues: Mapped[int] = mapped_column(default=0)
    extractions: Mapped[int] = mapped_column(default=0)
    repairs: Mapped[int] = mapped_column(default=0)  # hull points mended
    restarts: Mapped[int] = mapped_column(default=0)


class Season(Base):
    __tablename__ = "seasons"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(48))
    starts_at: When
    ends_at: When
    __table_args__ = (CheckConstraint("ends_at > starts_at", name="span"),)


class SeasonEntry(Base):
    """One account's season. Ratings belong to the account, so a new pilot is no way to start over."""

    __tablename__ = "season_entries"
    season_id: Mapped[int] = to("seasons.id", primary_key=True)
    account_id: Id = to("accounts.id", primary_key=True)
    character_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("characters.id", ondelete="SET NULL"))  # last flown
    country: Mapped[str | None] = mapped_column(String(2))
    country_locked: Mapped[bool] = mapped_column(default=False)
    rating: Mapped[float] = mapped_column(Float, default=1200.0)
    games: Mapped[int] = mapped_column(default=0)
    wins: Mapped[int] = mapped_column(default=0)
    losses: Mapped[int] = mapped_column(default=0)
    draws: Mapped[int] = mapped_column(default=0)
    rescues: Mapped[int] = mapped_column(default=0)
    extractions: Mapped[int] = mapped_column(default=0)
    reached_at: When = mapped_column(default=now)  # when the rating last changed: earlier wins a tie
    rescued_at: When = mapped_column(default=now)
    __table_args__ = (Index("ix_season_entries_rating", "season_id", text("rating desc"), text("wins desc"), "reached_at", "account_id"),
                      Index("ix_season_entries_rescues", "season_id", text("rescues desc"), text("extractions desc"), "rescued_at", "account_id"))


# --- operations ---
class WorkerNode(Base):
    __tablename__ = "workers"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    region: Mapped[str] = mapped_column(String(24), index=True)
    url: Mapped[str] = mapped_column(String(200))
    build: Mapped[str] = mapped_column(String(32))
    capacity: Mapped[int]
    active: Mapped[int] = mapped_column(default=0)
    seen_at: When = mapped_column(default=now)


class Audit(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(80))
    action: Mapped[str] = mapped_column(String(32))
    target: Mapped[str] = mapped_column(String(80))
    detail: Mapped[dict[str, Any]] = mapped_column(default=dict)
    created_at: When = mapped_column(default=now)


_engine: AsyncEngine | None = None
_maker: async_sessionmaker[AsyncSession] | None = None


def connect(url: str) -> None:
    global _engine, _maker
    _engine = create_async_engine(url, pool_size=10, max_overflow=20, pool_pre_ping=True)
    _maker = async_sessionmaker(_engine, expire_on_commit=False)


def engine() -> AsyncEngine:
    assert _engine is not None, "db.connect() first"
    return _engine


async def close() -> None:
    global _engine, _maker
    if _engine is not None:
        await _engine.dispose()
    _engine = _maker = None


@asynccontextmanager
async def tx() -> AsyncIterator[AsyncSession]:
    """One transaction: committed at the end, rolled back if anything raises."""
    assert _maker is not None, "db.connect() first"
    async with _maker() as session, session.begin():
        yield session
