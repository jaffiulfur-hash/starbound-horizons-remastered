"""Accounts: registering, signing in and out, sessions, and getting back in."""

from __future__ import annotations

import secrets
import uuid
from datetime import timedelta
from typing import Annotated, Literal

from email_validator import EmailNotValidError, validate_email
from fastapi import APIRouter, BackgroundTasks, Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from . import db, mail
from .config import geography, settings
from .errors import Refused
from .security import (Caller, access_token, address, caller, digest, hasher, in_days, limit, new_code, password_ok)

router = APIRouter(prefix="/auth", tags=["auth"])
Password = Annotated[str, Field(min_length=10, max_length=128)]
SENT = {"message": "If that address has an account, a code is on its way."}
GRACE = 20  # seconds the refresh token before this one still works, in case the answer that replaced it got lost


class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)
    device: str = Field("", max_length=64)


class Register(Credentials):
    password: Password


class Email(BaseModel):
    email: str = Field(max_length=254)


class Code(BaseModel):
    code: str = Field(min_length=6, max_length=20)


class Reset(Email, Code):
    password: Password


class Refresh(BaseModel):
    refresh: str = Field(max_length=200)


class Confirm(BaseModel):
    password: str = Field(max_length=128)


class Preferences(BaseModel):
    visibility: Literal["public", "friends", "private"] | None = None
    connection: Literal["auto", "relay"] | None = None
    country: str | None = Field(None, max_length=2)
    strict: bool | None = None


def clean_email(value: str) -> str:
    try:
        return validate_email(value, check_deliverability=False, test_environment=True).normalized.lower()
    except EmailNotValidError as error:
        raise Refused(422, "bad_email", "That doesn't look like an email address.") from error


async def make_code(s: AsyncSession, account: uuid.UUID, purpose: str) -> str:
    await s.execute(update(db.MailCode).where(db.MailCode.account_id == account, db.MailCode.purpose == purpose,
                                             db.MailCode.used_at.is_(None)).values(used_at=db.now()))
    code = new_code()
    s.add(db.MailCode(account_id=account, purpose=purpose, code_hash=digest(code), expires_at=db.now() + timedelta(minutes=20)))
    return code


async def use_code(s: AsyncSession, account: uuid.UUID, purpose: str, code: str) -> bool:
    row = await s.scalar(select(db.MailCode).where(
        db.MailCode.account_id == account, db.MailCode.purpose == purpose, db.MailCode.used_at.is_(None),
        db.MailCode.code_hash == digest(code.strip().upper().replace("-", ""))).with_for_update())
    if row is None or (row.expires_at is not None and row.expires_at < db.now()):
        return False
    row.used_at = db.now()
    return True


async def open_session(s: AsyncSession, account: db.Account, device: str) -> dict:
    secret = secrets.token_urlsafe(32)
    session = db.AuthSession(id=uuid.uuid4(), account_id=account.id, refresh_hash=digest(secret), device=device,
                             expires_at=db.now() + in_days(settings().refresh_days))
    s.add(session)
    return tokens(account, session.id, secret)


def tokens(account: db.Account, session: uuid.UUID, secret: str) -> dict:
    return {"access": access_token(account.id, session), "refresh": f"{session}.{secret}", "expires_in": settings().access_minutes * 60,
            "account": describe(account)}


def describe(a: db.Account) -> dict:
    return {"id": str(a.id), "email": a.email, "verified": a.verified_at is not None, "visibility": a.visibility,
            "connection": a.connection, "country": a.country, "strict": a.strict, "role": a.role}


async def revoke_all(s: AsyncSession, account: uuid.UUID) -> None:
    await s.execute(update(db.AuthSession).where(db.AuthSession.account_id == account, db.AuthSession.revoked_at.is_(None))
                    .values(revoked_at=db.now()))


@router.post("/register", status_code=201)
async def register(body: Register, request: Request, later: BackgroundTasks) -> dict:
    """Answers the same whether or not the address was free, so it can't be used to look people up."""
    limit(f"register:{address(request)}", 10, 3600)
    email = clean_email(body.email)
    hashed = hasher.hash(body.password)
    async with db.tx() as s:
        account = await s.scalar(select(db.Account).where(db.Account.email == email))
        if account is None:
            account = db.Account(id=uuid.uuid4(), email=email, password_hash=hashed)
            s.add(account)
            await s.flush()
            code = await make_code(s, account.id, "verify")
            later.add_task(mail.send, email, "Confirm your Starbound Horizons Online account",
                           f"Your confirmation code is {code}\n\nIt works for 20 minutes. If this wasn't you, ignore this message.")
        else:
            later.add_task(mail.send, email, "You already have a Starbound Horizons Online account",
                           "Someone tried to register with this address. If it was you, sign in, or ask for a password reset.")
    return {"message": "Check your mail for a code."}


@router.post("/login")
async def login(body: Credentials, request: Request) -> dict:
    email = body.email.strip().lower()
    limit(f"login:{address(request)}", 30, 300)
    limit(f"login:{email}", 10, 300)
    async with db.tx() as s:
        account = await s.scalar(select(db.Account).where(db.Account.email == email))
        if not password_ok(account.password_hash if account else None, body.password) or account is None or account.disabled_at:
            raise Refused(401, "bad_login", "The email address or password is wrong.")
        if hasher.check_needs_rehash(account.password_hash):
            account.password_hash = hasher.hash(body.password)
        return await open_session(s, account, body.device)


@router.post("/refresh")
async def refresh(body: Refresh, request: Request) -> dict:
    limit(f"refresh:{address(request)}", 120, 300)
    out_of_date = Refused(401, "signed_out", "Please sign in again.")
    try:
        session_id, secret = uuid.UUID(body.refresh.split(".", 1)[0]), body.refresh.split(".", 1)[1]
    except (ValueError, IndexError) as error:
        raise out_of_date from error
    given = digest(secret)
    async with db.tx() as s:
        session = await s.get(db.AuthSession, session_id, with_for_update=True)
        account = await s.get(db.Account, session.account_id) if session else None
        ok = session is not None and account is not None and not session.revoked_at and session.expires_at > db.now() and not account.disabled_at
        if ok:
            assert session is not None and account is not None
            recent = db.now() - session.rotated_at < timedelta(seconds=GRACE)
            if given == session.refresh_hash or (given == session.previous_hash and recent):
                fresh = secrets.token_urlsafe(32)
                session.previous_hash, session.refresh_hash, session.rotated_at = given, digest(fresh), db.now()
                session.expires_at = db.now() + in_days(settings().refresh_days)
                return tokens(account, session.id, fresh)
            session.revoked_at = db.now()  # an old token came back: someone else has a copy
    raise out_of_date


@router.post("/logout")
async def logout(who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        await s.execute(update(db.AuthSession).where(db.AuthSession.id == who.session).values(revoked_at=db.now()))
    return {"message": "Signed out."}


@router.get("/sessions")
async def sessions(who: Caller = Depends(caller)) -> list[dict]:
    async with db.tx() as s:
        rows = (await s.scalars(select(db.AuthSession).where(
            db.AuthSession.account_id == who.id, db.AuthSession.revoked_at.is_(None), db.AuthSession.expires_at > db.now())
            .order_by(db.AuthSession.rotated_at.desc()))).all()
    return [{"id": str(r.id), "device": r.device or "Unnamed device", "last_used": r.rotated_at.isoformat(),
             "this_one": r.id == who.session} for r in rows]


@router.delete("/sessions/{session_id}")
async def revoke(session_id: uuid.UUID, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        done = await s.execute(update(db.AuthSession).where(db.AuthSession.id == session_id, db.AuthSession.account_id == who.id)
                               .values(revoked_at=db.now()))
        if not done.rowcount:
            raise Refused(404, "not_found", "No such session.")
    return {"message": "That device is signed out."}


@router.post("/verify")
async def verify(body: Code, who: Caller = Depends(caller)) -> dict:
    limit(f"verify:{who.id}", 10, 900)
    async with db.tx() as s:
        if not await use_code(s, who.id, "verify", body.code):
            raise Refused(400, "bad_code", "That code is wrong or has run out. Ask for a new one.")
        await s.execute(update(db.Account).where(db.Account.id == who.id).values(verified_at=db.now()))
    return {"message": "Your address is confirmed."}


@router.post("/verify/resend")
async def resend(later: BackgroundTasks, who: Caller = Depends(caller)) -> dict:
    limit(f"resend:{who.id}", 4, 900)
    if who.account.verified_at is None:
        async with db.tx() as s:
            code = await make_code(s, who.id, "verify")
        later.add_task(mail.send, who.account.email, "Your confirmation code", f"Your confirmation code is {code}\n\nIt works for 20 minutes.")
    return {"message": "A new code is on its way."}


@router.post("/reset/request")
async def reset_request(body: Email, request: Request, later: BackgroundTasks) -> dict:
    limit(f"reset:{address(request)}", 10, 3600)
    email = body.email.strip().lower()
    limit(f"reset:{email}", 4, 3600)
    async with db.tx() as s:
        account = await s.scalar(select(db.Account).where(db.Account.email == email))
        if account is not None and not account.disabled_at:
            code = await make_code(s, account.id, "reset")
            later.add_task(mail.send, email, "Reset your password", f"Your reset code is {code}\n\nIt works for 20 minutes. If this wasn't you, ignore it.")
    return SENT


async def _set_password(body: Reset, purpose: str, request: Request) -> dict:
    email = body.email.strip().lower()
    limit(f"{purpose}:{address(request)}", 20, 900)
    limit(f"{purpose}:{email}", 8, 900)
    hashed = hasher.hash(body.password)
    async with db.tx() as s:
        account = await s.scalar(select(db.Account).where(db.Account.email == email).with_for_update())
        if account is None or account.disabled_at or not await use_code(s, account.id, purpose, body.code):
            raise Refused(400, "bad_code", "That code is wrong or has run out.")
        account.password_hash = hashed
        if purpose == "reset" and account.verified_at is None:
            account.verified_at = db.now()  # they read mail sent there
        await revoke_all(s, account.id)
    return {"message": "Your password is changed, and every device is signed out."}


@router.post("/reset")
async def reset(body: Reset, request: Request) -> dict:
    return await _set_password(body, "reset", request)


@router.post("/recovery-codes")
async def recovery_codes(body: Confirm, who: Caller = Depends(caller)) -> dict:
    """Ten one-time codes for getting back in without the mailbox. Making new ones cancels the old."""
    limit(f"recovery:{who.id}", 5, 3600)
    if not password_ok(who.account.password_hash, body.password):
        raise Refused(403, "bad_login", "The password is wrong.")
    codes = [new_code(12) for _ in range(10)]
    async with db.tx() as s:
        await s.execute(update(db.MailCode).where(db.MailCode.account_id == who.id, db.MailCode.purpose == "recover",
                                                 db.MailCode.used_at.is_(None)).values(used_at=db.now()))
        s.add_all(db.MailCode(account_id=who.id, purpose="recover", code_hash=digest(c)) for c in codes)
    return {"codes": [f"{c[:4]}-{c[4:8]}-{c[8:]}" for c in codes]}


@router.post("/recover")
async def recover(body: Reset, request: Request) -> dict:
    return await _set_password(body, "recover", request)


@router.get("/me")
async def me(who: Caller = Depends(caller)) -> dict:
    return describe(who.account)


@router.patch("/me")
async def change(body: Preferences, who: Caller = Depends(caller)) -> dict:
    if body.country is not None and body.country not in geography().countries:
        raise Refused(422, "bad_country", "There is no pool for that country yet.")
    async with db.tx() as s:
        account = await s.get(db.Account, who.id, with_for_update=True)
        assert account is not None
        for name, value in body.model_dump(exclude_none=True).items():
            setattr(account, name, value)
        return describe(account)
