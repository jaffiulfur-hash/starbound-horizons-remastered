"""Settings from the environment (``SHO_*``), and the two data files: countries and progression."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SHO_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://sho:sho@127.0.0.1:5432/sho"
    token_secret: str = ""  # signs access tokens; at least 32 characters
    ticket_key_file: str = ""  # Ed25519 private key (PEM) for match tickets
    worker_secret: str = ""  # shared with the match workers
    turn_secret: str = ""  # coturn's static-auth-secret
    turn_urls: str = ""  # comma separated, e.g. turn:127.0.0.1:3478
    stun_urls: str = ""
    turn_seconds: int = 3600
    smtp_host: str = "127.0.0.1"
    smtp_port: int = 1025
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_starttls: bool = False
    mail_from: str = "no-reply@starbound-online.invalid"
    countries_file: str = str(ROOT / "config" / "countries.toml")
    progression_file: str = str(ROOT / "config" / "progression.toml")
    host: str = "127.0.0.1"
    port: int = 8600
    trusted_proxies: str = ""  # addresses whose X-Forwarded-For is believed
    access_minutes: int = 10
    refresh_days: int = 30
    ready_seconds: int = 20
    widen_seconds: int = 20
    fill_seconds: int = 12
    ticket_stale_seconds: int = 30
    rejoin_seconds: int = 60
    launch_seconds: int = 45
    rate_limits: bool = True

    def problems(self) -> list[str]:
        out = []
        for name in ("token_secret", "worker_secret"):
            if len(getattr(self, name)) < 32:
                out.append(f"SHO_{name.upper()} must be at least 32 characters")
        if not self.ticket_key_file or not Path(self.ticket_key_file).is_file():
            out.append("SHO_TICKET_KEY_FILE must name an Ed25519 key (make one: starbound-online-admin make-key FILE)")
        return out


@dataclass(frozen=True)
class Region:
    id: str
    name: str
    location: str
    probe_url: str
    simulated: bool = False


@dataclass(frozen=True)
class Country:
    code: str
    name: str
    region: str
    wider: tuple[str, ...] = ()


@dataclass(frozen=True)
class Geography:
    regions: dict[str, Region]
    countries: dict[str, Country]

    @classmethod
    def load(cls, path: str) -> Geography:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        regions = {r["id"]: Region(r["id"], r["name"], r.get("location", ""), r["probe_url"], r.get("simulated", False))
                   for r in data["region"]}
        countries = {c["code"]: Country(c["code"], c["name"], c["region"], tuple(c.get("wider", ()))) for c in data["country"]}
        for c in countries.values():
            for region in (c.region, *c.wider):
                if region not in regions:
                    raise ValueError(f"{path}: {c.code} names a region that isn't there: {region}")
        return cls(regions, countries)


@dataclass(frozen=True)
class Progression:
    levels: tuple[int, ...]
    beyond: int
    unlocks: dict[int, str]
    raw: dict

    @classmethod
    def load(cls, path: str) -> Progression:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        levels = tuple(data["levels"])
        if levels[0] != 0 or any(b <= a for a, b in zip(levels, levels[1:], strict=False)) or data["beyond"] <= 0:
            raise ValueError(f"{path}: levels must start at 0 and rise")
        return cls(levels, data["beyond"], {int(k): v for k, v in data["unlocks"].items()}, data)

    def needed(self, level: int) -> int:
        """Total XP at which a level begins."""
        if level <= len(self.levels):
            return self.levels[max(1, level) - 1]
        return self.levels[-1] + (level - len(self.levels)) * self.beyond

    def level(self, xp: int) -> int:
        level = 1
        while xp >= self.needed(level + 1):
            level += 1
        return level

    def next_unlock(self, level: int) -> dict | None:
        ahead = [lv for lv in self.unlocks if lv > level]
        return {"level": min(ahead), "key": self.unlocks[min(ahead)], "xp": self.needed(min(ahead))} if ahead else None


@lru_cache
def settings() -> Settings:
    return Settings()


@lru_cache
def geography() -> Geography:
    return Geography.load(settings().countries_file)


@lru_cache
def progression() -> Progression:
    return Progression.load(settings().progression_file)
