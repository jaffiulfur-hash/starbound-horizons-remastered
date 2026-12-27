"""Live connections: one WebSocket for each signed-in account, and the short-lived facts that come over it."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field

from fastapi import WebSocket

from ..logs import log


@dataclass
class Link:
    socket: WebSocket
    build: str
    character: uuid.UUID | None = None
    rtts: dict[str, float] = field(default_factory=dict)  # region -> ms, as this client measured
    loss: float = 0.0
    cpu: float = 1.0  # ms this machine takes over one simulated tick
    relay_ok: bool = True
    drops: int = 0  # reconnections this session: a sign of an unsteady line
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class Hub:
    def __init__(self) -> None:
        self.links: dict[uuid.UUID, Link] = {}
        self.drops: dict[uuid.UUID, int] = {}

    async def join(self, account: uuid.UUID, link: Link) -> None:
        old = self.links.get(account)
        link.drops = self.drops[account] = self.drops.get(account, -1) + 1
        if old is not None:
            link.rtts = link.rtts or old.rtts
        self.links[account] = link
        if old is not None:
            await self._send(old, {"t": "superseded"})
            try:
                await old.socket.close(4001)
            except RuntimeError:
                pass

    def leave(self, account: uuid.UUID, link: Link) -> bool:
        """Whether that was their current connection."""
        if self.links.get(account) is link:
            del self.links[account]
            return True
        return False

    def online(self, account: uuid.UUID) -> bool:
        return account in self.links

    async def _send(self, link: Link, message: dict) -> bool:
        try:
            async with link.lock:
                await asyncio.wait_for(link.socket.send_json(message), 5)
            return True
        except (RuntimeError, OSError, TimeoutError):
            return False
        except Exception as error:  # websocket libraries raise their own kinds when the other side has gone
            log("hub", "send failed", kind=type(error).__name__)
            return False

    async def tell(self, account: uuid.UUID, message: dict) -> bool:
        link = self.links.get(account)
        return link is not None and await self._send(link, message)

    async def tell_all(self, accounts: list[uuid.UUID], message: dict) -> None:
        await asyncio.gather(*(self.tell(a, message) for a in accounts))


hub = Hub()
