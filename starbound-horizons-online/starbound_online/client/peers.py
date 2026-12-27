"""Encrypted links between pilots: WebRTC data channels, one ordered and reliable, one that may drop what it likes.

In a relay-only match no address of this machine leaves it: only relay candidates are gathered, every description is checked
before it goes out, and one that would give an address away is refused. Descriptions are never logged.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import ClassVar

from aioice.stun import TransactionError
from aiortc import RTCConfiguration, RTCDataChannel, RTCIceServer, RTCIceTransportPolicy, RTCPeerConnection, RTCSessionDescription

from ..protocol import wire

LINE = re.compile(r"^a=candidate:.*? typ (\w+)(.*)$", re.M)
GATHER_SECONDS = 6  # for one relay address to answer
BACKLOG = 64 * 1024  # bytes waiting on a channel beyond which transient messages are skipped


class PeerError(Exception):
    pass


def leaks(sdp: str) -> bool:
    """Whether a description names any address but a relay's."""
    found = LINE.findall(sdp)
    for kind, rest in found:
        related = re.search(r"raddr (\S+)", rest)
        if kind != "relay" or (related and related.group(1) not in ("0.0.0.0", "::")):
            return True
    return False


class PeerLink:
    """The line to one other pilot."""

    answered: ClassVar[list[str]] = []  # the relay address that last worked from this machine

    def __init__(self, slot: int, ice: list[dict], relay_only: bool, on_message: Callable[[int, bytes], None],
                 on_open: Callable[[int], None], on_close: Callable[[int], None]) -> None:
        self.stun = [RTCIceServer(urls=[u]) for s in ice for u in s["urls"] if u.startswith("stun")]
        self.relays = [RTCIceServer(urls=[u], username=s.get("username"), credential=s.get("credential")) for s in ice for u in s["urls"]
                       if u.startswith("turn")]
        if relay_only and not self.relays:
            raise PeerError("This match needs a relay, and none is available.")
        self.slot, self.relay_only = slot, relay_only
        self.pc: RTCPeerConnection | None = None
        self.on_message, self.on_open, self.on_close = on_message, on_open, on_close
        self.reliable: RTCDataChannel | None = None
        self.transient: RTCDataChannel | None = None
        self.opened = self.closed = False
        self.skipped = self.sent = self.received = 0

    # --- setting up ---
    def _connection(self, relay: RTCIceServer | None) -> RTCPeerConnection:
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[*self.stun, *([relay] if relay else [])],
                                                iceTransportPolicy=RTCIceTransportPolicy.RELAY if self.relay_only else RTCIceTransportPolicy.ALL))
        pc.on("datachannel", self._channel)
        pc.on("connectionstatechange", self._state)
        return pc

    async def _describe(self, describe: Callable[[RTCPeerConnection], Awaitable[None]]) -> dict:
        """Gather this side's addresses. The library takes one relay address, so try them in turn (UDP first, then TCP for networks
        that block UDP) until one answers. The one that did is tried first from then on."""
        relays = sorted(self.relays, key=lambda r: r.urls != PeerLink.answered)
        for i, relay in enumerate(relays or [None]):
            self.pc = self._connection(relay)
            try:
                async with asyncio.timeout(GATHER_SECONDS):
                    await describe(self.pc)
            except (TimeoutError, OSError, TransactionError):
                pass
            if self.closed:
                raise PeerError("The connection was closed.")
            desc = self.pc.localDescription
            if desc is not None and (relay is None or " typ relay" in desc.sdp):
                PeerLink.answered = relay.urls if relay else PeerLink.answered
                break
            if i == len(relays) - 1 and desc is not None and not self.relay_only:
                break  # no relay to be had: a direct line may still do
            old, self.pc = self.pc, None
            for source in (old, self.reliable, self.transient):
                if source is not None:
                    source.remove_all_listeners()  # what becomes of this attempt no longer matters
            self.reliable = self.transient = None
            await old.close()
        if self.pc is None:
            raise PeerError("No relay could be reached from this network.")
        return self._outgoing()

    def _channel(self, channel: RTCDataChannel) -> None:
        if channel.label == "r":
            self.reliable = channel
        elif channel.label == "t":
            self.transient = channel
        else:
            channel.close()
            return
        channel.on("message", self._message)
        channel.on("open", self._opened)
        channel.on("close", self._closed)
        self._opened()

    def _opened(self) -> None:
        if not self.opened and all(c is not None and c.readyState == "open" for c in (self.reliable, self.transient)):
            self.opened = True
            self.on_open(self.slot)

    def _state(self) -> None:
        if self.pc is not None and self.pc.connectionState in ("failed", "closed"):
            self._closed()

    def _closed(self) -> None:
        if not self.closed:
            self.closed = True
            self.on_close(self.slot)

    def _message(self, data: bytes | str) -> None:
        self.received += len(data)
        if isinstance(data, bytes):
            self.on_message(self.slot, data)

    def _outgoing(self) -> dict:
        desc = self.pc.localDescription  # type: ignore[union-attr]
        if self.relay_only and leaks(desc.sdp):
            raise PeerError("A direct address would have been shared, so the connection was stopped.")
        return {"type": desc.type, "sdp": desc.sdp}

    async def offer(self) -> dict:
        async def describe(pc: RTCPeerConnection) -> None:
            self._channel(pc.createDataChannel("r"))
            self._channel(pc.createDataChannel("t", ordered=False, maxRetransmits=0))
            await pc.setLocalDescription(await pc.createOffer())

        return await self._describe(describe)

    async def answer(self, desc: dict) -> dict:
        async def describe(pc: RTCPeerConnection) -> None:
            await pc.setRemoteDescription(RTCSessionDescription(desc["sdp"], desc["type"]))
            await pc.setLocalDescription(await pc.createAnswer())

        return await self._describe(describe)

    async def accept(self, desc: dict) -> None:
        if self.pc is not None and self.pc.signalingState == "have-local-offer":
            await self.pc.setRemoteDescription(RTCSessionDescription(desc["sdp"], desc["type"]))

    # --- using it ---
    def send(self, data: bytes) -> None:
        kind = data[1] if data[0] & 0xF0 == 0x90 else 0  # the kind is the second byte of a short msgpack array
        channel = self.transient if kind in wire.TRANSIENT else self.reliable
        if channel is None or channel.readyState != "open":
            return
        if channel is self.transient and channel.bufferedAmount > BACKLOG:
            self.skipped += 1
            return
        channel.send(data)
        self.sent += len(data)

    @property
    def kind(self) -> str:
        """``relay``, ``direct`` or ``""``, from the pair of addresses in use."""
        try:
            stats = self.pc.sctp.transport.transport._connection.get_statistics()  # type: ignore[union-attr]
        except AttributeError:
            return ""
        for pair in stats:
            if pair.selected:
                return "relay" if "relay" in (pair.local_candidate.type, pair.remote_candidate.type) else "direct"
        return ""

    async def close(self) -> None:
        self.closed = True
        if self.pc is None:
            return
        try:
            await asyncio.wait_for(self.pc.close(), 3)
        except (TimeoutError, ConnectionError):
            pass
