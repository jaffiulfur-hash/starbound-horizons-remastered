"""Encrypted links between pilots: WebRTC data channels, one ordered and reliable, one that may drop what it likes.

In a relay-only match no address of this machine leaves it: only relay candidates are gathered, every description is checked
before it goes out, and one that would give an address away is refused. Descriptions are never logged.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

from aiortc import RTCConfiguration, RTCDataChannel, RTCIceServer, RTCIceTransportPolicy, RTCPeerConnection, RTCSessionDescription

from ..protocol import wire

LINE = re.compile(r"^a=candidate:.*? typ (\w+)(.*)$", re.M)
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

    def __init__(self, slot: int, ice: list[dict], relay_only: bool, on_message: Callable[[int, bytes], None],
                 on_open: Callable[[int], None], on_close: Callable[[int], None]) -> None:
        servers = [RTCIceServer(urls=s["urls"], username=s.get("username"), credential=s.get("credential")) for s in ice]
        if relay_only and not any(u.startswith("turn") for s in ice for u in s["urls"]):
            raise PeerError("This match needs a relay, and none is available.")
        self.slot, self.relay_only = slot, relay_only
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=servers, iceTransportPolicy=RTCIceTransportPolicy.RELAY if relay_only
                                                     else RTCIceTransportPolicy.ALL))
        self.on_message, self.on_open, self.on_close = on_message, on_open, on_close
        self.reliable: RTCDataChannel | None = None
        self.transient: RTCDataChannel | None = None
        self.opened = self.closed = False
        self.skipped = self.sent = self.received = 0
        self.pc.on("datachannel", self._channel)
        self.pc.on("connectionstatechange", self._state)

    # --- setting up ---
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
        if self.pc.connectionState in ("failed", "closed"):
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
        desc = self.pc.localDescription
        if self.relay_only and leaks(desc.sdp):
            raise PeerError("A direct address would have been shared, so the connection was stopped.")
        return {"type": desc.type, "sdp": desc.sdp}

    async def offer(self) -> dict:
        self._channel(self.pc.createDataChannel("r"))
        self._channel(self.pc.createDataChannel("t", ordered=False, maxRetransmits=0))
        await self.pc.setLocalDescription(await self.pc.createOffer())
        return self._outgoing()

    async def answer(self, desc: dict) -> dict:
        await self.pc.setRemoteDescription(RTCSessionDescription(desc["sdp"], desc["type"]))
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        return self._outgoing()

    async def accept(self, desc: dict) -> None:
        if self.pc.signalingState == "have-local-offer":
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
        try:
            await asyncio.wait_for(self.pc.close(), 3)
        except (TimeoutError, ConnectionError):
            pass
