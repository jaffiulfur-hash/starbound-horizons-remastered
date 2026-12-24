"""A connection to a ``starbound_server``: TCP or TLS, line-delimited JSON (see :mod:`.protocol`).

The game loop never waits on the network. A reader thread connects and fills an inbox, a writer thread
drains an outbox, and the main thread calls :meth:`Connection.poll` and :meth:`Connection.send`.
Standard library only.
"""

from __future__ import annotations

import logging
import queue
import socket
import ssl
import threading
from typing import Any

from starbound_remastered.net import protocol

log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 8.0


class AddressError(ValueError):
    pass


def parse_address(text: str, default_port: int = protocol.DEFAULT_PORT) -> tuple[str, int]:
    """``host``, ``host:port``, ``[v6]`` or ``[v6]:port`` -> ``(host, port)``."""
    text = text.strip()
    if not text:
        raise AddressError("enter a server address")
    port = default_port
    if text.startswith("["):
        end = text.find("]")
        if end < 0:
            raise AddressError("missing ] in IPv6 address")
        host, rest = text[1:end], text[end + 1:]
        if rest:
            if not rest.startswith(":"):
                raise AddressError("bad address")
            port = _port(rest[1:])
    elif text.count(":") == 1:
        host, p = text.split(":")
        port = _port(p)
    else:
        host = text  # a name, an IPv4 address or a bare IPv6 address
    if not host or any(ch.isspace() for ch in host):
        raise AddressError("bad host name")
    return host, port


def _port(text: str) -> int:
    if not text.isdigit() or not 0 < int(text) < 65536:
        raise AddressError("port must be a number from 1 to 65535")
    return int(text)


def is_local(host: str) -> bool:
    """This PC or a private LAN address (where plain TCP is acceptable)."""
    import ipaddress

    if host.lower() in ("localhost",) or host.lower().endswith(".local") or host.lower().endswith(".lan"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


class Connection:
    """One connection. ``state`` is ``"connecting"``, ``"open"`` or ``"closed"`` (then ``error`` says why)."""

    def __init__(self, host: str, port: int, tls: bool = False, ca_file: str = "",
                 timeout: float = CONNECT_TIMEOUT) -> None:
        self.host, self.port, self.tls, self.ca_file, self.timeout = host, port, tls, ca_file, timeout
        self.state = "connecting"
        self.error = ""
        self._sock: socket.socket | None = None
        self._inbox: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._outbox: queue.Queue[bytes | None] = queue.Queue(maxsize=512)
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_loop, name="net-reader", daemon=True)
        self._writer: threading.Thread | None = None

    def start(self) -> "Connection":
        self._reader.start()
        return self

    # Main thread ------------------------------------------------------------------------------------------
    def poll(self) -> list[dict[str, Any]]:
        out = []
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                return out

    def send(self, message: dict[str, Any]) -> bool:
        """Queue a message; ``False`` if the connection is closed or hopelessly backed up."""
        if self.state == "closed":
            return False
        try:
            data = protocol.encode(message)
        except (protocol.ProtocolError, ValueError) as exc:
            log.warning("Not sending %s: %s", message.get("t"), exc)
            return False
        try:
            self._outbox.put_nowait(data)
        except queue.Full:
            self._fail("the server is not keeping up")
            return False
        return True

    def close(self, flush_seconds: float = 0.5) -> None:
        """Send what is queued (waiting at most ``flush_seconds``), then close."""
        if self.state == "closed":
            return
        writer = self._writer
        if writer is not None and writer.is_alive():
            try:
                self._outbox.put(None, timeout=flush_seconds)
            except queue.Full:
                pass
            writer.join(flush_seconds)
        self._fail("")

    # Threads -----------------------------------------------------------------------------------------------
    def _fail(self, error: str) -> None:
        with self._lock:
            if self.state == "closed":
                return
            self.state = "closed"
            if error and not self.error:
                self.error = error
            sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        try:
            self._outbox.put_nowait(None)  # wake the writer
        except queue.Full:
            pass

    def _connect(self) -> socket.socket:
        raw = socket.create_connection((self.host, self.port), timeout=self.timeout)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if not self.tls:
            return raw
        context = ssl.create_default_context(cafile=self.ca_file or None)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        try:
            return context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise

    def _read_loop(self) -> None:
        try:
            sock = self._connect()
        except ssl.SSLCertVerificationError as exc:
            self._fail(f"the server's certificate is not trusted ({exc.verify_message})")
            return
        except ssl.SSLError as exc:
            self._fail(f"TLS failed ({exc.reason or exc}) - does the server use TLS?")
            return
        except socket.timeout:
            self._fail("no answer from the server (timed out)")
            return
        except OSError as exc:
            self._fail(_os_error(exc))
            return
        sock.settimeout(None)
        with self._lock:
            if self.state == "closed":
                sock.close()
                return
            self._sock = sock
            self.state = "open"
        self._writer = threading.Thread(target=self._write_loop, args=(sock,), name="net-writer", daemon=True)
        self._writer.start()
        buffer = b""
        try:
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    self._fail("the server closed the connection")
                    return
                buffer += chunk
                while True:
                    end = buffer.find(b"\n")
                    if end < 0:
                        break
                    line, buffer = buffer[:end], buffer[end + 1:]
                    if line.strip():
                        try:
                            self._inbox.put(protocol.decode(line))
                        except protocol.ProtocolError as exc:
                            log.warning("Bad message from server: %s", exc)
                if len(buffer) > protocol.MAX_LINE:
                    self._fail("the server sent a message that is too big")
                    return
        except OSError as exc:
            self._fail(_os_error(exc) if self.state != "closed" else "")

    def _write_loop(self, sock: socket.socket) -> None:
        while True:
            data = self._outbox.get()
            if data is None or self.state == "closed":
                return
            try:
                sock.sendall(data)
            except OSError as exc:
                self._fail(_os_error(exc))
                return


def _os_error(exc: OSError) -> str:
    if isinstance(exc, ConnectionRefusedError):
        return "connection refused - is the server running on that port?"
    if isinstance(exc, socket.gaierror):
        return "unknown server name"
    if isinstance(exc, ConnectionResetError):
        return "the connection was reset"
    return exc.strerror or str(exc) or type(exc).__name__
