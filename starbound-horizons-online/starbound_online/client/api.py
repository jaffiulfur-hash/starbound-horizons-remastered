"""The backend over HTTPS: renews its access token by itself, and turns refusals into ``ApiError``."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx

from .. import BUILD


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int = 0, data: dict | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.status, self.data = code, message, status, data or {}


class Offline(ApiError):
    def __init__(self) -> None:
        super().__init__("offline", "The servers can't be reached. Check your connection.")


def check_server(url: str) -> str:
    """Refuse to send a password over plain HTTP to anywhere but this machine."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ApiError("bad_server", "The server address should look like https://play.example.org.")
    if parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ApiError("bad_server", "That server needs an https:// address.")
    return url.rstrip("/")


class Api:
    def __init__(self, server: str, keep_refresh: Callable[[str | None], None], transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.server = check_server(server)
        self.http = httpx.AsyncClient(base_url=self.server, timeout=12, headers={"user-agent": BUILD}, transport=transport)
        self.keep_refresh = keep_refresh
        self.access, self.expires = "", 0.0
        self.refresh: str | None = None
        self.lock = asyncio.Lock()

    async def close(self) -> None:
        await self.http.aclose()

    def signed_in(self, body: dict) -> dict:
        self.access, self.refresh = body["access"], body["refresh"]
        self.expires = time.monotonic() + body["expires_in"] - 30
        self.keep_refresh(self.refresh)
        return body["account"]

    def forget(self) -> None:
        self.access, self.expires, self.refresh = "", 0.0, None
        self.keep_refresh(None)

    async def renew(self) -> dict:
        """Swap the refresh token for a new pair."""
        if not self.refresh:
            raise ApiError("signed_out", "Please sign in.", 401)
        try:
            return self.signed_in(await self._send("POST", "/auth/refresh", {"refresh": self.refresh}, False))
        except ApiError as error:
            if error.status == 401:
                self.forget()
            raise

    async def token(self) -> str:
        async with self.lock:
            if time.monotonic() >= self.expires:
                await self.renew()
            return self.access

    async def _send(self, method: str, path: str, body: Any, auth: bool, params: dict | None = None) -> Any:
        headers = {"authorization": f"Bearer {self.access}"} if auth else {}
        try:
            r = await self.http.request(method, path, json=body, headers=headers, params=params)
        except httpx.HTTPError as error:
            raise Offline() from error
        try:
            data = r.json()
        except ValueError as error:
            raise ApiError("server", "The server gave an answer that made no sense. Try again.", r.status_code) from error
        if r.status_code >= 400:
            data = data if isinstance(data, dict) else {}
            raise ApiError(data.get("error", "server"), data.get("message", "Something went wrong. Try again."), r.status_code, data)
        return data

    async def call(self, method: str, path: str, body: Any = None, auth: bool = True, **params: Any) -> Any:
        if auth:
            await self.token()
        try:
            return await self._send(method, path, body, auth, params or None)
        except ApiError as error:
            if not auth or error.status != 401 or error.code != "signed_out":
                raise
        self.expires = 0.0  # refused before its time: renew once and try again
        await self.token()
        return await self._send(method, path, body, auth, params or None)

    async def get(self, path: str, **params: Any) -> Any:
        return await self.call("GET", path, **params)

    async def post(self, path: str, body: Any = None) -> Any:
        return await self.call("POST", path, {} if body is None else body)
