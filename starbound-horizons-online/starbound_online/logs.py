"""Structured logs, one JSON object a line, with anything secret or network-revealing taken out before it is written."""

from __future__ import annotations

import json
import logging
import re
import sys
import time

SECRET_KEYS = re.compile(r"(password|secret|token|ticket|credential|authorization|refresh|sdp|candidate|desc|code|email|cookie)", re.I)
SECRET_TEXT = [
    (re.compile(r"eyJ[\w-]{5,}\.[\w-]+\.[\w-]+"), "[token]"),
    (re.compile(r"(?i)bearer\s+\S+"), "Bearer [token]"),
    (re.compile(r"(?m)^(a=(candidate|ice-\w+|fingerprint)|c=IN|o=).*$"), "[sdp]"),
    (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "[email]"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "[address]"),
    (re.compile(r"(?i)\b(?:[0-9a-f]{1,4}:){4,7}[0-9a-f]{1,4}\b"), "[address]"),
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@"), "[login]@"),
]


def redact(value: object) -> object:
    if isinstance(value, dict):
        return {k: "[redacted]" if SECRET_KEYS.search(str(k)) else redact(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    if isinstance(value, str):
        for pattern, instead in SECRET_TEXT:
            value = pattern.sub(instead, value)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
               "level": record.levelname.lower(), "logger": record.name, "event": redact(record.getMessage())}
        out.update(redact(getattr(record, "data", {})))  # type: ignore[arg-type]
        if record.exc_info:
            out["error"] = redact(self.formatException(record.exc_info))
        return json.dumps(out, default=str)


def setup(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for noisy in ("httpx", "httpcore", "aioice", "aiortc", "uvicorn.access", "sqlalchemy.engine"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers[:] = []


def log(name: str, event: str, level: int = logging.INFO, **data: object) -> None:
    logging.getLogger(name).log(level, event, extra={"data": data})
