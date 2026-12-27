"""Refusals the client can act on: a code for the program, a sentence for the person."""

from __future__ import annotations

from fastapi import HTTPException


class Refused(HTTPException):
    def __init__(self, status: int, code: str, message: str, **extra: object) -> None:
        super().__init__(status, {"error": code, "message": message, **extra})
        self.code = code
