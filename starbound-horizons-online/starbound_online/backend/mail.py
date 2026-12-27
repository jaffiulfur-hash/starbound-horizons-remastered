"""Sending mail. In development it goes to a local catcher (devtools/mailcatcher.py, or Mailpit in Docker)."""

from __future__ import annotations

import logging
from email.message import EmailMessage

import aiosmtplib

from .config import settings
from ..logs import log


async def send(to: str, subject: str, body: str) -> None:
    s = settings()
    message = EmailMessage()
    message["From"], message["To"], message["Subject"] = s.mail_from, to, subject
    message.set_content(body)
    try:
        await aiosmtplib.send(message, hostname=s.smtp_host, port=s.smtp_port, username=s.smtp_user or None,
                              password=s.smtp_password or None, start_tls=s.smtp_starttls, timeout=10)
    except (aiosmtplib.SMTPException, OSError) as error:
        log("mail", "mail not sent", logging.ERROR, kind=type(error).__name__)  # the code can be asked for again
