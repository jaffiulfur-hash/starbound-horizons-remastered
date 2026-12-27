"""Catches the mail a development backend sends, and shows it at http://127.0.0.1:8025. It never delivers anything.

    python -m devtools.mailcatcher [--smtp 1025] [--http 8025]
"""

from __future__ import annotations

import argparse
import asyncio
import email
import email.policy
import html
import json
from collections import deque

from aiosmtpd.smtp import SMTP

inbox: deque[dict] = deque(maxlen=200)


class Catch:
    async def handle_DATA(self, server, session, envelope) -> str:  # noqa: N802 (aiosmtpd's name)
        message = email.message_from_bytes(envelope.content, policy=email.policy.default)
        inbox.appendleft({"to": envelope.rcpt_tos, "subject": message["subject"], "body": message.get_content().strip()})
        return "250 OK"


async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        path = (await reader.readline()).decode("latin-1").split(" ")[1]
        while (await reader.readline()).strip():
            pass
        if path.startswith("/messages"):
            kind, body = "application/json", json.dumps(list(inbox))
        else:
            kind = "text/html; charset=utf-8"
            body = "<meta charset=utf-8><title>Caught mail</title><h1>Caught mail</h1>" + "".join(
                f"<hr><b>{html.escape(', '.join(m['to']))}</b>: {html.escape(m['subject'] or '')}<pre>{html.escape(m['body'])}</pre>" for m in inbox)
        data = body.encode()
        writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode() + data)
        await writer.drain()
    except (IndexError, ConnectionError):
        pass
    finally:
        writer.close()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smtp", type=int, default=1025)
    parser.add_argument("--http", type=int, default=8025)
    args = parser.parse_args()
    await asyncio.get_running_loop().create_server(lambda: SMTP(Catch()), "127.0.0.1", args.smtp)
    web = await asyncio.start_server(serve, "127.0.0.1", args.http)
    print(f"mail catcher: smtp 127.0.0.1:{args.smtp}, read it at http://127.0.0.1:{args.http}", flush=True)
    await web.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
