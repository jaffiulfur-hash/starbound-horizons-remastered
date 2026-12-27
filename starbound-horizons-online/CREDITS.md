# Credits and licences

**Artwork and sound.** Ships, stations, symbols, skies and rocks are drawn by this project's code (`starbound_online/client/art.py`),
and every sound is synthesised by it (`client/sound.py`). Nothing was copied from another game, the original Starbound Horizons included.

**Font.** Chakra Petch, © 2018 The Chakra Petch Project Authors (https://github.com/m4rc1e/Chakra-Petch), under the SIL Open Font License 1.1:
`starbound_online/assets/fonts/OFL.txt`.

**Packages in the client**

| Package | Licence | For |
|---|---|---|
| pygame-ce (with SDL 2) | LGPL-2.1 (SDL: zlib) | window, drawing, sound, input |
| aiortc, aioice, pylibsrtp, pyee | BSD-3-Clause, MIT (pyee) | WebRTC data channels |
| PyAV (with FFmpeg) | BSD-3-Clause (FFmpeg: LGPL/GPL parts, see its files) | required by aiortc; the game sends no audio or video |
| cryptography, PyJWT | Apache-2.0/BSD, MIT | encryption, tickets |
| httpx, websockets, msgpack, keyring | BSD-3-Clause, BSD-3-Clause, Apache-2.0, MIT | network, messages, credential store |
| Python | PSF | |

**On the servers**: FastAPI, Starlette, Uvicorn, SQLAlchemy, Alembic, asyncpg, argon2-cffi, pydantic, aiosmtplib, prometheus-client (MIT, BSD or
Apache-2.0), PostgreSQL (PostgreSQL licence), coturn (BSD-3-Clause), Mailpit (MIT; local development).

Exact versions are in `requirements/`. A build collects the licence files of everything in it into its `licences` folder.
