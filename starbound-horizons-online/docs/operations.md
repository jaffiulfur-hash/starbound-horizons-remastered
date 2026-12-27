# Running it

## Settings

Everything is an environment variable starting with `SHO_`; [.env.example](../.env.example) lists them. The backend refuses to start without two
long secrets and a ticket key. `config/countries.toml` has the countries, `config/progression.toml` the levels, rewards and rating rules.

Sign-up, sign-in, mail and signaling are rate-limited by address and account. The local stack switches that off (`SHO_RATE_LIMITS=false`), because
everybody there comes from one address. Never do so on a real server.

Secrets belong in the environment or in files outside the repository. `.env`, `*.pem` and `infra/deploy/*.env` are ignored by Git.

## Health, metrics, logs

- `GET /healthz`: the backend answers 200 when the database does; a worker when it is connected to the backend (503 otherwise).
- `GET /metrics`: Prometheus, on both. Keep it private; the sample proxy answers 404.
- Logs are JSON lines on standard output. Passwords, tokens, addresses, session descriptions and candidates are never written, and a filter removes
  anything that looks like one. Request logs hold the route, not its values.

Worth an alert: `/healthz` failing, no workers connected, results waiting in a worker's outbox, a growing queue.

## Administration

```bash
starbound-online-admin --actor "your name" invalidate MATCH_ID --reason "why"
```
```bash
starbound-online-admin --actor "your name" recalculate --season 1
```
```bash
starbound-online-admin --actor "your name" add-season "Season 2" --starts 2027-04-01 --days 90
```

Each is written to the audit log. If no season is scheduled when one ends, the next starts by itself.

## Backup and restore

```bash
python infra/backup.py backup backups/2027-01-01.dump --compose infra/docker-compose.yml
```
```bash
python infra/backup.py check backups/2027-01-01.dump --compose infra/docker-compose.yml
```
```bash
python infra/backup.py restore backups/2027-01-01.dump --into sho_restored --compose infra/docker-compose.yml
```

`check` really restores the file, into a scratch database. `restore` makes a new database and never writes over one; then stop the backend, point
`SHO_DATABASE_URL` at it, and start again. A backup holds email addresses and password hashes: encrypt it, and keep it off the machine. The ticket key and
the secrets aren't in it. Matches settled after the backup are lost unless a worker still has them in its outbox. For less loss than a day,
use PostgreSQL's own continuous archiving.

## Versions and rollback

- `__version__` is the version of everything. Clients, peers and workers only play when their builds are the same; an older client is told to update when it
  tries to queue, and can still look around.
- **Update**: back up, `starbound-online-admin migrate`, then the backend, then the workers. A worker finishes nothing after it stops: wait until its
  `/healthz` says `active: 0`, or accept that those matches end without a result.
- **Roll back the programs**: start the previous image. Migrations only add things within a minor version, so the previous programs run on the newer database.
- **Roll back the database**: restore the backup into a new database. `alembic downgrade` exists for development; it throws away what the newer version stored.
- A cloud save with a newer format than the client knows is left untouched.
- **Release**: set `__version__`, write CHANGELOG.md and packaging/release-notes.md, and merge. Then use *Run workflow* on the "Online" workflow, on main, with the
  release box ticked (or push the tag `online-vX.Y.Z`). It tests, builds both clients, and makes a *draft* release; publishing that makes the tag. The original
  game's `v*` tags have nothing to do with it.
