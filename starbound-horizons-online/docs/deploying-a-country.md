# Adding a country

A **country** is a pool of players. A **region** is where matches are hosted: a worker (or several) and a relay. Several countries may share a region.
Nothing in the code knows any country, so adding one is an edit and a restart.

## A country in a region that exists

Add this to the countries file (`config/countries.toml`, or the one `SHO_COUNTRIES_FILE` names) and restart the backend:

```toml
[[country]]
code = "NO"
name = "Norway"
region = "is-1"
wider = ["de-1"]     # regions a match may be offered from, with everyone's consent; may be empty
```

## A new region

You need a machine with a public address, Docker, a name pointing to it, and these ports open: 80 and 443 (TCP), 3478 (TCP and UDP), 49160–50360 (UDP).

1. Build the image from this folder, and push it to your registry. Use the same version as the backend.

   ```bash
   docker build -f infra/Dockerfile -t registry.example.org/sho:0.1.0 .
   ```

2. On the machine, copy `infra/deploy/`, make `region.env` from its example (the worker and TURN secrets are the backend's), and start it:

   ```bash
   docker compose --env-file region.env --profile region up -d
   ```

3. Add the region to the countries file, with the address players measure. Say where it is **only if you know**: left empty, the game says "location not stated".

   ```toml
   [[region]]
   id = "is-1"
   name = "Iceland 1"
   location = "Reykjavík, Iceland"
   probe_url = "https://is1.example.org"
   ```

4. Add its relay to `SHO_TURN_URLS` on the central machine, restart the backend, and look for the worker in its `/healthz`.

The central machine is the same with `central.env`, `--profile central`, a password in `secrets/database`, and a key made by
`starbound-online-admin make-key secrets/ticket-key.pem`. Run `starbound-online-admin migrate` before the first start.

## Know before you do

- These deployment files were checked for validity, and the image and the service run in the local containers and in CI. They have **not** been run on real
  machines with real certificates.
- All players get the same list of relays and use the first that answers. With far-apart regions, put a name in front that answers with the nearest one.
- Certificates, the machine's firewall, updates, monitoring and off-site backups are yours.
- Operating this means holding people's email addresses: you will need a privacy notice, and a way to delete accounts on request.
