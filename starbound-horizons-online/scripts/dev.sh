#!/usr/bin/env bash
# The usual jobs, from Bash. The same in PowerShell: scripts/dev.ps1
#   scripts/dev.sh setup            make .venv and install the locked packages
#   scripts/dev.sh services         start the database, mail catcher and relay (Docker), then the backend and two workers
#   scripts/dev.sh clients [-n 4]   open two (or more) game windows       --auto: let them play by themselves
#   scripts/dev.sh play             open one window
#   scripts/dev.sh test             every test that doesn't need a running service (they start their own)
#   scripts/dev.sh build            the standalone client, into dist/
set -euo pipefail
cd "$(dirname "$0")/.."
job="${1:-help}"
[ $# -gt 0 ] && shift
py=.venv/bin/python
case "$job" in
    setup)
        python3 -m venv .venv
        $py -m pip install --require-hashes -r requirements/dev.txt
        $py -m pip install --no-deps -e . ;;
    services) exec $py -m devtools.stack --docker "$@" ;;
    clients) exec $py -m devtools.two_clients "$@" ;;
    play) exec $py -m starbound_online.client.main "$@" ;;
    test) $py -m ruff check . && exec $py -m pytest -q "$@" ;;
    build) exec $py packaging/build.py "$@" ;;
    *) sed -n '2,8p' "$0" ;;
esac
