#!/usr/bin/env bash
# Work the lock files out again, for Windows and Linux at once, with hashes. Needs uv (pip install uv).
set -euo pipefail
cd "$(dirname "$0")/.."
uv pip compile -q --universal --python-version 3.12 --generate-hashes "$@" -o requirements/client.txt pyproject.toml
uv pip compile -q --universal --python-version 3.12 --generate-hashes "$@" -o requirements/server.txt requirements/server.in
uv pip compile -q --universal --python-version 3.12 --generate-hashes "$@" --extra server --extra dev -o requirements/dev.txt pyproject.toml
