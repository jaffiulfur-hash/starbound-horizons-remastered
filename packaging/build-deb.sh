#!/bin/sh
# Builds the Debian packages of Starbound Horizons Remastered into dist/:
#   starbound-horizons-remastered_<version>_all.deb          the game (needs Debian 13 or later)
#   starbound-horizons-remastered-voices_<version>_amd64.deb the story's voices (Piper + voice model)
#   starbound-horizons-remastered-hd-textures_<version>_all.deb the high-resolution texture pack
#
# Needs: debhelper dh-python pybuild-plugin-pyproject python3-all python3-setuptools (and lintian to check).
# Fetches into packaging/vendor, once: the piper-tts wheel (from PyPI) and the voice model (copied from
# this user's game data if it is there, else downloaded from Hugging Face). Generates the texture pack
# there, once, on this computer's GPU (gfx/packgen.py: a few minutes, ~2.2 GB; it picks up where it left
# off if stopped). NO_TEXTURES=1 builds without the texture pack's package.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
VENDOR="$ROOT/packaging/vendor"
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$ROOT/starbound_remastered/__init__.py")
PIPER=1.9.2
MODEL=en_US-libritts_r-medium
MODEL_URL=https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/libritts_r/medium
CACHED="${XDG_DATA_HOME:-$HOME/.local/share}/starbound-horizons-remastered/cache/voices"

mkdir -p "$VENDOR"
if ! ls "$VENDOR"/piper_tts-$PIPER-*.whl >/dev/null 2>&1; then
    PIP="$ROOT/.venv/bin/pip"
    [ -x "$PIP" ] || PIP="python3 -m pip"
    $PIP download --quiet --no-deps --only-binary=:all: --platform manylinux_2_28_x86_64 \
        --python-version 3.13 --dest "$VENDOR" "piper-tts==$PIPER"
fi
for f in $MODEL.onnx $MODEL.onnx.json MODEL_CARD; do
    [ -s "$VENDOR/$f" ] && continue
    if [ -s "$CACHED/$f" ]; then
        cp "$CACHED/$f" "$VENDOR/$f"
    else
        curl -fL --retry 3 -o "$VENDOR/$f.part" "$MODEL_URL/$f" && mv "$VENDOR/$f.part" "$VENDOR/$f"
    fi
done

if [ -z "${NO_TEXTURES:-}" ]; then
    PY="$ROOT/.venv/bin/python"
    [ -x "$PY" ] || PY=python3
    # On a laptop with NVIDIA graphics, generate on the NVIDIA GPU (much faster than the integrated one).
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
        export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
    fi
    (cd "$ROOT" && "$PY" -m starbound_remastered.gfx.packgen "$VENDOR/textures" --ground-size 4096 --detail-size 8192 --globe-size 4096)
    unset __NV_PRIME_RENDER_OFFLOAD __GLX_VENDOR_LIBRARY_NAME
    PROFILES=""
else
    PROFILES="-Ppkg.starbound-horizons-remastered.notextures"
fi

# Build in a clean copy so the working tree (and its .venv) stays out of the package.
BUILD="$ROOT/dist/build"
SRC="$BUILD/starbound-horizons-remastered-$VERSION"
rm -rf "$BUILD"
mkdir -p "$SRC"
tar -C "$ROOT" --exclude=./.venv --exclude=./dist --exclude=./attic --exclude=__pycache__ \
    --exclude=.pytest_cache --exclude='*.egg-info' --exclude=./build --exclude=./packaging/vendor/textures \
    -cf - . | tar -C "$SRC" -xf -
if [ -z "$PROFILES" ]; then
    # The texture pack is large: hard-link it into the copy (a plain copy where links are impossible).
    cp -al "$VENDOR/textures" "$SRC/packaging/vendor/textures" 2>/dev/null ||
        cp -a "$VENDOR/textures" "$SRC/packaging/vendor/textures"
fi
(cd "$SRC" && dpkg-buildpackage -us -uc -b $PROFILES)
mkdir -p "$ROOT/dist"
mv "$BUILD"/*.deb "$ROOT/dist/"
rm -rf "$BUILD"
if command -v lintian >/dev/null; then
    lintian --info "$ROOT"/dist/*_"$VERSION"_*.deb || true
fi
ls -l "$ROOT"/dist/*_"$VERSION"_*.deb
