#!/bin/sh
# Put the game in your own menu, for you alone. "./install.sh --remove" takes it out again (your settings stay).
set -eu
data="${XDG_DATA_HOME:-${HOME:?}/.local/share}"
app="${data:?}/starbound-horizons-online-app"
entry="${data:?}/applications/starbound-horizons-online.desktop"
if [ "${1:-}" = "--remove" ]; then
    rm -f "${data:?}/applications/starbound-horizons-online.desktop"
    rm -rf "${data:?}/starbound-horizons-online-app"
    echo "Removed."
    exit
fi
here="$(cd "$(dirname "$0")" && pwd)"
if [ "$here" = "$app" ]; then
    echo "This is the installed copy already."
    exit 1
fi
mkdir -p "$data/applications"
rm -rf "${data:?}/starbound-horizons-online-app"
cp -r "$here" "$app"
cat > "$entry" <<EOF
[Desktop Entry]
Type=Application
Name=Starbound Horizons Online
Comment=Multiplayer salvage and storms
Exec="$app/starbound-horizons-online"
Icon=$app/icon.png
Categories=Game;
EOF
echo "Installed. Look for Starbound Horizons Online in your menu, or run: $app/starbound-horizons-online"
