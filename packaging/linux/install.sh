#!/bin/sh
# Install RadarBench Studio for this user only (no sudo, nothing outside your home folder).
#
#   ./install.sh              copy the app to ~/.local/share/radarbench-studio, add a menu entry
#                             (with Blip's icon) and a command: radarbench-studio-app
#   ./install.sh --uninstall  remove all three again
#
# You do not have to install: ./RadarBenchStudio/RadarBenchStudio also runs straight from this folder.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
DEST="$DATA/radarbench-studio"
MENU="$DATA/applications/radarbench-studio.desktop"
CMD="$HOME/.local/bin/radarbench-studio-app"

if [ "${1:-}" = "--uninstall" ]; then
    rm -rf "$DEST" "$MENU" "$CMD"
    echo "RadarBench Studio removed."
    exit 0
fi

# Escape a value for the replacement side of sed (backslash, & and the | delimiter), so folder
# names with those characters are copied into the menu entry unchanged.
sed_escape() { printf '%s' "$1" | sed -e 's/[\\&|]/\\&/g'; }

mkdir -p "$DEST" "$DATA/applications" "$HOME/.local/bin"
rm -rf "$DEST/app"
cp -R "$HERE/RadarBenchStudio" "$DEST/app"
cp "$HERE/radarbench_studio.png" "$DEST/radarbench_studio.png"
EXEC=$(sed_escape "$DEST/app/RadarBenchStudio")
ICON=$(sed_escape "$DEST/radarbench_studio.png")
sed -e "s|@EXEC@|$EXEC|" -e "s|@ICON@|$ICON|" "$HERE/radarbench-studio.desktop.in" > "$MENU"
ln -sf "$DEST/app/RadarBenchStudio-cli" "$CMD"   # terminal command: the console launcher
echo "RadarBench Studio installed: find it in your applications menu, or run: radarbench-studio-app"
echo "Qt's X11 helper libraries (libxcb-cursor0 and others) are included. If the window still does not open,"
echo "read ${XDG_STATE_HOME:-$HOME/.local/state}/radarbench-studio/startup.log; on Debian/Ubuntu,"
echo "  sudo apt install libxcb-cursor0 libxkbcommon-x11-0   usually fixes it."
