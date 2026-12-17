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

mkdir -p "$DEST" "$DATA/applications" "$HOME/.local/bin"
rm -rf "$DEST/app"
cp -R "$HERE/RadarBenchStudio" "$DEST/app"
cp "$HERE/radarbench_studio.png" "$DEST/radarbench_studio.png"
sed -e "s|@EXEC@|$DEST/app/RadarBenchStudio|" -e "s|@ICON@|$DEST/radarbench_studio.png|" \
    "$HERE/radarbench-studio.desktop.in" > "$MENU"
ln -sf "$DEST/app/RadarBenchStudio" "$CMD"
echo "RadarBench Studio installed: find it in your applications menu, or run: radarbench-studio-app"
echo "(If the window does not open, install Qt's one missing system library: sudo apt install libxcb-cursor0)"
