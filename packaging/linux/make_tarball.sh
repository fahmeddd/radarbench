#!/bin/sh
# Wrap the PyInstaller one-folder build into RadarBenchStudio-<version>-linux-x64.tar.gz.
#
#   sh packaging/linux/make_tarball.sh DIST_DIR VERSION OUT_DIR
#
# DIST_DIR holds RadarBenchStudio/ (from: pyinstaller packaging/studio.spec). The archive holds the app
# folder, install.sh (menu entry + command for this user), Blip's icon and the licences.
set -eu
DIST=$1; VERSION=$2; OUT=$3
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NAME="RadarBenchStudio-$VERSION-linux-x64"
STAGE=$(mktemp -d)
mkdir -p "$STAGE/$NAME" "$OUT"
cp -R "$DIST/RadarBenchStudio" "$STAGE/$NAME/RadarBenchStudio"
cp "$ROOT/packaging/linux/install.sh" "$ROOT/packaging/linux/radarbench-studio.desktop.in" \
   "$ROOT/packaging/icons/radarbench_studio.png" "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_LICENSES" "$STAGE/$NAME/"
chmod +x "$STAGE/$NAME/install.sh"
cat > "$STAGE/$NAME/README.txt" <<TXT
RadarBench Studio $VERSION for Linux (x86-64)

Run it:      ./RadarBenchStudio/RadarBenchStudio       (the window)
             ./RadarBenchStudio/RadarBenchStudio-cli   (terminal: --batch, --list, --help)
Install it:  ./install.sh          (menu entry + 'radarbench-studio-app' command, for you only)
Remove it:   ./install.sh --uninstall

Studio is ALPHA: check important results with the radarbench library itself.
Licences: LICENSE (RadarBench, MIT) and THIRD_PARTY_LICENSES (code it ports).
Docs: https://fahmeddd.github.io/radarbench/studio/
TXT
tar -C "$STAGE" -czf "$OUT/$NAME.tar.gz" "$NAME"
rm -rf "$STAGE"
ls -l "$OUT/$NAME.tar.gz"
