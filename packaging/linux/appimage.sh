#!/bin/bash
# usage (Ubuntu 22.04, with patchelf and squashfs-tools): appimage.sh PAYLOAD OUT
set -euo pipefail
PAYLOAD=$1 OUT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
ID=io.github.Trick230.LosslessSync
case $(uname -m) in
  x86_64) R=runtime-x86_64 S=2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d ;;
  aarch64) R=runtime-aarch64 S=00cbdfcf917cc6c0ff6d3347d59e0ca1f7f45a6df1a428a0d6d8a78664d87444 ;;
  *) echo "appimage: unsupported machine $(uname -m)" >&2; exit 1 ;;
esac
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
D=$T/AppDir
mkdir -p "$D/usr/lib" "$D/usr/bin" "$D/usr/share/applications" "$D/usr/share/metainfo" \
  "$D/usr/share/icons/hicolor/scalable/apps"
cp -a "$PAYLOAD" "$D/usr/lib/losslesssync"
cat > "$D/usr/bin/losslesssync" <<'END'
#!/bin/sh
exec "$(dirname "$(readlink -f "$0")")/../lib/losslesssync/lls" "$@"
END
cat > "$D/AppRun" <<'END'
#!/bin/sh
[ $# = 0 ] && set -- gui
here=$(dirname "$(readlink -f "$0")")
exec "$here/usr/lib/losslesssync/lls" "$@"
END
cp "$HERE/$ID.desktop" "$D/usr/share/applications/"
cp "$HERE/$ID.svg" "$D/usr/share/icons/hicolor/scalable/apps/"
cp "$HERE/$ID.metainfo.xml" "$D/usr/share/metainfo/"
cp "$HERE/$ID.desktop" "$HERE/$ID.svg" "$D/"
ln -s "$ID.svg" "$D/.DirIcon"
# what a desktop may lack and the window needs to start; libxcb, D-Bus, Wayland, EGL and Vulkan are the host's
B=$D/usr/lib/losslesssync/bundle
mkdir -p "$B/lib"
for lib in libxkbcommon.so.0 libxkbcommon-x11.so.0 libxcb-xkb.so.1; do
  cp -L "/usr/lib/$(uname -m)-linux-gnu/$lib" "$B/lib/$lib"
done
for p in libxkbcommon0 libxcb-xkb1; do
  cp -L "/usr/share/doc/$p/copyright" "$B/licenses/$p-copyright"
done
echo "- libxkbcommon, libxkbcommon-x11, libxcb-xkb (MIT/X11), from Ubuntu's packages" >> "$B/licenses/NOTICE.txt"
patchelf --force-rpath --set-rpath '$ORIGIN/../lib' "$B/bin/lls-ui"
chmod 755 "$D" "$D/AppRun" "$D/usr/bin/losslesssync"
mksquashfs "$D" "$T/sqfs" -root-owned -noappend -comp zstd -quiet -no-progress
curl -fsSL -o "$T/runtime" "https://github.com/AppImage/type2-runtime/releases/download/20251108/$R"
echo "$S  $T/runtime" | sha256sum -c --quiet -
cat "$T/runtime" "$T/sqfs" > "$OUT"
chmod +x "$OUT"
