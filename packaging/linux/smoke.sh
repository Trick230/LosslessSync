#!/bin/sh
# usage: smoke.sh CMD SAMPLE_DIR   an installed package, run as a normal user, on the synthetic episode of
# `lls test pal` (ref.mka, tv.ts, truth.json). SHOTS: a folder for a screenshot of the window.
set -eu
CMD=$1
SAMPLE=$(cd "$2" && pwd)
ID=io.github.Trick230.LosslessSync
HERE=$(cd "$(dirname "$0")" && pwd)
[ "$(id -u)" != 0 ] || { echo "smoke: run as a normal user" >&2; exit 1; }
[ -z "${SHOTS:-}" ] || SHOTS=$(cd "$SHOTS" && pwd)
case $CMD in
  *flatpak*) DATA=$HOME/.var/app/$ID/data/losslesssync ;;
  *) DATA=${XDG_DATA_HOME:-$HOME/.local/share}/losslesssync ;;
esac
payload() { [ ! -d /usr/lib/losslesssync ] || find /usr/lib/losslesssync -printf '%p %s %T@\n' | sort; }
before=$(payload)
W=$(mktemp -d "$HOME/smoke.XXXXXX")   # under HOME: a Flatpak has a /tmp of its own
cp "$SAMPLE/ref.mka" "$SAMPLE/tv.ts" "$SAMPLE/truth.json" "$W/"
cd "$W"

out=$($CMD check) || { echo "$out"; exit 1; }
echo "$out"
echo "$out" | grep -q "window      : yes"
$CMD py "$HERE/kernels.py"
$CMD sync --ref ref.mka --src tv.ts -o out.flac --report report.json
[ -s out.flac ]
$CMD py -c 'import json, sys
truth, rep = (json.load(open(p)) for p in sys.argv[1:])
print("speed: found", rep["speed"], "truth", truth["speed"])
sys.exit(abs(rep["speed"] / truth["speed"] - 1) > 0.001)' truth.json report.json
[ -d "$DATA" ] || { echo "smoke: no data folder $DATA" >&2; exit 1; }
[ ! -e "$HOME/.lls" ]

if [ -z "${DISPLAY:-}" ]; then
  export DISPLAY=:77
  Xvfb :77 -screen 0 1280x1024x24 > xvfb.log 2>&1 & x=$!
  trap 'kill $x 2>/dev/null || true' EXIT
  sleep 2
fi
setsid $CMD gui > gui.log 2>&1 & p=$!
n=0
until xdotool search --name LosslessSync > /dev/null 2>&1; do
  n=$((n + 1))
  if [ $n -gt 60 ] || ! kill -0 $p 2>/dev/null; then echo "smoke: no window" >&2; cat gui.log; exit 1; fi
  sleep 1
done
shot() { import -window root shot.png && identify -format %k shot.png || echo 0; }
colours=0   # a window that draws nothing leaves a plain screen
n=0
while [ "$colours" -le 16 ] && [ $n -lt 60 ]; do
  n=$((n + 1))
  sleep 1
  kill -0 $p || { cat gui.log; exit 1; }
  colours=$(shot)
done
[ -z "${SHOTS:-}" ] || cp shot.png "$SHOTS/window.png"
echo "smoke: window drawn after $n s ($colours colours)"
if [ "$colours" -le 16 ]; then
  echo "smoke: blank window" >&2
  cat gui.log
  vulkaninfo --summary 2>&1 | tail -n 40 || true
  xwininfo -root -tree 2>&1 || true
  for t in /proc/[0-9]*/task/*; do
    case $(cat "$t/../../comm" 2>/dev/null) in lls-ui*) echo "$(cat "$t/comm") $(cat "$t/wchan") $(cut -d' ' -f3,14,15 "$t/stat")" ;; esac
  done
  kill -KILL -$p
  sleep 2
  VK_ICD_FILENAMES=/nonexistent VK_DRIVER_FILES=/nonexistent setsid $CMD gui > gl.log 2>&1 & p=$!
  sleep 20
  echo "smoke: with OpenGL $(shot) colours"
  cat gl.log
  kill -KILL -$p
  exit 1
fi
kill -TERM -$p   # its own process group (setsid): lls and the window
n=0
while xdotool search --name LosslessSync > /dev/null 2>&1; do
  n=$((n + 1))
  if [ $n -gt 15 ]; then echo "smoke: the window did not close" >&2; kill -KILL -$p; exit 1; fi
  sleep 1
done
[ "$before" = "$(payload)" ] || { echo "smoke: the installed files changed" >&2; exit 1; }
echo "smoke: ok"
