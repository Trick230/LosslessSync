"""The programs fetched into bin/: ffmpeg and rclone."""
from __future__ import annotations

import os
import shutil
import subprocess
import urllib.error

from launcher.common import EXE, GH, PLAT, Fail, extract, fetch, release_file, say
from losslesssync import BIN, dotenv

FF = f"{GH}/BtbN/FFmpeg-Builds/releases/download"
FFMPEG = {   # static GPL builds (with librubberband); pinned to a month's last build, which
             # upstream keeps (the daily ones go after two weeks). The rolling
             # 8.1 one is the fallback when it is gone (checked for rubberband instead)
    "windows-x64": (f"{FF}/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-win64-gpl-8.1.zip",
                    "69f58130894c67902d03a475cc3faec8ed621118f803b32a954d430035762264",
                    f"{FF}/latest/ffmpeg-n8.1-latest-win64-gpl-8.1.zip"),
    "linux-x64": (f"{FF}/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-gpl-8.1.tar.xz",
                  "3bd3f0fbc19de29dc1ab395ca8539cd4f202d6a95be6a7ff7a8e2ddb966f92da",
                  f"{FF}/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz"),
    "linux-arm64": (f"{FF}/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linuxarm64-gpl-8.1.tar.xz",
                    "ecc3b94e08441bbb1d1ed4e1d27c6000d8f8e7069a74661db639b8228fce6fdd",
                    f"{FF}/latest/ffmpeg-n8.1-latest-linuxarm64-gpl-8.1.tar.xz"),
    "windows-arm64": (f"{FF}/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-winarm64-gpl-8.1.zip",
                      "2c33782b84f6f6693a6a850a0905cfe570cc49016514c72c4c20b71ae52bfdd8",
                      f"{FF}/latest/ffmpeg-n8.1-latest-winarm64-gpl-8.1.zip"),
}
MAC_FFMPEG = "8.1.4"   # macOS: built by .github/workflows/macos.yml (its FFMPEG) into the release `macos`
# the storages of REMOTE:path folders, fetched the first time one is named
RCLONE_V = "v1.76.1"
RCLONE = {"windows-x64": ("windows-amd64", "dd427474e0cdb8bf1461c742340c893f153ec7bede92e5c1c80659248ec1dfa8"),
          "linux-x64": ("linux-amd64", "76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31"),
          "linux-arm64": ("linux-arm64", "3eef4b7ed3f71f9d8c37ab63939caafb35f61441819bb91c53b4ce5c1181c698"),
          "windows-arm64": ("windows-arm64", "66b5f01604aa913284689a6b0c1111523c4d8317d47650232cf995a9fe50f805"),
          "macos-arm64": ("osx-arm64", "f8a11796fca19cf93e8f2ea9975c63ce976b48975af3f3ccf734441479eac292"),
          "macos-x64": ("osx-amd64", "e87e6578a46f1f4fc6c47f06cc998b738c6ef4499ead8409f1a85fef63386213")}


def has_rubberband() -> bool:
    ff = os.path.join(BIN, "ffmpeg" + EXE)
    if not os.path.isfile(ff):
        return False
    r = subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True, check=False)
    return "rubberband" in r.stdout


def setup_ffmpeg() -> None:
    if has_rubberband():
        return
    names = ["ffmpeg" + EXE, "ffprobe" + EXE]
    if PLAT.startswith("macos"):
        name = f"ffmpeg-{MAC_FFMPEG}-{PLAT}.tar.xz"
        data = release_file("macos", name)
        if not data:
            raise Fail(f"cannot download {name} from the project's releases (tag macos): no network, "
                       "or CI has not published it")
        extract(data, name, names)
    else:
        url, sha, fallback = FFMPEG[PLAT]
        try:
            extract(fetch(url, sha), url, names)
        except urllib.error.HTTPError as e:      # the dated build was deleted upstream
            say(f"{url}: {e.code}; taking the current 8.1 build")
            extract(fetch(fallback), fallback, names)
    if not has_rubberband():
        raise Fail("ffmpeg has no rubberband filter")


def setup_rclone(args: list[str]) -> None:
    """rclone, once a command names a folder that is somewhere else (or one on PATH)."""
    from losslesssync.app.storage import is_remote
    need = (args[0] in ("rclone", "worker") or "--shared" in args
            or any(a.startswith("--separate-at") or is_remote(a.split("=", 1)[-1] if a[:2] == "--" else a)
                   for a in args)
            or os.environ.get("LLS_SEPARATE_AT") or dotenv().get("LLS_SEPARATE_AT"))
    if need and not shutil.which("rclone"):
        plat, sha = RCLONE[PLAT]
        url = f"{GH}/rclone/rclone/releases/download/{RCLONE_V}/rclone-{RCLONE_V}-{plat}.zip"
        extract(fetch(url, sha), url, ["rclone" + EXE])
