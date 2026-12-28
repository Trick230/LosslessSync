"""The project's venv, and what a command needs repaired before it runs."""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

from launcher.common import PY, ROOT, mode, say, uv
from launcher.programs import has_rubberband, setup_ffmpeg
from launcher.stems import setup_stems
from losslesssync import LOCAL, PACKAGED, venv_python


def lock_stamp() -> str:
    with open(os.path.join(ROOT, "uv.lock"), "rb") as f:
        return hashlib.sha256(f.read() + PY.encode()).hexdigest()[:12]


def setup_venv() -> None:
    # frozen: --locked refuses the lock where uv is set to another package index (`lls lint` checks it)
    uv("sync", "--frozen", "--python", PY, "--project", ROOT, "-q")
    with open(os.path.join(LOCAL, "venv", "lls.lock"), "w") as f:
        f.write(lock_stamp())


def venv_fresh() -> bool:
    try:
        with open(os.path.join(LOCAL, "venv", "lls.lock")) as f:
            return f.read().strip() == lock_stamp() and os.path.isfile(venv_python("venv"))
    except OSError:
        return False


def relink(old: str) -> None:
    """uv's minor-version links in python/ (cpython-3.14 -> cpython-3.14.10, junctions on
    Windows) hold absolute paths: point the ones into the old folder at the new one."""
    pdir = os.path.join(LOCAL, "python")
    if not os.path.isdir(pdir):
        return
    for e in os.scandir(pdir):
        try:
            t = os.readlink(e.path)
        except OSError:
            continue
        t = t.removeprefix("\\\\?\\")
        if os.path.normcase(t).startswith(os.path.normcase(old) + os.sep):
            dst = LOCAL + t[len(old):]
            if sys.platform == "win32":   # (not os.name: mypy on Linux only skips this form)
                os.rmdir(e.path)
                import _winapi
                _winapi.CreateJunction(dst, e.path)
            else:
                os.unlink(e.path)
                os.symlink(dst, e.path)


def root_stamp() -> str | None:
    """The folder the venvs were built for (None: not stamped yet)."""
    try:
        with open(os.path.join(LOCAL, "root")) as f:
            return f.read().strip()
    except OSError:
        return None


def relocate() -> None:
    """A copied or moved folder: the venvs hold absolute paths, so
    they are rebuilt (from the cache in .lls, no download)."""
    stamp = os.path.join(LOCAL, "root")
    old = root_stamp()
    if old == LOCAL:
        return
    sep = os.path.isdir(os.path.join(LOCAL, "venv-sep"))
    if old is not None:
        say(f"folder moved ({old} -> {LOCAL}): rebuilding the venvs")
        relink(old)
        for d in ("venv", "venv-sep", "tools"):
            shutil.rmtree(os.path.join(LOCAL, d), ignore_errors=True)
    os.makedirs(LOCAL, exist_ok=True)
    with open(stamp, "w") as f:
        f.write(LOCAL)
    if old is not None:
        if not PACKAGED:
            setup_venv()
        if sep:
            setup_stems(mode() == "cloud")


def ensure() -> None:
    if PACKAGED:   # read-only: nothing to repair
        return
    if os.environ.get("LLS_NO_SETUP"):   # the window's passive probe: report, never repair
        if root_stamp() != LOCAL or not venv_fresh() or not has_rubberband():
            print("lls: environment needs repair (run lls check)", file=sys.stderr)
            sys.exit(1)
        return
    relocate()
    if not venv_fresh():
        say("python + venv")
        setup_venv()
    if not has_rubberband():
        say("ffmpeg")
        setup_ffmpeg()
