"""Locates the optional native kernels (crates/lls-dsp/, written in Rust, binary lls-dsp).

Looked up in $LOSSLESSSYNC_DSP, then the newest of: the prebuilt binary `lls setup` put in
.lls/<platform>/bin, a local build (release or dev-fast profile) in .lls/<platform>/cargo-target
(`lls cargo build`) or crates/lls-dsp/target; then PATH.
Set LOSSLESSSYNC_DSP=off to force the pure-Python code.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache

from .. import BIN, CMD, LOCAL, PACKAGED, ROOT

_EXE = "lls-dsp.exe" if os.name == "nt" else "lls-dsp"


def _cpu_level(exe: str) -> str:
    """What `lls-dsp cpu` prints (x86-64-v3 or generic); "" if it does not run."""
    try:
        r = subprocess.run([exe, "cpu"], check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


@lru_cache(maxsize=1)
def dsp() -> str | None:
    env = os.environ.get("LOSSLESSSYNC_DSP", "")
    if env.lower() in ("off", "0", "no"):
        return None
    if env and os.path.isfile(env):
        return env
    if PACKAGED:   # x64 packages hold both builds: the choice setup makes in a repo
        v3 = os.path.join(BIN, "lls-dsp-v3")
        if os.path.isfile(v3) and _cpu_level(os.path.join(BIN, _EXE)) == "x86-64-v3":
            return v3
    builds = [os.path.join(BIN, _EXE)] + [
        os.path.join(t, prof, _EXE) for t in (os.path.join(LOCAL, "cargo-target"),
                                             os.path.join(ROOT, "crates", "lls-dsp", "target"))
        for prof in ("release", "dev-fast")]
    builds = [b for b in builds if os.path.isfile(b)]
    if builds:
        return max(builds, key=os.path.getmtime)
    return shutil.which(_EXE)


@lru_cache(maxsize=None)
def has(sub: str, word: str = "") -> bool:
    """Whether the kernel has this subcommand (its usage text names `word`, if given)."""
    exe = dsp()
    if not exe:
        return False
    r = subprocess.run([exe, sub], stdin=subprocess.DEVNULL, capture_output=True, check=False)
    return (sub.encode() in r.stderr) and (word.encode() in r.stderr)


def run(*args) -> str:
    exe = dsp()
    if not exe:
        raise RuntimeError(f"no lls-dsp ({CMD} setup)")
    r = subprocess.run([exe, *map(str, args)], stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{exe} failed ({r.returncode}): {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout.decode()
