"""lls-dsp: CI's build for these sources, else cargo."""
from __future__ import annotations

import hashlib
import os
import subprocess

from launcher.common import EXE, PLAT, ROOT, Fail, release_file, say, write_exe
from launcher.rust import cargo, rust_env
from losslesssync import BIN


def dsp_hash() -> str:
    """Hash of the crates/lls-dsp/ sources (line endings normalised): names the CI build (actions cache
    key, release dsp-<hash>)."""
    h = hashlib.sha256()
    d = os.path.join(ROOT, "crates", "lls-dsp")
    files = ["Cargo.toml", "Cargo.lock", "build.rs", ".cargo/config.toml"]
    files += sorted("src/" + f for f in os.listdir(os.path.join(d, "src")) if f.endswith(".rs"))
    for rel in files:
        p = os.path.join(d, rel)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                h.update(rel.encode() + b"\0" + f.read().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:12]


def dsp_asset(level: str = "") -> str:
    return f"lls-dsp-{PLAT}{'-' + level if level else ''}{EXE}"


def dsp_cpu_level(exe: str) -> str:
    """The level `lls-dsp cpu` reports (x86-64-v3 or generic); "" if it does not run."""
    try:
        r = subprocess.run([exe, "cpu"], check=False, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def setup_dsp() -> None:
    exe, stamp, want = os.path.join(BIN, "lls-dsp" + EXE), os.path.join(BIN, "lls-dsp.hash"), dsp_hash()
    try:
        with open(stamp) as f:
            if f.read().strip() == want and os.path.isfile(exe):
                return
    except OSError:
        pass
    data = release_file(f"dsp-{want}", dsp_asset())
    for p in (exe, stamp):                   # an older binary may lack newer subcommands
        if os.path.isfile(p):
            os.remove(p)
    if data:
        os.makedirs(BIN, exist_ok=True)
        write_exe(exe, data)
        level = dsp_cpu_level(exe)
        if level == "x86-64-v3":             # x64 CI also builds for v3 (AVX2/FMA): faster stretch
            fast = release_file(f"dsp-{want}", dsp_asset("v3"))
            if fast:
                write_exe(exe + ".v3", fast)
                if dsp_cpu_level(exe + ".v3") == level:
                    os.replace(exe + ".v3", exe)
                elif os.path.isfile(exe + ".v3"):
                    os.remove(exe + ".v3")
        with open(stamp, "w") as f:
            f.write(want)
        return
    say(f"no prebuilt lls-dsp for these crates/lls-dsp/ sources (dsp-{want}): CI publishes one after a push")
    if cargo():
        build_dsp()
    else:
        say("WARNING: no lls-dsp: the Python fallback is slower (lls setup --dev builds it)")


def build_dsp() -> None:
    exe, env = cargo(), rust_env()
    if not exe:
        raise Fail("no cargo (lls setup --dev)")
    say("building lls-dsp")
    d = os.path.join(ROOT, "crates", "lls-dsp")
    if subprocess.call([exe, "build", "-q", "--release", "--features", "signalsmith"], cwd=d, env=env):
        say("signalsmith feature failed (C++ compiler / libclang?): building without it")
        if subprocess.call([exe, "build", "-q", "--release"], cwd=d, env=env):
            raise Fail("cargo build failed")
