"""The launcher's platform constants, uv, the environment it starts things in and downloads."""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
import tarfile
import urllib.request
import zipfile

from losslesssync import BIN, LLS, LOCAL, PACKAGED, platform_key, venv_python

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAT = platform_key()
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
PY = "3.14"                     # the project's Python (uv-managed)
ARM_WIN = PLAT == "windows-arm64"
GH = "https://github.com"
RELEASES = f"{GH}/Trick230/LosslessSync/releases/download"   # CI's builds: a tag dsp-<hash> per
                                # version of crates/lls-dsp/, UI_TAG for the window, ARM_TAG for Windows ARM's soxr


class Fail(Exception):
    pass


def say(msg: str) -> None:
    print(f"lls: {msg}", flush=True)


def uv_env() -> dict:
    env = dict(os.environ)
    env.update(UV_CACHE_DIR=os.path.join(LOCAL, "cache", "uv"),
               UV_PYTHON_INSTALL_DIR=os.path.join(LOCAL, "python"),
               UV_PYTHON_PREFERENCE="only-managed", UV_PYTHON_INSTALL_BIN="0",
               UV_PROJECT_ENVIRONMENT=os.path.join(LOCAL, "venv"),
               UV_TOOL_DIR=os.path.join(LOCAL, "tools"), UV_TOOL_BIN_DIR=BIN)
    env.pop("VIRTUAL_ENV", None)
    return env


def uv(*args: str, check: bool = True) -> int:
    rc = subprocess.call([os.path.join(BIN, "uv" + EXE), *args], env=uv_env())
    if check and rc:
        raise Fail(f"uv {' '.join(args[:3])} ... failed ({rc})")
    return rc


def run_env() -> dict:
    """The environment for what lls starts: .lls first, the repo's code first."""
    env = dict(os.environ)
    # inherited from some terminals and editors: every start would compile torch's sources again (3 s)
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env["PATH"] = BIN + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.path.join(ROOT, "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if PACKAGED:
        env["LLS_HOME"] = LLS   # absolute: the window and what it starts agree on the data folder
    if os.path.isfile(venv_python("venv-sep")):
        env["LOSSLESSSYNC_EXT_PYTHON"] = venv_python("venv-sep")
    if mode() == "cloud":
        env["LLS_ENV"] = "cloud"
    try:   # an AMD GPU ROCm runs as a close relative (lls setup --stems found it)
        with open(os.path.join(LOCAL, HSA_FILE)) as f:
            env.setdefault("HSA_OVERRIDE_GFX_VERSION", f.read().strip())
    except OSError:
        pass
    env.pop("VIRTUAL_ENV", None)
    return env


HSA_FILE = "hsa-override"   # in LOCAL: the override lls sets for the stems helper


def mode() -> str:
    try:
        with open(os.path.join(LOCAL, "mode")) as f:
            return f.read().strip()
    except OSError:
        return "pc"


def fetch(url: str, sha256: str | None = None) -> bytes:
    """Downloads (cached in .lls/<platform>/cache/downloads) and checks the sha256."""
    cache = os.path.join(LOCAL, "cache", "downloads", os.path.basename(url))
    if os.path.isfile(cache):
        with open(cache, "rb") as f:
            data = f.read()
        if not sha256 or hashlib.sha256(data).hexdigest() == sha256:
            return data
    say(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "losslesssync-setup"})
    with urllib.request.urlopen(req, timeout=60) as r:
        total, buf, step = int(r.headers.get("Content-Length") or 0), io.BytesIO(), 0
        while chunk := r.read(1 << 20):
            buf.write(chunk)
            if total and buf.tell() * 10 // total > step:
                step = buf.tell() * 10 // total
                print(f"  {step * 10}%", end="\r", flush=True)
    data = buf.getvalue()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise Fail(f"{url}: sha256 mismatch")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as f:
        f.write(data)
    return data


def extract(data: bytes, url: str, names: list[str]) -> None:
    """Writes the archive members with these base names into bin/."""
    os.makedirs(BIN, exist_ok=True)
    found = set()
    if url.endswith(".zip"):
        z = zipfile.ZipFile(io.BytesIO(data))
        members = [(m.filename, lambda m=m: z.read(m)) for m in z.infolist() if not m.is_dir()]
    else:
        t = tarfile.open(fileobj=io.BytesIO(data))   # noqa: SIM115 - in memory; read lazily below
        members = [(m.name, lambda m=m: t.extractfile(m).read())  # type: ignore[union-attr]
                   for m in t.getmembers() if m.isfile()]
    for name, read in members:
        base = name.rsplit("/", 1)[-1]
        if base in names and base not in found:
            dst = os.path.join(BIN, base)
            tmp = dst + ".new"
            with open(tmp, "wb") as f:
                f.write(read())
            os.chmod(tmp, 0o755)
            os.replace(tmp, dst)
            found.add(base)
    if missing := set(names) - found:
        raise Fail(f"{os.path.basename(url)}: no {', '.join(sorted(missing))} inside")


def release_file(tag: str, name: str) -> bytes | None:
    """One of CI's builds from the project's GitHub releases, checked against the sha256 beside it;
    None when it is not there."""
    url = f"{RELEASES}/{tag}/{name}"
    req = urllib.request.Request(url + ".sha256", headers={"User-Agent": "losslesssync-setup"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            sha = r.read().decode().split()[0]
        return fetch(url, sha)
    except (OSError, IndexError):
        return None


def write_exe(path: str, data: bytes) -> None:
    with open(path + ".new", "wb") as f:
        f.write(data)
    os.chmod(path + ".new", 0o755)
    os.replace(path + ".new", path)
