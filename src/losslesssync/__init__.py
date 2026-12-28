"""LosslessSync: automatic dub-to-release audio sync.

Everything it runs (ffmpeg, lls-dsp, the stems Python, models) lives in .lls/ at the repo
root, set up by `lls setup` (see the lls launcher); bin/ there goes first on PATH. A Linux
package (packaging/linux) has bundle/ instead: everything in it, the user's data elsewhere.
"""
import os
import platform
import sys

# The analysis runs its FFT/numpy work on a thread pool of all cores (features.pmap); BLAS
# calls inside those tasks would each start OpenBLAS's own spinning threads on the same
# cores (cores x cores threads). One BLAS thread per task: a real episode 56 -> 43 s, same
# output. Must be set before numpy is imported; an explicit setting is kept.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "0.1.0"

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def platform_key() -> str:
    """windows-x64, windows-arm64, linux-x64, linux-arm64, macos-arm64 or macos-x64 (one
    .lls/<key> per platform: a dual-boot PC can share the repo)."""
    m = platform.machine().lower()
    arch = "arm64" if m in ("aarch64", "arm64") else "x64"
    return f"{'windows' if os.name == 'nt' else sys.platform.replace('darwin', 'macos')}-{arch}"


BUNDLE = os.path.join(ROOT, "bundle")     # only in a package, which is read-only
PACKAGED = os.path.isdir(BUNDLE)
CMD = "losslesssync" if PACKAGED else "lls"   # what messages tell the user to run


def data_dir() -> str:
    """A package's writable folder: $LLS_HOME, else losslesssync in the XDG data folder."""
    home, xdg = os.environ.get("LLS_HOME", ""), os.environ.get("XDG_DATA_HOME", "")
    if home:
        return os.path.abspath(home)
    return os.path.join(xdg if os.path.isabs(xdg) else os.path.expanduser("~/.local/share"), "losslesssync")


LLS = data_dir() if PACKAGED else os.path.join(ROOT, ".lls")
LOCAL = os.path.join(LLS, platform_key())
BIN = os.path.join(BUNDLE if PACKAGED else LOCAL, "bin")
MODELS = os.path.join(LLS, "models")


def venv_python(name: str) -> str:
    """The Python of .lls/<platform>/<name> (venv or venv-sep); a package's own for venv."""
    if PACKAGED and name == "venv":
        return os.path.join(BUNDLE, "python", "bin", "python3.14")
    sub, exe = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return os.path.join(LOCAL, name, sub, exe)


def dotenv() -> dict:
    """KEY=VALUE lines of the repo's .env (a package: the data folder's), empty values left out."""
    res = {}
    try:
        with open(os.path.join(LLS if PACKAGED else ROOT, ".env"), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    if v.strip().strip('"').strip("'"):
                        res[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return res


if os.path.isdir(BIN) and BIN not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = BIN + os.pathsep + os.environ.get("PATH", "")
