"""The LosslessSync launcher (started by ./lls or lls.cmd, standard library only).

    lls sync --ref FILE --src FILE -o FILE         one episode
    lls batch --ref-dir DIR --out-dir DIR          a folder of episodes
    lls tracks PATH                                the audio tracks, and which one is used
    lls review DIR                                 what to listen to after a batch
    lls config                                     the options you want every time
    lls cache                                      the separated voices kept on disk
    lls worker FOLDER                              separate the voices for other machines
    lls rclone config                              storages for REMOTE:path folders (any rclone command)
    lls gui                                        the window

    lls setup [--stems] [--dev] [--cloud | --pc]   install or repair (repeatable)
    lls check                                      what is there

    lls test [all | CASE,CASE...]                  unit tests + synthetic cases (default pal,tempo,drop_pal)
    lls lint                                       ruff + mypy (pinned, fetched by uv into .lls)
    lls py SCRIPT [ARGS]                           a script with the project's Python
    lls cargo ARGS                                 cargo in crates/lls-dsp/ (after setup --dev)
    lls ui-build [test|build] [CARGO ARGS]         build (or test) the native window (Rust + GPUI; setup --dev)

`lls COMMAND --help` says more of the first ones.

Everything the project runs is downloaded into .lls/<platform>/ at the repo root (nothing is
installed on the system, nothing is added to PATH or the environment for good):
python/ (uv's), venv/ (uv.lock), bin/ (uv, ffmpeg, ffprobe, lls-dsp),
venv-sep/ (the stems Python, `setup --stems`), rust/ (`setup --dev`); .lls/models holds the
separation models. A moved or copied folder works again after `lls setup`.

--stems: torch + audio-separator for --keep-engine stems (3-5 GB; NVIDIA, AMD or Intel GPU, else
the CPU: slow; on macOS the GPU of
Apple Silicon, and none on Intel Macs). --cloud: no
torch, the separation runs elsewhere: --separate-at or LLS_SEPARATE_CMD (docs/GUIDE.md); --pc
undoes it. --dev: Rust
in .lls to rebuild lls-dsp (otherwise it is the binary CI built for these exact crates/lls-dsp/ sources);
on Windows x64 it also downloads Microsoft's CRT + SDK (about 600 MB, xwin) for `lls ui-build`.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from losslesssync import BIN, CMD, LLS, LOCAL, MODELS, PACKAGED, dotenv, platform_key, venv_python  # noqa: E402

PLAT = platform_key()
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
PY = "3.14"                     # the project's Python (uv-managed)
ARM_WIN = PLAT == "windows-arm64"
SEP_PY = "3.12" if ARM_WIN else "3.11"   # the stems Python (torch, audio-separator); numba has
                                         # no Windows ARM wheel for 3.11
MODEL = "vocals_mel_band_roformer.ckpt"
GH = "https://github.com"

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
# GCC + libclang for the signalsmith feature of lls-dsp on Windows (setup --dev; LLS_MINGW
# overrides it)
WINLIBS = ("https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-23.1.3-14.0.0-ucrt-r3/"
           "winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3.zip",
           "1f04e482797dc5f71fe2875cf2b743bfb9f5fd1de0955fdd3118438c0432ba5f")
# GPUI on Windows x64 links against the MSVC target: xwin (Microsoft's CRT + SDK, downloaded
# from Microsoft's servers) gives lld-link/clang-cl from WinLibs the libraries and headers
XWIN_URL = (f"{GH}/Jake-Shadle/xwin/releases/download/0.10.0/"
            "xwin-0.10.0-x86_64-pc-windows-msvc.tar.gz")
XWIN_SHA = "96e83665ef5c1406aabd0be603a8d08e67e604f36fda630b6807ee948a614e26"      # the tarball
XWIN_EXE_SHA = "1e611e167e4cd79478c523229e49f97dbeb0f5f9e2ae373cc360c5075a48690a"  # xwin.exe in it
MSVC_SDK, MSVC_CRT = "10.0.26100", "14.44.17.14"
MSVC_LICENSE = "https://go.microsoft.com/fwlink/?LinkId=2086102"
MSVC_TRIPLE = "x86_64-pc-windows-msvc"
UI_BIN = "lls-ui"          # the crate's binary; copied to bin/lls-ui
RUST_HOST = {"windows-x64": "x86_64-pc-windows-gnu", "windows-arm64": "aarch64-pc-windows-msvc",
             "linux-x64": "x86_64-unknown-linux-gnu", "linux-arm64": "aarch64-unknown-linux-gnu",
             "macos-arm64": "aarch64-apple-darwin", "macos-x64": "x86_64-apple-darwin"}
NVIDIA_VERSION = ("/sys/module/nvidia/version", "/proc/driver/nvidia/version")
STEMS_TORCH = "torch==2.14.1"     # variant from torch_variant(): cu132, cu130, cu126, xpu,
TORCH_INDEX = "https://download.pytorch.org/whl/"   # rocm7.2 (Linux) or cpu; amd-* below
# AMD's own Windows wheels (one index per GPU family); their newest torch is older than ours
AMD_INDEX = "https://repo.amd.com/rocm/whl/"
AMD_WIN_TORCH = "torch==2.11.0"
STEMS_COMMON = ["python-stretch==0.3.1", "soundfile==0.14.0", "soxr==1.1.0"]
# CUDA (and the CPU wheel, as before): onnxruntime-gpu, and Triton for torch.compile on Windows
STEMS = ["audio-separator[gpu]==0.48.0", *STEMS_COMMON] + (["triton-windows==3.9.0.post30"] if WIN else [])
# AMD and Intel: the CPU onnxruntime (audio-separator imports it); their torch brings its own
# Triton when it has one (triton-rocm, pytorch-triton-xpu)
STEMS_OTHER = ["audio-separator[cpu]==0.48.0", *STEMS_COMMON]
# Windows ARM: the CPU torch, and only what the RoFormer path of audio-separator imports (installed
# without its dependencies): diffq-fixed, samplerate and python-stretch have no ARM wheels. soxr has
# none either: CI builds it (.github/workflows/windows-arm.yml). librosa 1 no longer brings audioread,
# which audio-separator imports
STEMS_ARM = ["onnxruntime", "numpy>=2", "scipy>=1.13,<2", "librosa>=0.10,<1", "soundfile==0.14.0",
             "beartype>=0.18.5,<0.19", "einops>=0.7", "ml_collections", "packaging", "pydub>=0.25",
             "pyyaml", "requests>=2", "rotary-embedding-torch>=0.6.1,<0.7", "six>=1.16", "tqdm"]
SOXR = "soxr==1.1.0"
SOXR_SDIST = ("https://files.pythonhosted.org/packages/ed/11/27cebce4a108f77afea7c80545115536b45e3f11ebfb914f638fdd9ba847/"
              "soxr-1.1.0.tar.gz", "9f228ae21c78fa9359ca98d8a5e8e91f30639e438e574133dace62c5b5309e44")
RELEASES = f"{GH}/Trick230/LosslessSync/releases/download"   # CI's builds: a tag dsp-<hash> per
                                # version of crates/lls-dsp/, UI_TAG for the window, ARM_TAG for Windows ARM's soxr
ARM_TAG, UI_TAG = "windows-arm", "window"
STEMS_CLOUD = (["numpy", "soundfile==0.14.0"] if ARM_WIN else   # soxr: local separation only
               ["numpy", "python-stretch==0.3.1", "soundfile==0.14.0", SOXR])
RUFF, MYPY = "ruff==0.17.6", "mypy==2.4.1"   # `lls lint`; settings in pyproject.toml
LINT_PATHS = ["src", "tools", "tests", "deploy", "packaging"]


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


GPU_VENDORS = {"10de": "nvidia", "1002": "amd", "8086": "intel"}


def gpus() -> list[tuple[str, str, str]] | None:
    """(vendor, device id, name) of each display adapter; vendor nvidia, amd, intel or other.
    Linux: from /sys (no name); Windows: from WMI; macOS: Apple Silicon's own (vendor apple),
    none on Intel Macs. None: the probe itself failed."""
    found = []
    if PLAT.startswith("macos"):
        if PLAT != "macos-arm64":
            return []
        try:
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                               text=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return None if r.returncode else [("apple", "", r.stdout.strip())]
    if WIN:
        ps = ("Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.Name }")
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                               text=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        if r.returncode:
            return None
        for line in r.stdout.splitlines():
            pnp, _, name = line.partition("|")
            m = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", pnp, re.I)
            if m:
                found.append((GPU_VENDORS.get(m.group(1).lower(), "other"), m.group(2).lower(), name.strip()))
        return found
    pci = "/sys/bus/pci/devices"
    for d in sorted(os.listdir(pci) if os.path.isdir(pci) else []):
        p = os.path.join(pci, d)
        try:
            with open(os.path.join(p, "class")) as c:
                if not c.read().startswith("0x03"):   # display controllers only
                    continue
            with open(os.path.join(p, "vendor")) as v, open(os.path.join(p, "device")) as dv:
                ven, dev = v.read().strip().removeprefix("0x"), dv.read().strip().removeprefix("0x")
        except OSError:
            continue
        found.append((GPU_VENDORS.get(ven, "other"), dev, ""))
    return found


def amd_windows_family(name: str) -> str | None:
    """The repo.amd.com index of a Radeon on Windows, from its name; None: no wheel for it."""
    n = name.upper()
    for pat, fam in ((r"RX\s*9\d{3}", "gfx120X-all"), (r"RX\s*7\d{3}", "gfx110X-all"),
                     (r"RX\s*6\d{3}", "gfx103X-all"),
                     (r"80[4-6]0S", "gfx1151"),                    # Ryzen AI Max (Strix Halo)
                     (r"8[89]0M", "gfx1150"),                      # Strix Point
                     (r"8[46]0M", "gfx1152"),                      # Krackan Point
                     (r"7[4-8]0M", "gfx110X-all")):                # Phoenix / Hawk Point (RDNA3)
        if re.search(pat, n):
            return fam
    return None


# gfx targets the ROCm 7.2 torch runs (gfx_target_version: major*10000 + minor*100 + step):
# gfx1030 (RX 6800/6900), RDNA3 gfx1100-1102, Strix gfx1150/1151, RDNA4 gfx1200/1201
ROCM_GFX = {100300, 110000, 110001, 110002, 110500, 110501, 120000, 120001}
# close relatives it runs as one of those (HSA_OVERRIDE_GFX_VERSION, the usual workaround):
# RX 6500-6700 and the 680M iGPU as gfx1030, the 780M as gfx1100
ROCM_OVERRIDE = {100301: "10.3.0", 100302: "10.3.0", 100303: "10.3.0", 100304: "10.3.0",
                 100305: "10.3.0", 110003: "11.0.0"}
HSA_FILE = "hsa-override"   # in LOCAL: the override lls sets for the stems helper


def amd_linux_rocm() -> tuple[int, str | None] | None:
    """(gfx_target_version, HSA override or None) of an AMD GPU the amdgpu driver exposes
    that ROCm torch runs, one it runs natively first (the override applies to every GPU of
    the process: an iGPU's must not reach a dGPU); None: none (no amdgpu/KFD, an older chip)."""
    nodes = "/sys/class/kfd/kfd/topology/nodes"
    targets = []
    for n in sorted(os.listdir(nodes) if os.path.isdir(nodes) else []):
        try:
            with open(os.path.join(nodes, n, "properties")) as f:
                props = dict(line.split(None, 1) for line in f if " " in line.strip())
        except OSError:
            continue
        try:
            v = int(props.get("gfx_target_version", "0"))
        except ValueError:
            continue
        targets.append(v)
    for v in targets:
        if v in ROCM_GFX:
            return v, None
    over = {ROCM_OVERRIDE[v] for v in targets if v in ROCM_OVERRIDE}
    for v in targets:   # only when every GPU it would apply to takes the same one
        if v in ROCM_OVERRIDE and len(over) == 1:
            return v, ROCM_OVERRIDE[v]
    return None


def intel_xpu(dev: str, name: str) -> bool:
    """An Intel GPU PyTorch XPU supports: Arc A/B dGPUs and the Core Ultra iGPUs (Meteor,
    Lunar, Arrow Lake), not the older UHD / Iris Xe."""
    if name:
        return "ARC" in name.upper() or name.strip() == "Intel(R) Graphics"
    return dev.startswith(("56", "e2", "7d", "64a"))


def nvidia_driver() -> int:
    """The loaded NVIDIA driver's major version without nvidia-smi (a Flatpak has none); 0 if unknown."""
    for path in NVIDIA_VERSION:
        try:
            with open(path) as f:
                m = re.search(r"\s(\d{3,})\.\d+", " " + f.read())
        except OSError:
            continue
        if m:
            return int(m.group(1))
    return 0


def cuda_wheel(cap: float, cuda: tuple[int, int], why: str) -> tuple[str, str]:
    """The CUDA wheel for this compute capability and the driver's CUDA version."""
    if cap >= 7.5 and cuda >= (13, 2):
        return "cu132", why
    if cap >= 7.5 and cuda >= (13, 0):
        return "cu130", why
    if cap >= 10.0:
        raise Fail(f"{why}: this GPU needs CUDA 13 torch; update the NVIDIA driver (580+)")
    return "cu126", why


def torch_variant(found: list | None = None) -> tuple[str, str]:
    """The torch wheel for this machine's GPU, and why: NVIDIA (below), else AMD (ROCm on
    Linux for the chips it runs, AMD's own Windows wheels for RDNA2-4 and Ryzen AI iGPUs),
    else Intel Arc / Core Ultra (XPU), else the CPU; Apple Silicon: MPS. found: gpus() already probed.
    LLS_TORCH names another one (cu126, cu130, cu132, cpu, ...), e.g. for an image built where
    there is no GPU. CUDA 13 wheels need compute capability 7.5+
    (Turing) and a driver for CUDA 13.x; Blackwell (12.x) needs them; older cards stay on cu126."""
    if os.environ.get("LLS_TORCH"):
        return os.environ["LLS_TORCH"], "LLS_TORCH"
    if PLAT == "macos-arm64":
        return "mps", "Apple GPU (MPS)"
    if not shutil.which("nvidia-smi"):
        found = (gpus() or []) if found is None else found
        ids = [int(g[1], 16) for g in found if g[0] == "nvidia"]
        driver = nvidia_driver() if ids and PLAT.startswith("linux") else 0
        if driver:   # the PCI id stands for the compute capability: Turing from 1e00, Blackwell from 2900
            cap = 10.0 if min(ids) >= 0x2900 else 7.5 if min(ids) >= 0x1e00 else 0.0
            cuda = (13, 2) if driver >= 595 else (13, 0) if driver >= 580 else (0, 0)
            return cuda_wheel(cap, cuda, f"driver {driver}, PCI id {min(ids):04x} (no nvidia-smi)")
        if ids:
            return "cu126", "NVIDIA GPU without nvidia-smi (driver?): the oldest CUDA wheel"
        for vendor, _dev, name in found:
            if vendor == "amd" and PLAT == "linux-x64":
                rocm = amd_linux_rocm()
                if rocm:
                    gfx, over = rocm
                    return "rocm7.2", (f"AMD GPU gfx target {gfx} (ROCm"
                                       + (f", run as {over})" if over else ")"))
            if vendor == "amd" and PLAT == "windows-x64":
                fam = amd_windows_family(name)
                if fam:
                    return f"amd-{fam}", f"{name} (AMD ROCm for Windows, torch {AMD_WIN_TORCH[7:]})"
        for vendor, dev, name in found:
            if vendor == "intel" and PLAT in ("linux-x64", "windows-x64") and intel_xpu(dev, name):
                return "xpu", f"Intel GPU {name or dev} (XPU)"
        return "cpu", ("no supported GPU (NVIDIA; AMD RDNA2+; Intel Arc / Core Ultra): separation on "
                       "the CPU (slow)")
    def smi(*args: str) -> str:
        try:
            return subprocess.run(["nvidia-smi", *args], check=False, capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            return ""
    caps = smi("--query-gpu=compute_cap", "--format=csv,noheader").split()
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", smi())   # newer drivers: "CUDA UMD Version"
    try:
        cap = min(float(c) for c in caps)
    except ValueError:
        return "cu126", "nvidia-smi gives no compute capability: the oldest CUDA wheel"
    cuda = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    why = f"compute capability {cap}, driver CUDA {cuda[0]}.{cuda[1]}"
    return cuda_wheel(cap, cuda, why)


def mode() -> str:
    try:
        with open(os.path.join(LOCAL, "mode")) as f:
            return f.read().strip()
    except OSError:
        return "pc"


# ---------------------------------------------------------------- downloads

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


# ---------------------------------------------------------------- lls-dsp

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


def rust_env(install: bool = False) -> dict:
    """The environment for cargo: .lls's Rust when it is there (or being installed), else the
    system's with its own homes (a rustup cargo finds no toolchain in an empty RUSTUP_HOME)."""
    env = dict(os.environ)
    rust = os.path.join(LOCAL, "rust")
    env["CARGO_TARGET_DIR"] = os.path.join(LOCAL, "cargo-target")
    path = []
    if install or os.path.isfile(os.path.join(rust, "cargo", "bin", "cargo" + EXE)):
        env.update(RUSTUP_HOME=os.path.join(rust, "rustup"), CARGO_HOME=os.path.join(rust, "cargo"))
        path.append(os.path.join(rust, "cargo", "bin"))
    mingw = os.environ.get("LLS_MINGW") or os.path.join(LOCAL, "mingw64", "bin")
    if WIN and os.path.isdir(mingw):         # a GCC + libclang for the signalsmith feature
        path.append(mingw)
        env.setdefault("LIBCLANG_PATH", mingw)
    env["PATH"] = os.pathsep.join(path + [env.get("PATH", "")])
    return env


def cargo() -> str | None:
    local = os.path.join(LOCAL, "rust", "cargo", "bin", "cargo" + EXE)
    return local if os.path.isfile(local) else shutil.which("cargo")


def setup_mingw() -> None:
    if PLAT != "windows-x64" or os.environ.get("LLS_MINGW") or \
            os.path.isfile(os.path.join(LOCAL, "mingw64", "bin", "gcc.exe")):
        return
    url, sha = WINLIBS
    with zipfile.ZipFile(io.BytesIO(fetch(url, sha))) as z:   # one top folder: mingw64/
        z.extractall(LOCAL)


def setup_rust() -> None:
    setup_mingw()
    if os.path.isfile(os.path.join(LOCAL, "rust", "cargo", "bin", "cargo" + EXE)):
        return
    triple = RUST_HOST[PLAT]
    url = f"https://static.rust-lang.org/rustup/dist/{triple}/rustup-init{EXE}"
    sha = fetch(url + ".sha256").decode().split()[0]
    init = os.path.join(LOCAL, "cache", "rustup-init" + EXE)
    os.makedirs(os.path.dirname(init), exist_ok=True)
    with open(init, "wb") as f:
        f.write(fetch(url, sha))
    os.chmod(init, 0o755)
    # the GNU host on Windows x64 links with MinGW: no Visual Studio needed (ARM64 needs it)
    args = ["-y", "--no-modify-path", "--profile", "minimal", "--default-host", triple]
    if subprocess.call([init, *args], env=rust_env(install=True)):
        raise Fail("rustup-init failed")


def mingw_bin() -> str:
    return os.environ.get("LLS_MINGW") or os.path.join(LOCAL, "mingw64", "bin")


def msvc_sdk_stamp() -> str:
    return f"xwin 0.10.0\nsdk {MSVC_SDK}\ncrt {MSVC_CRT}\n"


def msvc_target_installed() -> bool:
    return bool(glob.glob(os.path.join(LOCAL, "rust", "rustup", "toolchains", "*", "lib", "rustlib", MSVC_TRIPLE)))


def check_no_whitespace() -> None:
    """CFLAGS and RUSTFLAGS are split on spaces: a .lls path with one cannot work."""
    if re.search(r"\s", LOCAL):
        raise Fail(f"{LOCAL} contains whitespace: the window's build cannot work from there "
                   "(move the repo to a path without spaces)")


def fxc_paths() -> tuple[str, str]:
    return os.path.join(ROOT, "crates", "lls-ui", "fxc-shim", "fxc.c"), os.path.join(BIN, "fxc.exe")


def msvc_sdk_ready() -> bool:
    try:
        with open(os.path.join(LOCAL, "xwin", ".done")) as f:
            if f.read() != msvc_sdk_stamp():
                return False
    except OSError:
        return False
    src, exe = fxc_paths()
    return msvc_target_installed() and os.path.isfile(exe) and os.path.getmtime(exe) >= os.path.getmtime(src)


def rm_local_dir(path: str, name: str) -> None:
    """Removes LOCAL/<name> (xwin or xwin.tmp) and nothing else."""
    if name not in ("xwin", "xwin.tmp") or os.path.normpath(path) != os.path.normpath(os.path.join(LOCAL, name)):
        raise Fail(f"refusing to delete {path}")
    if os.path.isdir(path):
        shutil.rmtree(path)


def setup_msvc_sdk() -> None:
    """Windows x64, for `lls ui-build` (setup --dev): Microsoft's CRT + SDK through xwin into
    .lls/windows-x64/xwin, the MSVC rust target, and the fxc stand-in. Never part of setup_rust
    (CI runs that)."""
    if PLAT != "windows-x64":
        return
    cargo_exe = cargo()
    rustup = os.path.join(LOCAL, "rust", "cargo", "bin", "rustup" + EXE)
    if not cargo_exe or not os.path.isfile(rustup):
        raise Fail("no Rust in .lls (lls setup --dev)")
    check_no_whitespace()
    xwin = os.path.join(BIN, "xwin.exe")
    try:
        with open(xwin, "rb") as f:
            have = hashlib.sha256(f.read()).hexdigest() == XWIN_EXE_SHA
    except OSError:
        have = False
    if not have:
        extract(fetch(XWIN_URL, XWIN_SHA), XWIN_URL, ["xwin.exe"])
    out, tmp = os.path.join(LOCAL, "xwin"), os.path.join(LOCAL, "xwin.tmp")
    done = os.path.join(out, ".done")
    try:
        with open(done) as f:
            current = f.read() == msvc_sdk_stamp()
    except OSError:
        current = False
    if not current:
        say("the Microsoft CRT + Windows SDK (about 600 MB) are downloaded from Microsoft's servers by xwin")
        say(f"by going on you accept the Microsoft Software License Terms: {MSVC_LICENSE}")
        rm_local_dir(tmp, "xwin.tmp")
        cmd = [xwin, "--accept-license", "--cache-dir", os.path.join(LOCAL, "cache", "xwin"),
               "--timeout", "600s", "--http-retry", "3",
               "--manifest-version", "17", "--sdk-version", MSVC_SDK, "--crt-version", MSVC_CRT,
               "--arch", "x86_64", "splat", "--output", tmp]
        # the channel and package manifests are trusted through TLS only (xwin does not check the
        # .vsman's hash); the payloads are checked against the sha256 in it
        if subprocess.call(cmd, cwd=LOCAL):
            raise Fail("xwin failed")
        rm_local_dir(out, "xwin")
        os.replace(tmp, out)
        with open(done, "w") as f:
            f.write(msvc_sdk_stamp())
    env = rust_env()
    if not msvc_target_installed():
        if subprocess.call([rustup, "target", "add", MSVC_TRIPLE], env=env):
            raise Fail("rustup target add failed")
    src, exe = fxc_paths()
    if not os.path.isfile(exe) or os.path.getmtime(exe) < os.path.getmtime(src):
        gcc = os.path.join(mingw_bin(), "gcc" + EXE)
        if not os.path.isfile(gcc):
            raise Fail(f"no gcc in {mingw_bin()} (lls setup --dev)")
        os.makedirs(BIN, exist_ok=True)
        if subprocess.call([gcc, "-O2", "-s", "-static", src, "-o", exe + ".new"], env=env):
            raise Fail("building fxc.exe failed")
        os.replace(exe + ".new", exe)


def parse_ldconfig(text: str, arch: str) -> dict[str, str]:
    """`ldconfig -p` text -> {soname: path}, only the entries of this architecture label."""
    libs: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\S+) \(([^)]*)\) => (\S+)", line)
        if m and arch in [p.strip() for p in m.group(2).split(",")]:
            libs.setdefault(m.group(1), m.group(3))
    return libs


def ui_link_dir() -> tuple[str, str]:
    """Linux: a folder of libX.so -> the installed runtime libX.so.N (so no -dev packages are
    needed) and an empty one for pkg-config. Rebuilt on every build."""
    arch = {"linux-x64": "x86-64", "linux-arm64": "AArch64"}[PLAT]
    ldconfig = shutil.which("ldconfig") or next(
        (p for p in ("/sbin/ldconfig", "/usr/sbin/ldconfig") if os.path.isfile(p)), None)
    if not ldconfig:
        raise Fail("no ldconfig: cannot find libxkbcommon, libxkbcommon-x11 and libxcb")
    libs = parse_ldconfig(subprocess.run([ldconfig, "-p"], capture_output=True, text=True,
                                         check=False).stdout, arch)
    root = os.path.join(LOCAL, "ui-link")
    if os.path.isdir(root):
        shutil.rmtree(root)
    links, empty = os.path.join(root, "links"), os.path.join(root, "emptypc")
    os.makedirs(links)
    os.makedirs(empty)
    for base, soname in (("xkbcommon", "libxkbcommon.so.0"), ("xkbcommon-x11", "libxkbcommon-x11.so.0"),
                         ("xcb", "libxcb.so.1")):
        if soname not in libs:
            raise Fail(f"{soname} is not installed (the window needs it at run time too)")
        os.symlink(libs[soname], os.path.join(links, f"lib{base}.so"))
    return links, empty


def ui_env() -> dict:
    """rust_env() plus what GPUI needs: on Windows x64 the MSVC target with lld-link/clang-cl
    over the xwin folder, on Linux a link dir (no system -dev packages)."""
    if PLAT == "windows-x64" or PLAT.startswith("linux"):
        check_no_whitespace()
    env = rust_env()
    env["CARGO_TARGET_DIR"] = os.path.join(LOCAL, "cargo-target-ui")
    for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS"):
        env.pop(k, None)
    if PLAT == "windows-x64":
        mingw = mingw_bin()
        for tool in ("clang-cl", "lld-link", "llvm-lib"):
            if not os.path.isfile(os.path.join(mingw, tool + EXE)):
                raise Fail(f"no {tool}{EXE} in {mingw}: the WinLibs of lls setup --dev has it (LLS_MINGW?)")
        x = os.path.join(LOCAL, "xwin").replace("\\", "/")
        inc = " ".join(f"/imsvc {x}/{d}" for d in ("crt/include", "sdk/include/ucrt", "sdk/include/um",
                                                    "sdk/include/shared", "sdk/include/winrt"))
        t = MSVC_TRIPLE.replace("-", "_")
        env.update({
            f"CARGO_TARGET_{t.upper()}_LINKER": "lld-link",
            f"CARGO_TARGET_{t.upper()}_RUSTFLAGS":
                f"-Lnative={x}/crt/lib/x86_64 -Lnative={x}/sdk/lib/um/x86_64 -Lnative={x}/sdk/lib/ucrt/x86_64 "
                "-C target-feature=+crt-static -C link-arg=/ignore:4099",   # the CRT libs name a .pdb that is not here
            f"CC_{t}": "clang-cl", f"CXX_{t}": "clang-cl", f"AR_{t}": "llvm-lib",
            f"CFLAGS_{t}": inc, f"CXXFLAGS_{t}": inc,
            "GPUI_FXC_PATH": os.path.join(BIN, "fxc.exe"),
        })
    elif ARM_WIN:   # Visual Studio's build tools; a static CRT, as on x64
        env["RUSTFLAGS"] = "-C target-feature=+crt-static"
    elif PLAT.startswith("linux"):
        if not shutil.which("cc", path=env["PATH"]):
            raise Fail("no C compiler (cc): the window's build needs one (e.g. gcc)")
        links, empty = ui_link_dir()
        t = RUST_HOST[PLAT].replace("-", "_").upper()
        env[f"CARGO_TARGET_{t}_RUSTFLAGS"] = f"-L native={links}"
        env["PKG_CONFIG_LIBDIR"] = env["PKG_CONFIG_PATH"] = empty
    return env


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


# ---------------------------------------------------------------- setup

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


def soxr_wheel(spy: str) -> str:
    """The Windows ARM soxr wheel for the stems Python, in .lls/<platform>/cache/wheels: CI's
    from the project's releases, else built here."""
    d = os.path.join(LOCAL, "cache", "wheels")
    whl = os.path.join(d, f"soxr-{SOXR.partition('==')[2]}-cp312-abi3-win_arm64.whl")
    if os.path.isfile(whl):
        return whl
    os.makedirs(d, exist_ok=True)
    data = release_file(ARM_TAG, os.path.basename(whl))
    if data:
        with open(whl, "wb") as f:
            f.write(data)
        return whl
    say("no prebuilt soxr: building it (needs Visual Studio's build tools)")
    sdist = os.path.join(LOCAL, "cache", os.path.basename(SOXR_SDIST[0]))
    with open(sdist, "wb") as f:
        f.write(fetch(*SOXR_SDIST))
    uv("build", "-q", "--wheel", "--python", spy, "--out-dir", d, sdist)
    if not os.path.isfile(whl):
        raise Fail(f"the soxr build made no {os.path.basename(whl)}")
    return whl


def install_arm_stems(spy: str) -> None:
    """audio-separator on Windows ARM (see STEMS_ARM)."""
    uv("pip", "install", "-q", "--python", spy, "audio-separator==0.48.0", "--no-deps")
    uv("pip", "install", "-q", "--python", spy, soxr_wheel(spy))
    uv("pip", "install", "-q", "--python", spy, *STEMS_ARM)


def setup_stems(cloud: bool) -> None:
    if PLAT == "macos-x64" and not cloud:
        raise Fail("there is no torch for Intel Macs: separate elsewhere (lls setup --cloud, then "
                   "--separate-at FOLDER or LLS_SEPARATE_CMD)")
    sep, spy = os.path.join(LOCAL, "venv-sep"), venv_python("venv-sep")
    fresh = not os.path.isfile(spy)
    if fresh:
        uv("venv", "-q", "--python", SEP_PY, sep)
    if cloud:
        uv("pip", "install", "-q", "--python", spy, *STEMS_CLOUD)
        return
    variant, why = torch_variant()
    if PLAT == "macos-arm64":
        variant = "mps"                  # the only Mac wheel, whatever LLS_TORCH says
    say(f"torch {variant} ({why})")
    # CUDA and the CPU wheel share one package set; AMD and Intel another (no onnxruntime-gpu,
    # no triton-windows: it would shadow their own Triton): a switch builds the venv again
    family = "cuda" if variant.startswith("cu") or variant == "cpu" else variant
    mark = os.path.join(sep, "lls-torch-family")
    try:
        with open(mark) as f:
            old = f.read().strip()
    except OSError:                      # a new venv, or one from before AMD/Intel support
        old = family if fresh else "cuda"
    if old != family:
        say(f"stems python: {old} -> {family}, rebuilding it")
        try:
            shutil.rmtree(sep)
        except OSError as e:
            raise Fail(f"cannot replace {sep} ({e}): close whatever runs {CMD} (a sync, the GUI) "
                       f"and run {CMD} setup --stems again") from e
        uv("venv", "-q", "--python", SEP_PY, sep)
    if variant.startswith("amd-"):
        torch_req, index = AMD_WIN_TORCH, f"{AMD_INDEX}{variant[4:]}/"
    elif variant == "mps":   # macOS: the plain wheel has MPS, no local version
        torch_req, index = STEMS_TORCH, TORCH_INDEX + "cpu"
    else:   # the exact local version: another variant (new GPU or driver) switches wheel
        torch_req, index = f"{STEMS_TORCH}+{variant}", TORCH_INDEX + variant
    uv("pip", "install", "-q", "--python", spy, torch_req, "--index-url", index)
    if ARM_WIN:
        install_arm_stems(spy)
    else:
        uv("pip", "install", "-q", "--python", spy, *(STEMS if family == "cuda" else STEMS_OTHER))
    with open(mark, "w") as f:
        f.write(family)
    hsa = os.path.join(LOCAL, HSA_FILE)
    rocm = amd_linux_rocm() if variant.startswith("rocm") else None
    if rocm and rocm[1]:
        with open(hsa, "w") as f:
            f.write(rocm[1])
    elif os.path.isfile(hsa):
        os.remove(hsa)
    say("separation model")
    # stretch/separate.py --prepare fetches MODEL into DC_GPU_CACHE (else ~/.cache): here .lls/models
    if subprocess.call([spy, os.path.join(ROOT, "src", "losslesssync", "stretch", "separate.py"), "--prepare"],
                       env={**run_env(), "DC_GPU_CACHE": MODELS}, stdout=subprocess.DEVNULL):
        raise Fail("model download failed")


def setup(args: list[str]) -> int:
    if PACKAGED and "--dev" in args:
        need_repository()
    if "--cloud" in args or "--pc" in args:
        os.makedirs(LOCAL, exist_ok=True)
        with open(os.path.join(LOCAL, "mode"), "w") as f:
            f.write("cloud" if "--cloud" in args else "pc")
    cloud = mode() == "cloud"
    say(f"setting up {LOCAL} ({'cloud' if cloud else 'pc'})")
    t0 = t = time.monotonic()
    relocate()
    if time.monotonic() - t > 0.5:
        say(f"relocate: {time.monotonic() - t:.1f} s")
    steps = [("python + venv", setup_venv), ("ffmpeg", setup_ffmpeg)]
    if "--dev" in args:
        steps.append(("rust", setup_rust))
    steps.append(("lls-dsp", build_dsp if "--dev" in args else setup_dsp))
    if PACKAGED:
        steps = []   # they are in the bundle
    if "--stems" in args or cloud:
        steps.append(("stems python", lambda: setup_stems(cloud)))
    if "--dev" in args and PLAT == "windows-x64":   # last, so its failure blocks nothing; not part of
        steps.append(("msvc sdk (lls ui-build)", setup_msvc_sdk))   # setup_rust: CI runs that
    for name, fn in steps:
        say(name)
        t = time.monotonic()
        fn()
        say(f"{name}: {time.monotonic() - t:.1f} s")
    say(f"setup: {time.monotonic() - t0:.1f} s")
    return check()


def check() -> int:
    def ok(cond) -> str:
        return "yes" if cond else "no"
    vpy, spy = venv_python("venv"), venv_python("venv-sep")
    env = run_env()

    def out(cmd) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120, check=False)
            return (r.stdout.strip() or r.stderr.strip()).splitlines()[-1] if r.returncode == 0 else "error"
        except (OSError, subprocess.SubprocessError, IndexError):
            return "missing"
    print(f"platform    : {PLAT} ({mode()}), {LOCAL}")
    ver = "import sys, losslesssync; print(sys.version.split()[0], losslesssync.ROOT)"
    print(f"venv        : {out([vpy, '-c', ver]) if os.path.isfile(vpy) else 'missing'}"
          f"{'' if PACKAGED or venv_fresh() else ' (stale: lls setup)'}")
    print(f"ffmpeg      : {ok(os.path.isfile(os.path.join(BIN, 'ffmpeg' + EXE)))}, rubberband: {ok(has_rubberband())}")
    native = (out([vpy, "-c", "from losslesssync.stretch import native; print(native.dsp())"])
              if os.path.isfile(vpy) else "?")
    print(f"lls-dsp     : {native}" + ("" if PACKAGED else f" (sources dsp-{dsp_hash()})"))
    if shutil.which("nvidia-smi"):
        gpu = out(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    else:
        found = gpus()
        gpu = ("? (probe failed)" if found is None else
               ", ".join(n if v == "apple" else f"{v} {n or d}" for v, d, n in found) or "none")
    print(f"gpu         : {gpu}")
    sep = "missing"
    if os.path.isfile(spy):
        torch_ver = ("import torch; x = getattr(torch, 'xpu', None); print('torch', torch.__version__, "
                     "'cuda', torch.cuda.is_available(), 'xpu', bool(x and x.is_available()))")
        if PLAT.startswith("macos"):
            torch_ver = "import torch; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"
        sep = out([spy, "-c", torch_ver])
        if sep == "error":
            sep = "no torch (cloud helper)" if mode() == "cloud" else f"broken ({CMD} setup --stems)"
    print(f"stems python: {sep}")
    old_ui = not PACKAGED and ui_exe() and ui_stamp() != ui_asset()
    print(f"window      : {ok(ui_exe())}{' (older: lls gui)' if old_ui else ''}")
    print(f"cargo       : {cargo() or 'no'}")
    models = (", ".join(sorted(f for f in os.listdir(MODELS) if not f.startswith(".")))
              if os.path.isdir(MODELS) else "none")
    print(f"models      : {models}")
    return 0 if os.path.isfile(vpy) and has_rubberband() else 1


# ---------------------------------------------------------------- rclone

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


# ---------------------------------------------------------------- run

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


def lint() -> int:
    """The lock against pyproject.toml, ruff, then mypy against the project's venv (its numpy/scipy
    types)."""
    ensure()
    rc0 = uv("lock", "--check", "-q", "--project", ROOT, check=False)
    paths = [os.path.join(ROOT, d) for d in LINT_PATHS]
    cache = os.path.join(LOCAL, "cache")     # not the repo root
    rc = uv("tool", "run", "--isolated", RUFF, "check", "--cache-dir", os.path.join(cache, "ruff"),
            *paths, check=False)
    rc2 = uv("tool", "run", "--isolated", MYPY, "--config-file", os.path.join(ROOT, "pyproject.toml"),
             "--cache-dir", os.path.join(cache, "mypy"), "--python-executable", venv_python("venv"),
             *paths, check=False)
    return 1 if rc0 or rc or rc2 else 0


def ui_exe() -> str | None:
    """The native window (crates/lls-ui/, Rust + GPUI): `lls ui-build` puts it in .lls/<platform>/bin
    with a lls-ui.kind stamp (an older Slint build there has none and is not used)."""
    exe = os.path.join(BIN, "lls-ui" + EXE)
    try:
        with open(os.path.join(BIN, "lls-ui.kind")) as f:
            kind = f.readline().strip()
    except OSError:
        kind = ""
    return exe if kind == "gpui" and os.path.isfile(exe) else None


def ui_asset() -> str:
    """The CI build of the window for these crates/lls-ui/ sources, named by their hash
    (line endings normalised)."""
    h = hashlib.sha256()
    d = os.path.join(ROOT, "crates", "lls-ui")
    files = [os.path.join(d, f) for f in ("Cargo.toml", "Cargo.lock")]
    files += glob.glob(os.path.join(d, "src", "**", "*.rs"), recursive=True)
    for rel, p in sorted((os.path.relpath(p, d).replace(os.sep, "/"), p) for p in files):
        with open(p, "rb") as f:
            h.update(rel.encode() + b"\0" + f.read().replace(b"\r\n", b"\n") + b"\0")
    return f"lls-ui-{PLAT}-{h.hexdigest()[:12]}{EXE}"


def ui_stamp() -> str:
    """The crates/lls-ui/ sources (ui_asset) the window in bin/ was built from."""
    try:
        with open(os.path.join(BIN, "lls-ui.kind")) as f:
            return (f.read().split() + ["", ""])[1]
    except OSError:
        return ""


def setup_ui() -> str:
    """The native window of these crates/lls-ui/ sources from the project's releases, unless it is here. When
    they have none (changed sources, no network) the one in bin/ stays."""
    if PACKAGED:
        exe = ui_exe()
        if not exe:
            raise Fail("this package has no window: losslesssync help")
        return exe
    if not os.path.isdir(os.path.join(ROOT, "crates", "lls-ui")):
        raise Fail("this copy has no window (crates/lls-ui/), only the command line: lls help")
    asset, exe = ui_asset(), ui_exe()
    if exe and ui_stamp() == asset:
        return exe
    say("the window")
    data = release_file(UI_TAG, asset)
    if data:
        exe = os.path.join(BIN, "lls-ui" + EXE)
        os.makedirs(BIN, exist_ok=True)
        try:
            write_exe(exe, data)
        except OSError as e:
            raise Fail(f"cannot replace {exe} ({e}): close the LosslessSync window and run this again") from e
        with open(os.path.join(BIN, "lls-ui.kind"), "w") as f:
            f.write(f"gpui\n{asset}\n")
    elif not exe:
        raise Fail("cannot download the window: no network, or crates/lls-ui/ was changed here (lls setup --dev, then "
                   "lls ui-build, builds it). The command line does the same: lls help")
    else:
        say("no newer window to download: opening the one that is here")
    return exe


def ui_build(args: list[str]) -> int:
    """`lls ui-build [test|build] [cargo args]`: builds (or tests) the native window with this
    folder's Rust (lls setup --dev); a plain build also goes to bin/."""
    exe = cargo()
    if not exe:
        raise Fail("no cargo (lls setup --dev)")
    sub = "build"
    if args and args[0] in ("build", "test"):
        sub, args = args[0], args[1:]
    if PLAT == "windows-x64" and not msvc_sdk_ready():
        setup_msvc_sdk()
    env = ui_env()
    target = [] if ARM_WIN else ["--target", MSVC_TRIPLE if PLAT == "windows-x64" else RUST_HOST[PLAT]]
    manifest = os.path.join(ROOT, "crates", "lls-ui", "Cargo.toml")
    rc = subprocess.call([exe, sub, "--release", "--locked", "--manifest-path", manifest, *target, *args],
                         cwd=os.path.join(ROOT, "crates", "lls-ui"), env=env)
    plain = sub == "build" and all(a in ("-v", "-vv", "-q", "--verbose", "--quiet", "--offline") for a in args)
    built = os.path.join(env["CARGO_TARGET_DIR"], *target[1:], "release", UI_BIN + EXE)
    if rc == 0 and sub == "build":
        if plain:
            os.makedirs(BIN, exist_ok=True)
            dst = os.path.join(BIN, "lls-ui" + EXE)
            try:
                shutil.copy2(built, dst + ".new")
                os.replace(dst + ".new", dst)
            except OSError as e:
                if os.path.isfile(dst + ".new"):
                    os.remove(dst + ".new")
                raise Fail(f"cannot replace {dst} ({e}): close the LosslessSync window and run this again") from e
            with open(os.path.join(BIN, "lls-ui.kind"), "w") as f:
                f.write(f"gpui\n{ui_asset()}\n")
            say(f"native window: {dst}")
        else:
            say(f"extra options: bin/ left alone, the build is {built}")
    return rc


def vulkan_drivers(dirs: list[str]) -> str | None:
    """VK_ICD_FILENAMES for the window: the drivers without Mesa's software one, when that is older than 24.1
    (Vulkan header 278): on X11 it draws nothing in a window with transparency. OpenGL then takes its place where
    there is no GPU. None: leave the drivers alone."""
    good, bad = [], False
    for path in (os.path.join(d, n) for d in dirs if os.path.isdir(d) for n in sorted(os.listdir(d))):
        if path.endswith(".json"):
            try:
                with open(path, encoding="utf-8") as f:
                    old = int(json.load(f)["ICD"]["api_version"].split(".")[2]) < 278
            except (OSError, ValueError, LookupError, TypeError, AttributeError):
                old = False
            if old and os.path.basename(path).startswith("lvp_icd"):
                bad = True
            else:
                good.append(path)
    return (os.pathsep.join(good) or "/nonexistent") if bad else None


def gui(args: list[str]) -> int:
    """Opens the window, downloaded the first time (--get: only that)."""
    exe = setup_ui()
    if args == ["--get"]:
        return 0
    env = {**run_env(), "LLS_ROOT": ROOT}
    if PLAT.startswith("linux") and not (env.get("VK_ICD_FILENAMES") or env.get("VK_DRIVER_FILES")):
        drivers = vulkan_drivers([os.path.expanduser("~/.local/share/vulkan/icd.d"), "/etc/vulkan/icd.d",
                                  "/usr/local/share/vulkan/icd.d", "/usr/share/vulkan/icd.d"])
        if drivers:
            env["VK_ICD_FILENAMES"] = drivers
    rc = subprocess.call([exe], env=env)
    if rc == 127 and PLAT.startswith("linux"):
        raise Fail("the window needs the libraries libxkbcommon, libxkbcommon-x11 and libxcb of your system")
    return rc


def python(args: list[str]) -> int:
    ensure()
    return subprocess.call([venv_python("venv"), *args], env=run_env())


DEV_COMMANDS = ("test", "lint", "cargo", "ui-build", "setup-rust", "dsp-hash", "ui-asset", "dsp-asset")


def need_repository() -> None:
    raise Fail(f"that needs the repository: {GH}/Trick230/LosslessSync")


def help_text() -> str:
    doc = __doc__ or ""
    if not PACKAGED:
        return doc
    doc = re.sub(r" \(started by[^)]*\)| \[--dev\]|\n +lls (test|lint|cargo|ui-build)\b.*", "", doc)
    doc = re.sub(r"\nEverything the project.*?(?=\n--stems)", lambda m: f"\nData folder: {LLS}\n", doc, flags=re.S)
    return re.sub(r" --dev: Rust.*", "", doc, flags=re.S).replace("lls ", "losslesssync ")


def main(argv: list[str]) -> int:
    cmd, rest = (argv[0], argv[1:]) if argv else ("help", [])
    try:
        if cmd in ("help", "-h", "--help"):
            print(help_text())
            return 0
        if PACKAGED and cmd in DEV_COMMANDS:
            need_repository()
        if cmd == "setup":
            return setup(rest)
        if cmd == "check":
            relocate()
            return check()
        if cmd == "dsp-hash":
            print(dsp_hash())
            return 0
        if cmd == "setup-rust":              # CI: the Windows x64 toolchain of setup --dev
            setup_rust()
            return 0
        if cmd == "ui-asset":
            print(ui_asset())
            return 0
        if cmd == "dsp-asset":
            print(dsp_asset())
            return 0
        if cmd == "cargo":
            exe = cargo()
            if not exe:
                raise Fail("no cargo (lls setup --dev)")
            return subprocess.call([exe, *rest], cwd=os.path.join(ROOT, "crates", "lls-dsp"), env=rust_env())
        if cmd == "py":
            return python(rest)
        if cmd == "rclone":
            setup_rclone(argv)
            return subprocess.call([shutil.which("rclone") or "rclone", *rest], env=run_env())
        if cmd == "test":                    # tests/: LLS_CASES picks the synthetic cases
            setup_rclone(["rclone"])
            os.environ["LLS_CASES"] = rest[0] if rest else os.environ.get("LLS_CASES", "")
            return python(["-m", "unittest", "discover", "-v", "-s", os.path.join(ROOT, "tests")])
        if cmd == "lint":
            return lint()
        if cmd == "gui":
            return gui(rest)
        if cmd == "ui-build":
            return ui_build(rest)
        setup_rclone(argv)
        os.environ.setdefault("LLS_CONFIG", "1")   # sync and batch start from the saved options
        return python(["-m", "losslesssync", cmd, *rest])
    except Fail as e:
        say(f"ERROR: {e}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
