"""GPU probing and the torch build for this machine."""
from __future__ import annotations

import os
import re
import shutil
import subprocess

from launcher.common import PLAT, WIN, Fail

NVIDIA_VERSION = ("/sys/module/nvidia/version", "/proc/driver/nvidia/version")
AMD_WIN_TORCH = "torch==2.11.0"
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
