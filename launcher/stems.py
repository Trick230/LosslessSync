"""The stems Python (torch, audio-separator) and its model."""
from __future__ import annotations

import os
import shutil
import subprocess

from launcher.common import (
    ARM_WIN,
    HSA_FILE,
    PLAT,
    ROOT,
    WIN,
    Fail,
    fetch,
    release_file,
    run_env,
    say,
    uv,
)
from launcher.gpu import AMD_WIN_TORCH, amd_linux_rocm, torch_variant
from losslesssync import CMD, LOCAL, MODELS, venv_python

SEP_PY = "3.12" if ARM_WIN else "3.11"   # the stems Python (torch, audio-separator); numba has
                                         # no Windows ARM wheel for 3.11
MODEL = "melband_roformer_inst_v1e_plus.ckpt"
STEMS_TORCH = "torch==2.14.1"     # variant from torch_variant(): cu132, cu130, cu126, xpu,
TORCH_INDEX = "https://download.pytorch.org/whl/"   # rocm7.2 (Linux) or cpu; amd-* below
# AMD's own Windows wheels (one index per GPU family); their newest torch is older than ours
AMD_INDEX = "https://repo.amd.com/rocm/whl/"
STEMS_COMMON = ["python-stretch==0.3.1", "soundfile==0.14.0", "soxr==1.1.0"]
# CUDA (and the CPU wheel, as before): onnxruntime-gpu, and Triton for torch.compile on Windows
STEMS = ["audio-separator[gpu]==0.48.0", *STEMS_COMMON] + (["triton-windows==3.9.0.post30"] if WIN else [])
# AMD and Intel: the CPU onnxruntime (audio-separator imports it); their torch brings its own
# Triton when it has one (triton-rocm, pytorch-triton-xpu)
STEMS_OTHER = ["audio-separator[cpu]==0.48.0", *STEMS_COMMON]
# Windows ARM: the CPU torch, and only what the RoFormer path of audio-separator imports (installed
# without its dependencies): diffq-fixed, samplerate and python-stretch have no ARM wheels. soxr has
# none either: CI builds it (.github/workflows/windows-arm.yml). librosa 1 no longer brings audioread,
# which audio-separator imports. numba (from librosa) has a floor: with a numpy too new for it, uv
# falls back to a years-old one that does not build
STEMS_ARM = ["onnxruntime", "numpy>=2", "numba>=0.62", "scipy>=1.13,<2", "librosa>=0.10,<1",
             "soundfile==0.14.0",
             "beartype>=0.18.5,<0.19", "einops>=0.7", "ml_collections", "packaging", "pydub>=0.25",
             "pyyaml", "requests>=2", "rotary-embedding-torch>=0.6.1,<0.7", "six>=1.16", "tqdm"]
SOXR = "soxr==1.1.0"
SOXR_SDIST = ("https://files.pythonhosted.org/packages/ed/11/27cebce4a108f77afea7c80545115536b45e3f11ebfb914f638fdd9ba847/"
              "soxr-1.1.0.tar.gz", "9f228ae21c78fa9359ca98d8a5e8e91f30639e438e574133dace62c5b5309e44")
ARM_TAG = "windows-arm"
STEMS_CLOUD = (["numpy", "soundfile==0.14.0"] if ARM_WIN else   # soxr: local separation only
               ["numpy", "python-stretch==0.3.1", "soundfile==0.14.0", SOXR])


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
