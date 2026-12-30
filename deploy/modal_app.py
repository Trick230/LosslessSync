"""LosslessSync on Modal (https://modal.com), on a GPU.

    pip install modal && modal setup                      once
    modal volume create losslesssync                      once
    modal volume put losslesssync ./season1 season1       files up
    modal run deploy/modal_app.py::main --args "batch --ref-dir season1/refs --src-dir season1/dubs --out-dir synced"
    modal volume get losslesssync synced .                results down

--args is any `lls` command; its paths are inside the volume. LLS_MODAL_GPU picks the GPU (default T4).

Or sync on your own machine and send only the voice separation to Modal, after
`lls setup --cloud`, with this line in .env:

    LLS_SEPARATE_CMD=modal run deploy/modal_app.py::separate --src {in} --out {out} --model {model}
"""
from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
GPU = os.environ.get("LLS_MODAL_GPU", "T4")

app = modal.App("losslesssync")
data = modal.Volume.from_name("losslesssync", create_if_missing=True)
image = modal.Image.debian_slim().apt_install("ca-certificates", "curl")
if modal.is_local():   # inside the container this file is imported again, without the repo around it
    # only what the program runs from: no media, no .env
    for name in ("src", "launcher", "crates/lls-dsp"):
        image = image.add_local_dir(ROOT / name, f"/app/{name}", copy=True, ignore=["**/__pycache__", "**/target"])
    for name in ("lls", "pyproject.toml", "uv.lock", "README.md", "LICENSE"):
        image = image.add_local_file(ROOT / name, f"/app/{name}", copy=True)
    # cu126 runs on every NVIDIA GPU up to the RTX 40 series, cu130 on the RTX 20 series and later
    torch = os.environ.get("LLS_TORCH", "cu126")
    image = image.run_commands(f"cd /app && LLS_TORCH={torch} sh ./lls setup --stems")


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=6 * 3600, volumes={"/data": data})
def lls(args: list[str]) -> int:
    rc = subprocess.call(["sh", "/app/lls", *args], cwd="/data")
    data.commit()
    return rc


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=3600)
def vocals(flac: bytes, model: str) -> bytes:
    os.makedirs("/tmp/in", exist_ok=True)
    os.makedirs("/tmp/out", exist_ok=True)
    Path("/tmp/in/src.flac").write_bytes(flac)
    python = next(Path("/app/.lls").glob("*/venv-sep/bin/python"))
    subprocess.run([python, "/app/src/losslesssync/stretch/separate.py", "/tmp/in", "/tmp/out", "--model", model],
                   check=True, env={**os.environ, "PYTHONPATH": "/app/src", "DC_GPU_CACHE": "/app/.lls/models"})
    return Path("/tmp/out/vocals.flac").read_bytes()


@app.local_entrypoint()
def main(args: str) -> None:
    if rc := lls.remote(shlex.split(args)):
        raise SystemExit(rc)


@app.local_entrypoint()
def separate(src: str, out: str, model: str = "melband_roformer_inst_v1e_plus.ckpt") -> None:
    Path(out).write_bytes(vocals.remote(Path(src).read_bytes(), model))
