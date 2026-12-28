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

import os
import re
import shutil
import subprocess
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
sys.path[1:1] = [os.path.join(sys.path[0], "src")]
from launcher.common import (  # noqa: E402
    EXE,
    GH,
    PLAT,
    ROOT,
    Fail,
    mode,
    run_env,
    say,
    uv,
)
from launcher.dsp import build_dsp, dsp_asset, dsp_hash, setup_dsp  # noqa: E402
from launcher.gpu import gpus  # noqa: E402
from launcher.programs import has_rubberband, setup_ffmpeg, setup_rclone  # noqa: E402
from launcher.rust import cargo, rust_env, setup_msvc_sdk, setup_rust  # noqa: E402
from launcher.stems import setup_stems  # noqa: E402
from launcher.venv import ensure, relocate, setup_venv, venv_fresh  # noqa: E402
from launcher.window import gui, ui_asset, ui_build, ui_exe, ui_stamp  # noqa: E402
from losslesssync import BIN, CMD, LLS, LOCAL, MODELS, PACKAGED, venv_python  # noqa: E402

RUFF, MYPY = "ruff==0.17.6", "mypy==2.4.1"   # `lls lint`; settings in pyproject.toml
LINT_PATHS = ["src", "launcher", "tools", "tests", "deploy", "packaging"]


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
