"""Rust for lls-dsp and the window: rustup, MinGW and Microsoft's CRT + SDK."""
from __future__ import annotations

import glob
import hashlib
import io
import os
import re
import shutil
import subprocess
import zipfile

from launcher.common import EXE, GH, PLAT, ROOT, WIN, Fail, extract, fetch, say
from losslesssync import BIN, LOCAL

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
RUST_HOST = {"windows-x64": "x86_64-pc-windows-gnu", "windows-arm64": "aarch64-pc-windows-msvc",
             "linux-x64": "x86_64-unknown-linux-gnu", "linux-arm64": "aarch64-unknown-linux-gnu",
             "macos-arm64": "aarch64-apple-darwin", "macos-x64": "x86_64-apple-darwin"}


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
