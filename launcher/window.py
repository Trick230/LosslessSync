"""The native window: download or build, and start it."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess

from launcher.common import ARM_WIN, EXE, PLAT, ROOT, Fail, release_file, run_env, say, write_exe
from launcher.rust import (
    MSVC_TRIPLE,
    RUST_HOST,
    cargo,
    check_no_whitespace,
    mingw_bin,
    msvc_sdk_ready,
    rust_env,
    setup_msvc_sdk,
)
from losslesssync import BIN, LOCAL, PACKAGED

UI_BIN = "lls-ui"          # the crate's binary; copied to bin/lls-ui
UI_TAG = "window"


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
