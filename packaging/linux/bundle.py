"""The files of a Linux package: OUT/losslesssync, self-contained (Python, ffmpeg, lls-dsp, the window).

usage (Linux checkout, after `./lls setup`, `./lls gui --get` and `./lls rclone version`):
    ./lls py packaging/linux/bundle.py OUT
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]
from launcher import common, dsp, programs  # noqa: E402
from losslesssync import __version__  # noqa: E402

PREFIX = "/usr/lib/losslesssync"   # where the native packages put it
RAW = "https://raw.githubusercontent.com"


def copy_python(dest: str) -> str:
    """uv's CPython, relocatable as it is, without what a package has no use for. Returns the source."""
    found = [d for d in glob.glob(os.path.join(common.LOCAL, "python", f"cpython-{common.PY}.*"))
             if not os.path.islink(d)]
    if not found:
        raise SystemExit(f"no CPython {common.PY} in {common.LOCAL}/python (./lls setup)")
    src = max(found, key=lambda d: [int(n) for n in re.findall(r"\d+", os.path.basename(d))])
    py = os.path.join(dest, "bundle", "python")
    shutil.copytree(src, py, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.a"))
    lib = f"lib/python{common.PY}"
    for pat in ("include", "share/man", "lib/pkgconfig", "lib/libtcl*", "lib/libtk*", "lib/tcl*", "lib/tk*",
                "lib/itcl*", "lib/thread*", f"{lib}/test", f"{lib}/idlelib", f"{lib}/tkinter", f"{lib}/turtledemo",
                f"{lib}/lib-dynload/_tkinter*"):
        for p in glob.glob(os.path.join(py, pat)):
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
    for p in glob.glob(os.path.join(py, "bin", "*")):   # scripts name the build machine in their shebang
        if not os.path.islink(p):
            with open(p, "rb") as f:
                script = f.read(2) == b"#!"
            if script:
                os.remove(p)
    for p in glob.glob(os.path.join(py, "bin", "*")):
        if not os.path.exists(p):
            os.remove(p)
    for p in glob.glob(os.path.join(py, lib, "_sysconfig*")):   # uv writes its install folder in these
        with open(p, "rb") as f:
            data = f.read()
        with open(p, "wb") as f:
            f.write(data.replace(src.encode(), f"{PREFIX}/bundle/python".encode()))
    for d, dirs, files in os.walk(py):
        for name in dirs + files:
            p = os.path.join(d, name)
            if os.path.islink(p) and os.path.isabs(os.readlink(p)):
                raise SystemExit(f"absolute link: {p} -> {os.readlink(p)}")
    return src


def install_packages(dest: str, src: str, tmp: str) -> str:
    """numpy and scipy as uv.lock has them, into the copied Python. Returns its site-packages."""
    sp = os.path.join(dest, "bundle", "python", "lib", f"python{common.PY}", "site-packages")
    req = os.path.join(tmp, "requirements.txt")
    common.uv("export", "-q", "--frozen", "--no-dev", "--no-emit-project", "--project", ROOT, "-o", req)
    common.uv("pip", "install", "-q", "--require-hashes", "--only-binary", ":all:", "--link-mode", "copy",
           "--python", os.path.join(src, "bin", f"python{common.PY}"), "--target", sp, "-r", req)
    shutil.rmtree(os.path.join(sp, "bin"), ignore_errors=True)
    if os.path.isfile(os.path.join(sp, ".lock")):
        os.remove(os.path.join(sp, ".lock"))
    for name in ("numpy", "scipy"):
        for p in glob.glob(os.path.join(sp, name, "**", "tests"), recursive=True):
            shutil.rmtree(p, ignore_errors=True)
    return sp


def copy_bin(dest: str) -> None:
    out = os.path.join(dest, "bundle", "bin")
    os.makedirs(out)
    for name in ("uv", "ffmpeg", "ffprobe", "rclone", "lls-ui", "lls-ui.kind"):
        p = os.path.join(common.BIN, name)
        if not os.path.isfile(p):
            raise SystemExit(f"no {p} (./lls setup, ./lls gui --get, ./lls rclone version)")
        shutil.copy2(p, os.path.join(out, name))
    # both kernels: setup keeps only the one for this machine's CPU
    for level in ("", "v3") if common.PLAT == "linux-x64" else ("",):
        asset = dsp.dsp_asset(level)
        data = common.release_file(f"dsp-{dsp.dsp_hash()}", asset)
        if not data:
            raise SystemExit(f"cannot download {asset} (dsp-{dsp.dsp_hash()}): has CI published it?")
        common.write_exe(os.path.join(out, "lls-dsp" + ("-" + level if level else "")), data)


def version_line(exe: str, arg: str) -> str:
    return subprocess.run([exe, arg], capture_output=True, text=True, check=True).stdout.splitlines()[0]


def fetch(url: str) -> bytes:
    """common.fetch, again when the server is busy."""
    for wait in (5, 15, 45):
        try:
            return common.fetch(url)
        except OSError as e:
            print(f"{url}: {e}", flush=True)
            time.sleep(wait)
    return common.fetch(url)


def licences(dest: str, sp: str) -> None:
    out = os.path.join(dest, "bundle", "licenses")
    os.makedirs(out)
    shutil.copy2(os.path.join(ROOT, "LICENSE"), os.path.join(out, "LosslessSync-LICENSE"))
    shutil.copy2(os.path.join(ROOT, "crates", "lls-ui", "LICENSE-APACHE"), os.path.join(out, "LICENSE-APACHE"))
    shutil.copy2(os.path.join(dest, "bundle", "python", "lib", f"python{common.PY}", "LICENSE.txt"),
                 os.path.join(out, "python-LICENSE.txt"))
    for info in glob.glob(os.path.join(sp, "*.dist-info")):
        name = os.path.basename(info).removesuffix(".dist-info")
        for d, _, files in os.walk(info):
            for file in files:
                if re.match(r"(?i)(licen[cs]e|copying|notice)", file) or "licenses" in d[len(info):]:
                    to = os.path.join(out, name, os.path.relpath(os.path.join(d, file), info))
                    os.makedirs(os.path.dirname(to), exist_ok=True)
                    shutil.copy2(os.path.join(d, file), to)

    bin_ = os.path.join(dest, "bundle", "bin")
    uv_v = version_line(os.path.join(bin_, "uv"), "--version").split()[1]
    for name, url in (("uv-LICENSE-MIT", f"{RAW}/astral-sh/uv/{uv_v}/LICENSE-MIT"),
                      ("rclone-COPYING", f"{RAW}/rclone/rclone/{programs.RCLONE_V}/COPYING")):
        with open(os.path.join(out, name), "wb") as f:
            f.write(fetch(url))
    for url in (programs.FFMPEG[common.PLAT][0], programs.FFMPEG[common.PLAT][2]):   # the archive setup downloaded
        archive = os.path.join(common.LOCAL, "cache", "downloads", os.path.basename(url))
        if os.path.isfile(archive):
            break
    else:
        raise SystemExit("the ffmpeg archive is not in the download cache (./lls setup)")
    with tarfile.open(archive) as t:
        member = next(m for m in t.getmembers() if m.name.endswith("/LICENSE.txt"))
        with open(os.path.join(out, "ffmpeg-LICENSE.txt"), "wb") as f:
            f.write(t.extractfile(member).read())   # type: ignore[union-attr]

    def crates(lock: str) -> dict[str, str]:
        with open(os.path.join(ROOT, lock), "rb") as f:
            return {p["name"]: p["version"] for p in tomllib.load(f)["package"] if "source" in p}

    pkgs = dict(os.path.basename(i).removesuffix(".dist-info").rsplit("-", 1)
                for i in glob.glob(os.path.join(sp, "*.dist-info")))
    ffmpeg = version_line(os.path.join(bin_, "ffmpeg"), "-version")
    lines = [
        f"LosslessSync {__version__} (MIT): {common.GH}/Trick230/LosslessSync",
        "This package also holds these programs, each under its own licence (texts beside this file):",
        "",
        f"- {ffmpeg}",
        f"  GPL-3.0-or-later, static build by BtbN: {common.GH}/BtbN/FFmpeg-Builds (build scripts);",
        f"  source: {common.GH}/FFmpeg/FFmpeg at the commit in the version above",
        f"- uv {uv_v}: MIT OR Apache-2.0, {common.GH}/astral-sh/uv",
        f"- {version_line(os.path.join(bin_, 'rclone'), 'version')}: MIT, {common.GH}/rclone/rclone",
        f"- {version_line(os.path.join(dest, 'bundle', 'python', 'bin', f'python{common.PY}'), '--version')}: PSF-2.0,",
        f"  build: {common.GH}/astral-sh/python-build-standalone",
        f"- numpy {pkgs['numpy']}: BSD-3-Clause, {common.GH}/numpy/numpy",
        f"- scipy {pkgs['scipy']}: BSD-3-Clause, {common.GH}/scipy/scipy",
        f"- the window (lls-ui): MIT AND Apache-2.0, built on GPUI (gpui {crates('crates/lls-ui/Cargo.lock')['gpui']},",
        f"  Apache-2.0, {common.GH}/zed-industries/zed); its other crates: crates/lls-ui/Cargo.lock in the source",
        "- lls-dsp (MIT), with these crates (sources on https://crates.io):",
        "  " + ", ".join(f"{n} {v}" for n, v in sorted(crates("crates/lls-dsp/Cargo.lock").items())),
    ]
    with open(os.path.join(out, "NOTICE.txt"), "w", encoding="utf-8", newline="\n") as notice:
        notice.write("\n".join(lines) + "\n")


def normalise(dest: str) -> None:
    for d, _dirs, files in os.walk(dest):
        os.chmod(d, 0o755)
        for name in files:
            p = os.path.join(d, name)
            if not os.path.islink(p):
                os.chmod(p, 0o755 if os.stat(p).st_mode & 0o111 else 0o644)


def check_glibc(dest: str) -> None:
    """No program or library may ask for a glibc newer than 2.35 (Ubuntu 22.04, Debian 12)."""
    for d, _dirs, files in os.walk(dest):
        for name in files:
            p = os.path.join(d, name)
            if os.path.islink(p):
                continue
            with open(p, "rb") as f:
                if f.read(4) != b"\x7fELF":
                    continue
                newest = max(map(int, re.findall(rb"GLIBC_2\.(\d+)", f.read())), default=0)
            if newest > 35:
                raise SystemExit(f"{p} needs glibc 2.{newest}: the packages promise 2.35")


def check(dest: str, tmp: str) -> None:
    """The bundle runs on its own: an empty environment and a data folder of its own."""
    env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "LLS_HOME": os.path.join(tmp, "data")}
    exe = os.path.join(dest, "lls")
    r = subprocess.run([exe, "check"], env=env, capture_output=True, text=True, check=False)
    print(r.stdout + r.stderr, flush=True)
    bin_ = os.path.join(dest, "bundle", "bin")
    if r.returncode or "window      : yes" not in r.stdout or f"lls-dsp     : {bin_}" not in r.stdout:
        raise SystemExit("the bundle's check failed")
    subprocess.run([exe, "py", "-c", "import numpy, scipy.fft, scipy.ndimage, scipy.signal"], env=env, check=True)
    subprocess.run([exe, "py", os.path.join(ROOT, "packaging", "linux", "kernels.py")], env=env, check=True)


def main() -> None:
    if len(sys.argv) != 2 or not common.PLAT.startswith("linux"):
        raise SystemExit(__doc__)
    dest = os.path.join(os.path.abspath(sys.argv[1]), "losslesssync")
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists")
    os.makedirs(dest)
    for rel in ("lls", "LICENSE", "uv.lock", "pyproject.toml"):
        shutil.copy2(os.path.join(ROOT, rel), os.path.join(dest, rel))
    os.chmod(os.path.join(dest, "lls"), 0o755)
    shutil.copytree(os.path.join(ROOT, "launcher"), os.path.join(dest, "launcher"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(ROOT, "src", "losslesssync"), os.path.join(dest, "src", "losslesssync"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    with tempfile.TemporaryDirectory() as tmp:
        src = copy_python(dest)
        sp = install_packages(dest, src, tmp)
        copy_bin(dest)
        licences(dest, sp)
        # path-independent .pyc: nothing is written into the installed package
        py = os.path.join(dest, "bundle", "python", "bin", f"python{common.PY}")
        compile_ = [py, "-m", "compileall", "-q", "-f", "-j", "0", "--invalidation-mode", "unchecked-hash",
                    "-s", dest, "-p", PREFIX]
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONNOUSERSITE": "1"}
        subprocess.run([*compile_, os.path.join(dest, "bundle", "python", "lib")], env=env, check=False)
        subprocess.run([*compile_, os.path.join(dest, "src"), os.path.join(dest, "launcher")],
                       env=env, check=True)
        normalise(dest)
        check_glibc(dest)
        check(dest, tmp)
    print(dest)


if __name__ == "__main__":
    main()
