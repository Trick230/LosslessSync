"""Folders that are somewhere else: whatever rclone reaches, written REMOTE:path, and folders that
several machines work on at once. Standard library only: the separation's Python runs this too."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from typing import IO

from .. import CMD, LOCAL

SETTLE_S = 5.0          # a new claim is looked at again after this
BEAT_S = 300.0          # how often a held claim is written again
STALE_S = 1800.0        # one not written for this long belongs to a machine that is gone
TRIES = 8               # to claim a job
CLAIMS = ".claims"
HELD = os.path.join(LOCAL, "cache", "claims")
_REMOTE = re.compile(r"(:[\w-]+|[\w.+@][\w.+@ -]*[\w.+@-])(,[^/\\]*)?:")   # a drive letter is no remote


class StorageError(RuntimeError):
    pass


def is_remote(path: str | None) -> bool:
    return bool(path and _REMOTE.match(path))


def rclone(*args: str, text: str | None = None, missing_ok: bool = False) -> str | None:
    """rclone's output; None for something that is not there, when that is no error."""
    exe = shutil.which("rclone")
    if not exe:
        raise StorageError(f"rclone is not here: run this through the {CMD} launcher, or `{CMD} rclone version` once")
    r = subprocess.run([exe, *args], input=text, stdin=None if text is not None else subprocess.DEVNULL,
                       capture_output=True, encoding="utf-8", errors="replace", check=False)
    if r.returncode == 0:
        return r.stdout
    if missing_ok and r.returncode in (3, 4):      # no such directory, no such file
        return None
    said = [x for x in r.stderr.strip().splitlines() if x.strip()]
    why = said[-1][-300:] if said else f"failed ({r.returncode})"      # the cause is at the end
    raise StorageError(f"rclone {args[0]}: {why}")


def split(path: str) -> tuple[str, str]:
    """A file's folder and name; a remote path may come joined the Windows way."""
    if not is_remote(path):
        return os.path.split(os.path.abspath(path))
    path = path.replace("\\", "/")
    at = max(path.rfind("/"), path.find(":"))
    return path[:at + 1] if path[at] == ":" else path[:at], path[at + 1:]


class Reach:
    """Remote files that ffmpeg and ffprobe can open where they are, reading only what they need:
    rclone serves their folders to this machine alone, under a name nobody else knows."""

    def __init__(self) -> None:
        self.up: dict[str, tuple[subprocess.Popen, str]] = {}
        self.lock = threading.Lock()

    def __enter__(self) -> Reach:
        # never through a proxy
        os.environ["no_proxy"] = ",".join(x for x in (os.environ.get("no_proxy"), "127.0.0.1") if x)
        return self

    def __exit__(self, *_) -> None:
        for p, _url in self.up.values():
            p.kill()
            p.wait()
            if p.stderr:
                p.stderr.close()

    def __call__(self, path: str) -> str:
        """What to open for this file; one of this machine is its own path."""
        if not is_remote(path):
            return path
        folder, name = split(path)
        with self.lock:
            if folder not in self.up:
                self.up[folder] = self._serve(folder)
        return self.up[folder][1] + urllib.parse.quote(name)

    @staticmethod
    def _serve(folder: str) -> tuple[subprocess.Popen, str]:
        p = subprocess.Popen(["rclone", "serve", "http", folder, "--addr", "127.0.0.1:0", "--read-only",
                              "--baseurl", secrets.token_hex(16)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             encoding="utf-8", errors="replace")
        assert p.stderr
        last = ""
        for line in p.stderr:
            if m := re.search(r"started on \[(http://[^]]+)\]", line):
                # read on, or a full pipe would stop it
                threading.Thread(target=lambda: [None for _ in p.stderr or ()], daemon=True).start()
                return p, m[1]
            last = line.strip() or last
        p.wait()
        raise StorageError(f"rclone serve: {last[-300:]}")


class Folder:
    """A folder by its name in rclone's terms; one of this machine is a path like any other."""

    def __init__(self, path: str):
        self.path = path.replace("\\", "/") if is_remote(path) else os.path.abspath(path)

    def __str__(self) -> str:
        return self.path

    def file(self, name: str) -> str:
        return self.path + ("" if self.path.endswith((":", "/")) else "/") + name

    def folder(self, name: str) -> Folder:
        return Folder(self.file(name))

    def list(self, missing_ok: bool = False) -> dict[str, float]:
        """{name: when it was written} of the files right inside."""
        got = rclone("lsjson", "--files-only", "--no-mimetype", self.path, missing_ok=True)
        if got is None and not missing_ok:
            raise StorageError(f"no such folder: {self}")
        return {f["Name"]: _when(f.get("ModTime", "")) for f in json.loads(got or "[]")}

    def get(self, name: str, to: str) -> str:
        rclone("copyto", self.file(name), to)
        if not os.path.isfile(to):
            raise StorageError(f"{self.file(name)} did not arrive")
        return to

    def put(self, path: str, name: str) -> None:
        rclone("copyto", path, self.file(name))

    def write(self, name: str, text: str) -> None:
        rclone("rcat", self.file(name), text=text)

    def drop(self, name: str) -> None:
        rclone("deletefile", self.file(name), missing_ok=True)


def _when(text: str) -> float:
    try:      # Python 3.11 reads at most microseconds
        return datetime.datetime.fromisoformat(re.sub(r"(\.\d{6})\d+", r"\1", text)).timestamp()
    except ValueError:
        return 0.0


def hold(path: str) -> IO[bytes] | None:
    """The file open and locked, until it is closed or this process ends; None: another holds it."""
    f = open(path, "a+b")   # noqa: SIM115
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


class Claim:
    """One job of a shared folder, held by one machine: a small file in .claims, written again
    while it is held. No storage gives a lock, so a machine writes its claim, waits and looks: of
    several, the lowest name keeps it. One whose writing took long may have been missed by a machine
    that looked meanwhile, so it gives way to any it sees, whatever the names. A claim of a machine
    that died ends by itself (STALE_S); one of this machine at once, by its file in HELD, which is
    locked while its process lives."""

    def __init__(self, folder: Folder, job: str):
        self.claims = folder.folder(CLAIMS)
        self.job = claim_id(job)
        self.name = f"{self.job}.{secrets.token_hex(8)}"
        self.here = os.path.join(HELD, self.name)
        self.lock: IO[bytes] | None = None
        self.over = threading.Event()
        self.beat = threading.Thread(target=self._beat, daemon=True)

    def _others(self) -> list[str]:
        out = []
        for n in others(self.claims, self.job, self.name):
            path = os.path.join(HELD, n)
            left = hold(path) if os.path.isfile(path) else None
            if left:       # its process was killed
                self.claims.drop(n)
                left.close()
                _remove(path)
            else:
                out.append(n)
        return out

    def take(self) -> bool:
        os.makedirs(HELD, exist_ok=True)
        for e in os.scandir(HELD):      # of killed ones whose claims ended long ago
            if time.time() - e.stat().st_mtime > 2 * STALE_S and (left := hold(e.path)):
                left.close()
                _remove(e.path)
        self.lock = hold(self.here)
        got = False
        try:
            got = self._take()
        finally:
            if not got:
                self._let_go()
        return got

    def _let_go(self) -> None:
        if self.lock:
            self.lock.close()
            self.lock = None
            _remove(self.here)

    def _take(self) -> bool:
        for _ in range(TRIES):
            t0 = time.monotonic()
            if self._others():
                return False
            try:
                self.claims.write(self.name, "held")
                took = time.monotonic() - t0
                quick = took < SETTLE_S / 2 or SETTLE_S == 0
                time.sleep(SETTLE_S)
                listed = self.claims.list(missing_ok=True)
                # not there: Google Drive can hold two folders of one name, made at the same time, and
                # shows one of them
                shown = self.name in listed
                seen = live(listed, self.job, self.name)
                if shown and (not seen or quick and all(self.name < o for o in seen)):
                    self.beat.start()
                    return True
            except BaseException:
                with contextlib.suppress(StorageError):
                    self.claims.drop(self.name)
                raise
            self.claims.drop(self.name)
            if quick and shown:
                return False
            time.sleep(took * secrets.randbelow(1000) / 250)     # so that two slow ones part
        raise StorageError(f"{self.claims} does not keep what is written there")

    def _beat(self) -> None:
        while not self.over.wait(BEAT_S):
            with contextlib.suppress(StorageError):    # the next one may pass; STALE_S is several
                self.claims.write(self.name, "held")

    def drop(self) -> None:
        self.over.set()
        if self.beat.is_alive():
            self.beat.join(30)       # a beat being written would bring it back
        with contextlib.suppress(StorageError):
            self.claims.drop(self.name)
        self._let_go()


def _remove(path: str) -> None:
    with contextlib.suppress(OSError):
        os.remove(path)


def claim_id(job: str) -> str:
    return hashlib.sha256(job.encode()).hexdigest()[:20]


def live(listed: dict[str, float], job: str, mine: str = "") -> list[str]:
    now = time.time()
    return [n for n, t in listed.items() if n.startswith(job + ".") and n != mine and now - t < STALE_S]


def others(claims: Folder, job: str, mine: str = "") -> list[str]:
    """The live claims on a job that are not this one."""
    return live(claims.list(missing_ok=True), job, mine)
