"""The voice separation on another machine, both only talking through a shared folder (storage.py).

    python -m losslesssync.app.worker serve QUEUE [--idle MIN]    the machine with the GPU
    python -m losslesssync.app.worker ask QUEUE IN OUT MODEL      the other: IN's vocals into OUT

A job is ID.flac and then ID.json; the answer ID.vocals.flac and then ID.done, or ID.failed. Who
asked deletes them all. Runs in the separation's Python (no scipy): only light imports here."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import time

from .. import CMD
from ..stretch import ext
from .storage import CLAIMS, Claim, Folder, StorageError, claim_id, others

POLL_S = 5.0
UNTAKEN_S = 3600.0      # a job no worker took in this long is given up
TRIES_S = 600.0         # how long the storage may be out of reach
LEFT_S = 7 * 86400.0    # files of jobs nobody came back for
_OURS = re.compile(r"[0-9a-f]{16}\.(flac|json|vocals\.flac|done|failed)")
_MODEL = re.compile(r"[\w+-][\w.+ -]*\.(ckpt|pth|onnx|th|safetensors)")   # a file's name, never a path


def digest(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def note(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Patient:
    """Listings that outlast a storage that is away for a while."""

    def __init__(self, folder: Folder):
        self.folder, self.since = folder, 0.0

    def list(self) -> dict[str, float] | None:
        try:
            got = self.folder.list(missing_ok=True)
            self.since = 0.0
            return got
        except StorageError as e:
            self.since = self.since or time.monotonic()
            if time.monotonic() - self.since > TRIES_S:
                raise
            note(f"{e}; trying again")
            return None


def ask(queue: str, src: str, out: str, model: str) -> None:
    folder, job = Folder(queue), secrets.token_hex(8)
    claims, there = folder.folder(CLAIMS), Patient(folder)
    try:
        folder.put(src, f"{job}.flac")
        folder.write(f"{job}.json", json.dumps({"model": model, "sha256": digest(src)}))
        note(f"waiting for a worker at {folder}")
        since, looked, taken = time.monotonic(), time.monotonic(), False
        while True:
            time.sleep(POLL_S)
            got = there.list()
            if got is None:
                continue
            for end in ("done", "failed"):
                if f"{job}.{end}" in got:
                    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out))) as d:
                        with open(folder.get(f"{job}.{end}", os.path.join(d, "answer")), encoding="utf-8") as f:
                            answer = json.load(f)
                        if end == "failed":
                            raise StorageError(f"the worker could not separate it: {answer['error']}")
                        # an older worker answers a music model's stem as if it were the voice
                        if answer.get("stem") != "vocals":
                            raise StorageError("the worker runs an older LosslessSync: update and restart it")
                        voice = folder.get(f"{job}.vocals.flac", os.path.join(d, "vocals.flac"))
                        if digest(voice) != answer["sha256"]:
                            raise StorageError("the voice did not arrive whole")
                        os.replace(voice, out)
                    return
            if time.monotonic() - looked < 60:
                continue
            looked = time.monotonic()
            with contextlib.suppress(StorageError):
                if others(claims, claim_id(job)):
                    since = looked
                    if not taken:
                        note("a worker has it")
                    taken = True
            if looked - since > UNTAKEN_S:
                raise StorageError(f"no worker at {folder} (on the machine with the GPU: {CMD} worker {folder})")
    finally:
        for end in ("json", "flac", "vocals.flac", "done", "failed"):
            with contextlib.suppress(StorageError):
                folder.drop(f"{job}.{end}")


def separate(src: str, out: str, model: str, models: str) -> None:
    """What stretch/separate.py does, the model kept for the next job."""
    import soundfile as sf
    wav, g = out + ".wav", ext.gain24(src)
    ext.separate(src, wav, "-", model, models, say=lambda _: None, keep_model=True)
    v, sr = sf.read(wav, dtype="float32", always_2d=True)
    os.remove(wav)
    ext.write24(out, v * g if g != 1.0 else v, sr)


def serve(queue: str, idle_min: float = 0.0, models: str = "") -> None:
    """Separates what arrives until it is stopped, or nothing came for idle_min minutes."""
    from .. import MODELS
    os.environ.pop("LLS_ENV", None)          # here is where it is separated
    os.environ.pop("LLS_GPU_FALLBACK", None)
    folder = Folder(queue)
    there = Patient(folder)
    for name, t in (there.list() or {}).items():
        if _OURS.fullmatch(name) and time.time() - t > LEFT_S:
            folder.drop(name)
    note(f"waiting for work at {folder} (Ctrl+C stops)")
    last = time.monotonic()
    while True:
        got = there.list() or {}
        jobs = sorted((t, n[:-5]) for n, t in got.items() if _OURS.fullmatch(n) and n.endswith(".json"))
        worked = False
        for _, job in jobs:
            if f"{job}.done" in got or f"{job}.failed" in got:
                continue
            try:
                worked |= one(folder, job, models or MODELS)
            except StorageError as e:         # the job stays for the next look, or another worker
                note(f"{job}: {e}")
        if worked:
            last = time.monotonic()
        elif idle_min and time.monotonic() - last > idle_min * 60:
            note(f"nothing to do for {idle_min:g} min")
            return
        else:
            time.sleep(POLL_S)


def one(folder: Folder, job: str, models: str) -> bool:
    """One job, unless another worker has it or it is gone."""
    claim = Claim(folder, job)
    if not claim.take():
        return False
    try:
        got = folder.list()
        if f"{job}.json" not in got or f"{job}.done" in got or f"{job}.failed" in got:
            return False
        t0 = time.monotonic()
        note(f"{job}: separating")
        with tempfile.TemporaryDirectory(prefix="lls-worker-") as d:
            src, out = os.path.join(d, "in.flac"), os.path.join(d, "vocals.flac")
            with open(folder.get(f"{job}.json", os.path.join(d, "job")), encoding="utf-8") as f:
                asked = json.load(f)
            folder.get(f"{job}.flac", src)
            try:
                if not _MODEL.fullmatch(str(asked["model"])):
                    raise ValueError("not a model's name")
                if digest(src) != asked["sha256"]:
                    raise ValueError("the audio did not arrive whole")
                separate(src, out, asked["model"], models)
            except Exception as e:
                note(f"{job}: failed: {type(e).__name__}: {e}")
                folder.write(f"{job}.failed", json.dumps({"error": f"{type(e).__name__}: {e}"[:500]}))
                return True
            folder.put(out, f"{job}.vocals.flac")
            folder.write(f"{job}.done", json.dumps({"sha256": digest(out), "stem": "vocals"}))
        note(f"{job}: done in {time.monotonic() - t0:.0f} s")
        return True
    finally:
        claim.drop()


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["serve"] and len(argv) in (2, 4):
            serve(argv[1], float(argv[3]) if len(argv) == 4 else 0.0)
        elif argv[:1] == ["ask"] and len(argv) == 5:
            ask(*argv[1:])
        else:
            print(__doc__, file=sys.stderr)
            return 2
    except StorageError as e:
        note(f"error: {e}")
        return 1
    except KeyboardInterrupt:
        note("stopped")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
