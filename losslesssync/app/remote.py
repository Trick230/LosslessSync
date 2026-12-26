"""A batch over folders that are somewhere else, or that several machines share (storage.py): an
episode at a time is fetched, synced as `batch` does, sent, and deleted here."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
import time

from .. import LLS
from ..audio import media
from ..sync.pipeline import Options
from . import report_html
from .batch import (
    _natural,
    batch,
    episode_html,
    episode_key,
    first_line,
    needs_check,
    pair_files,
    result_line,
    summarize,
    table,
)
from .listen import accept
from .storage import Claim, Folder, StorageError, rclone

CACHE = os.path.join(LLS, "media-cache")
LEFT_S = 86400.0      # what a killed run left here goes after this


@contextlib.contextmanager
def workdir():
    """A folder of its own in the media cache, deleted at the end, with those of dead runs."""
    os.makedirs(CACHE, exist_ok=True)
    with os.scandir(CACHE) as d:
        old = [e.path for e in d if e.name.startswith("job-") and e.is_dir(follow_symlinks=False)
               and time.time() - e.stat().st_mtime > LEFT_S]
    for p in old:
        shutil.rmtree(p, ignore_errors=True)
    path = tempfile.mkdtemp(prefix="job-", dir=CACHE)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def run(ref_dir: str, src_dir: str, out_dir: str, opt: Options, fmt: str = "flac",
        ref_glob: str | None = None, src_glob: str | None = None, overwrite: bool = False, mux: bool = False,
        track_map: dict | None = None, dry_run: bool = False, only=None, log_fn=print, progress=None,
        stop_asked=None, skip=None, check_p95_ms: float = 2.0) -> dict:
    """batch() for these folders. The episodes another machine has are left to it."""
    refs, srcs, outs = Folder(ref_dir), Folder(src_dir), Folder(out_dir)
    same = str(refs) == str(srcs)
    files = {"refs": list(refs.list())}
    files["srcs"] = files["refs"] if same else list(srcs.list())
    pairs, warn = pair_files("refs", "refs" if same else "srcs", ref_glob, src_glob, files)
    if only is not None:
        keys = only([p[0] for p in pairs])
        pairs = [p for p in pairs if p[0] in keys]
    for w in warn:
        log_fn(f"warning: {w}")
    log_fn(f"{len(pairs)} episode(s)")
    jobs = [(k, os.path.basename(r), os.path.basename(s)) for k, r, s in pairs]
    for k, r, s in jobs:
        log_fn(f"  {k:<8} {r}  <-  {s}")
    if dry_run:
        return {"episodes": [], "warnings": warn}

    def stem(src: str) -> str:
        return os.path.splitext(src)[0] + "_synced"

    def there(src: str, listed) -> bool:
        return f"{stem(src)}.{fmt}" in listed and f"{stem(src)}.json" in listed
    t0 = time.time()
    failed: dict[str, dict] = {}
    listed = outs.list(missing_ok=True)
    todo = [j for j in jobs if overwrite or not there(j[2], listed)]
    if len(todo) < len(jobs):
        log_fn(f"{len(jobs) - len(todo)} already done")
    elsewhere = n = 0
    with workdir() as here:
        for i, (k, ref, src) in enumerate(todo):
            if stop_asked and stop_asked():
                break

            def say(f: float, label: str, i=i, k=k) -> None:
                if progress:
                    progress((i + f) / len(todo), label if label.startswith(f"{k} ") else f"{k} {label}")
            say(0, "start")
            claim = Claim(outs, stem(src))
            try:
                if not claim.take():
                    log_fn(f"{k} is being done by another machine")
                    elsewhere += 1
                    continue
            except StorageError as e:
                failed[k] = _failure(outs, k, ref, src, stem(src), fmt, str(e))
                log_fn(f"{k} error {e}")
                continue
            work = os.path.join(here, "episode")
            t = time.time()
            try:
                if not overwrite and there(src, outs.list(missing_ok=True)):   # done since
                    continue
                log_fn(f"syncing {k} ...")
                os.makedirs(os.path.join(work, "in"))
                got = []
                for folder, name in ((refs, ref), (srcs, src)):
                    say(0, "fetch")
                    got.append(folder.get(name, os.path.join(work, "in", name)))
                out = os.path.join(work, "out")
                # one asked for during the download is not lost: batch() forgets what came before it
                if skip and skip():
                    log_fn(f"{k} skipped")
                    continue
                done = batch("", "", out, opt, fmt=fmt, mux=mux, track_map=track_map, check_p95_ms=check_p95_ms,
                          given=[(k, got[0], got[1], True)], log_fn=_warnings(log_fn), progress=say, skip=skip)
                if not done["episodes"]:
                    log_fn(f"{k} skipped")
                    continue
                r = done["episodes"][0]
                say(0.99, "send")
                _send(outs, out, stem(src), fmt, refs.file(ref), srcs.file(src), r["status"] == "ok")
                if r["status"] != "ok":
                    failed[k] = _failure(outs, k, ref, src, stem(src), fmt, first_line(r.get("error")))
                n += 1
                log_fn(f"[{n}/{len(todo)}] {result_line(k, {**r, 'seconds': time.time() - t})}")
            except (StorageError, OSError) as e:
                failed[k] = _failure(outs, k, ref, src, stem(src), fmt, str(e))
                log_fn(f"{k} error {first_line(e)}")
            finally:
                claim.drop()
                shutil.rmtree(work, ignore_errors=True)
        got_all = index(outs, os.path.join(here, "index"), failed, warn, time.time() - t0, check_p95_ms)
    mine = {j[0] for j in jobs}
    episodes = [e for e in got_all["episodes"] if e["episode"] in mine]
    log_fn("")
    for line in table(episodes):
        log_fn(line)
    n_chk, n_err = sum(bool(e["check"]) for e in episodes), sum(e["status"] == "error" for e in episodes)
    log_fn(f"{len(episodes) - n_chk}/{len(episodes)} OK, {n_chk} to review ({n_err} failed)"
           + (f", {elsewhere} left to another machine" if elsewhere else "")
           + f"; report in {outs.file('index.html')}")
    return {**got_all, "episodes": episodes}


def _warnings(log_fn):
    return lambda m: log_fn(m) if m.startswith("warning:") else None


def _failure(outs: Folder, key: str, ref: str, src: str, stem: str, fmt: str, why: str) -> dict:
    return {"episode": key, "reference": ref, "source": src, "output": outs.file(f"{stem}.{fmt}"),
            "report": outs.file(f"{stem}.json"), "log": outs.file(f"{stem}.log"), "html": None,
            "status": "error", "seconds": 0.0, "error": why, "check": ["failed, see log"]}


def _send(outs: Folder, folder: str, stem: str, fmt: str, ref: str, src: str, ok: bool) -> None:
    """The episode's files, the report last: with it the episode counts as done. The report names
    the files where they are, not the copies here."""
    names = [f"{stem}.log"]
    if ok:
        names = [f"{stem}.{fmt}", f"{stem}.mkv", f"{stem}.html", f"{stem}.log", f"{stem}.json"]
        path = os.path.join(folder, f"{stem}.json")
        with open(path, encoding="utf-8") as f:
            rep = json.load(f)
        rep.update(reference=ref, source=src, output=outs.file(f"{stem}.{fmt}"))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        if os.path.isfile(os.path.join(folder, f"{stem}.html")):
            episode_html(path, 2.0)
        outs.drop(f"{stem}.json")     # done again: the old report must not stand for the new track
    for name in names:
        if os.path.isfile(os.path.join(folder, name)):
            outs.put(os.path.join(folder, name), name)


def mirror(outs: Folder, here: str, pages: bool = False) -> dict[str, float]:
    """The reports of an output folder, here (pages: to be read too); returns what it holds."""
    os.makedirs(here, exist_ok=True)
    listed = outs.list()
    want = ["/*_synced.json", "/batch_summary.json", "/index.html"] + (["/*_synced.html"] if pages else [])
    rclone("copy", *(x for w in want for x in ("--include", w)), str(outs), here)
    return listed


def fetch(path: str, folder: str) -> str:
    """One file by its full name, wherever it is, into a folder here."""
    os.makedirs(folder, exist_ok=True)
    to = os.path.join(folder, os.path.basename(path.replace("\\", "/").replace(":", "/")))
    if not os.path.isfile(to):
        rclone("copyto", path, to)
    return to


def index(outs: Folder, here: str, failed: dict[str, dict], warn: list[str], seconds: float,
          p95_ms: float) -> dict:
    """The folder's page and summary, from every report in it whoever made it, and the failures:
    this run's, and the earlier ones of episodes still without a report."""
    try:
        listed = mirror(outs, here)
    except StorageError:           # nothing was sent: there is no folder yet
        listed = {}
        os.makedirs(here, exist_ok=True)
    episodes: dict[str, dict] = {}
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError), \
            open(os.path.join(here, "batch_summary.json"), encoding="utf-8") as f:
        for e in json.load(f)["episodes"]:
            if e["status"] == "error":
                episodes[os.path.basename(e["report"])] = e
    for name in sorted(os.listdir(here)):
        if not name.endswith("_synced.json"):
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError), \
                open(os.path.join(here, name), encoding="utf-8") as f:
            rep = json.load(f)
            r = {"status": "ok", "seconds": 0.0, **summarize(rep)}
            page = name[:-5] + ".html"
            src = rep["source"].replace("\\", "/")
            episodes[name] = {
                "episode": episode_key(src.rpartition("/")[2]), "reference": rep["reference"],
                "source": rep["source"], "output": rep["output"], "report": outs.file(name),
                "log": outs.file(name[:-5] + ".log"), **r,
                "html": os.path.join(here, page) if page in listed else None, "check": needs_check(r, p95_ms)}
    episodes.update({os.path.basename(e["report"]): e for e in failed.values()})
    summary = {"seconds": seconds, "jobs": 1, "warnings": warn,
               "episodes": sorted(episodes.values(), key=lambda e: _natural(e["episode"]))}
    if episodes:
        write_index(outs, here, summary)
    return summary


def write_index(outs: Folder, here: str, summary: dict) -> None:
    pages = {"index.html": report_html.batch_index(summary, here)}
    pages["batch_summary.json"] = json.dumps(
        {**summary, "episodes": [{**e, "html": e["html"] and os.path.basename(e["html"])}
                                 for e in summary["episodes"]]}, indent=2)
    for name, text in pages.items():
        path = os.path.join(here, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        try:
            outs.put(path, name)
        except StorageError as e:
            raise media.MediaError(f"the episodes are done, but not the folder's page: {e}") from e


def accept_there(outs: Folder, here: str, reports: list[str]) -> None:
    """listen.accept for episodes whose reports were mirrored here."""
    for rep in reports:
        accept(rep)
        name = os.path.basename(rep)
        for n in (name[:-5] + ".html", name):
            outs.put(os.path.join(here, n), n)
    for n in ("batch_summary.json", "index.html"):
        if os.path.isfile(os.path.join(here, n)):
            outs.put(os.path.join(here, n), n)
