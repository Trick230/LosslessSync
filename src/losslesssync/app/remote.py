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
from ..sync.review import HEARD_MS
from . import report_html
from .batch import (
    _key,
    _natural,
    batch,
    episode_html,
    episode_key,
    first_line,
    list_tracks,
    needs_check,
    pair_files,
    result_line,
    summarize,
    table,
)
from .listen import accept
from .storage import Claim, Folder, Reach, StorageError, is_remote, rclone, split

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
        stop_asked=None, skip=None, check_p95_ms: float = HEARD_MS, given=None, event=None,
        stop_file: str | None = None) -> dict:
    """batch() for these folders. The episodes another machine has are left to it."""
    refs, srcs, outs = Folder(ref_dir), Folder(src_dir), Folder(out_dir)
    same = str(refs) == str(srcs)
    warn: list[str] = []
    if given is None:
        pairs, warn = pair_files("refs", "refs" if same else "srcs", ref_glob, src_glob, _names(refs, srcs))
        given = [(k, refs.file(os.path.basename(r)), srcs.file(os.path.basename(s)), False) for k, r, s in pairs]
    if only is not None:
        keys = only([p[0] for p in given])
        given = [p for p in given if p[0] in keys]
    for w in warn:
        log_fn(f"warning: {w}")
    log_fn(f"{len(given)} episode(s)")
    where = {k: (r, s) for k, r, s, _ in given}
    place = {k: n for n, k in enumerate(where)}
    jobs = [(k, split(r)[1], split(s)[1], redo) for k, r, s, redo in given]
    for k, r, s, _ in jobs:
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
    todo = [j for j in jobs if overwrite or j[3] or not there(j[2], listed)]
    if len(todo) < len(jobs):
        log_fn(f"{len(jobs) - len(todo)} already done")
    elsewhere = n = 0
    said: set[str] = set()

    def verdict(k: str, state: str, *why: str) -> None:
        said.add(k)
        if event:
            event(place[k], state, *why)
    with workdir() as here:
        for i, (k, ref, src, redo) in enumerate(todo):
            if stop_asked and stop_asked() or stop_file and os.path.exists(stop_file):
                break

            def say(f: float, label: str, i=i, k=k) -> None:
                if progress:
                    progress((i + f) / len(todo), label if label.startswith(f"{k} ") else f"{k} {label}")
                if event and label in ("fetch", "send"):
                    event(place[k], "run", f"{f:.4f}", label)

            ended: list[tuple] = []

            def tell(_n: int, state: str, *more: str, k=k, ended=ended) -> None:
                if state == "run" and event:
                    event(place[k], state, *more)
                elif state != "run":       # told once it was sent
                    ended.append((state, *more))
            say(0, "start")
            claim = Claim(outs, stem(src))
            try:
                if not claim.take():
                    log_fn(f"{k} is being done by another machine")
                    verdict(k, "failed", "being done by another machine")
                    elsewhere += 1
                    continue
            except StorageError as e:
                failed[k] = _failure(outs, k, ref, src, stem(src), fmt, str(e))
                log_fn(f"{k} error {e}")
                verdict(k, "failed", first_line(e))
                continue
            work = os.path.join(here, "episode")
            t = time.time()
            try:
                if not (overwrite or redo) and there(src, outs.list(missing_ok=True)):   # done since
                    continue
                log_fn(f"syncing {k} ...")
                say(0, "fetch")
                # apart: both may have the same name
                got = [fetch(p, os.path.join(work, side)) for side, p in zip(("ref", "src"), where[k])]
                out = os.path.join(work, "out")
                # one asked for during the download is not lost: batch() forgets what came before it
                if skip and skip():
                    log_fn(f"{k} skipped")
                    continue
                done = batch("", "", out, opt, fmt=fmt, mux=mux, track_map=_map_here(track_map, where[k], got),
                             check_p95_ms=check_p95_ms, event=tell,
                          given=[(k, got[0], got[1], True)], log_fn=_warnings(log_fn), progress=say, skip=skip)
                if not done["episodes"]:
                    log_fn(f"{k} skipped")
                    continue
                r = done["episodes"][0]
                say(0.99, "send")
                _send(outs, out, stem(src), fmt, *where[k], r["status"] == "ok")
                if r["status"] != "ok":
                    failed[k] = _failure(outs, k, ref, src, stem(src), fmt, first_line(r.get("error")))
                n += 1
                verdict(k, *(ended[-1] if ended else ("ok",)))
                log_fn(f"[{n}/{len(todo)}] {result_line(k, {**r, 'seconds': time.time() - t})}")
            except (StorageError, OSError) as e:
                failed[k] = _failure(outs, k, ref, src, stem(src), fmt, str(e))
                log_fn(f"{k} error {first_line(e)}")
                verdict(k, "failed", first_line(e))
            finally:
                claim.drop()
                shutil.rmtree(work, ignore_errors=True)
        got_all = index(outs, os.path.join(here, "index"), failed, warn, time.time() - t0, check_p95_ms)
    by_stem = {stem(src): k for k, _, src, _ in jobs}
    # an episode's name in the list may be another than its file's (a hand-made pair)
    episodes = [{**e, "episode": by_stem[name]} for e in got_all["episodes"]
                if (name := split(e["report"])[1][:-5]) in by_stem]
    for ep in episodes:
        if ep["episode"] not in said:      # done before
            bad = ep["status"] == "error"
            verdict(ep["episode"], "failed" if bad else "review" if ep["check"] else "ok",
                    *([first_line(ep.get("error"))] if bad else ep["check"]))
    log_fn("")
    for line in table(episodes):
        log_fn(line)
    n_chk, n_err = sum(bool(e["check"]) for e in episodes), sum(e["status"] == "error" for e in episodes)
    log_fn(f"{len(episodes) - n_chk}/{len(episodes)} OK, {n_chk} to review ({n_err} failed)"
           + (f", {elsewhere} left to another machine" if elsewhere else "")
           + f"; report in {outs.file('index.html')}")
    return {**got_all, "episodes": episodes}


def _names(refs: Folder, srcs: Folder) -> dict[str, list[str]]:
    """What two folders hold, for pair_files."""
    files = {"refs": list(refs.list())}
    files["srcs"] = files["refs"] if str(refs) == str(srcs) else list(srcs.list())
    return files


def _map_here(track_map: dict | None, there: tuple[str, str], here: list[str]) -> dict | None:
    """A track map whose hand picks for one episode's files name their copies here."""
    if not track_map:
        return None
    out = {}
    for role, a, b in zip(("ref", "src"), there, here):
        pick = track_map[role]["files"].get(_key(a))
        out[role] = {**track_map[role], "files": {_key(b): pick} if pick else {}}
    return out


def tracks_there(ref_dir: str, src_dir: str, out_dir: str | None, fmt: str, ref_glob: str | None,
                 src_glob: str | None, ref_langs, track_map: dict | None) -> tuple[dict, list[str]]:
    """list_tracks for folders somewhere else, read without fetching the files; and the dubs that are
    done already in the output folder."""
    refs, srcs = Folder(ref_dir), Folder(src_dir)
    same = str(refs) == str(srcs)

    def real(p: str) -> str:
        return (refs if p.startswith("refs") else srcs).file(os.path.basename(p)) if p else ""
    with Reach() as at:
        got = list_tracks("refs", "refs" if same else "srcs", ref_glob, src_glob, ref_langs, workers=16,
                          track_map=track_map, files=_names(refs, srcs),
                          read=lambda p: media.audio_streams(at(real(p))))
    for e in got["episodes"]:
        e["ref"], e["src"] = real(e["ref"]), real(e["src"])
    done = []
    if out_dir:
        listed = Folder(out_dir).list(missing_ok=True)
        for e in got["episodes"]:
            stem = os.path.splitext(split(e["src"])[1])[0] + "_synced" if e["src"] else ""
            if f"{stem}.{fmt}" in listed and f"{stem}.json" in listed:
                done.append(e["src"])
    return got, done


@contextlib.contextmanager
def brought(args, say=None):
    """One episode's files, for a sync of files somewhere else: the inputs are fetched and the
    outputs written here, args naming the copies; at the end the outputs are sent."""
    ins = {n: getattr(args, n) for n in ("ref", "src")}
    outs = {n: getattr(args, n) for n in ("output", "report", "mux") if is_remote(getattr(args, n))}
    if not outs and not any(map(is_remote, ins.values())):
        yield
        return
    with workdir() as here:
        for n, path in ins.items():
            if is_remote(path):
                print(f"downloading {split(path)[1]} ...", flush=True)
                if say:
                    say(0.0, "fetch")
                setattr(args, n, fetch(path, os.path.join(here, n)))
        os.makedirs(os.path.join(here, "out"))
        for n, path in outs.items():
            setattr(args, n, os.path.join(here, "out", split(path)[1]))
        yield
        if args.report and args.report.lower().endswith(".json"):      # it names the files where they are
            with open(args.report, encoding="utf-8") as f:
                rep = json.load(f)
            rep.update(reference=ins["ref"], source=ins["src"], output=outs.get("output", rep.get("output")))
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
        for n, path in outs.items():
            if os.path.isfile(getattr(args, n)):
                print(f"uploading {split(path)[1]} ...", flush=True)
                if say:
                    say(0.99, "send")
                rclone("copyto", getattr(args, n), path.replace("\\", "/"))


def look(path: str) -> str:
    """A report of a remote folder, here to be read; a batch's page with those of its episodes."""
    folder, name = split(path)
    here = os.path.join(CACHE, "pages")
    shutil.rmtree(here, ignore_errors=True)
    if name == "index.html":
        mirror(Folder(folder), here, pages=True)
    else:
        fetch(path, here)
    return os.path.join(here, name)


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
            episode_html(path, HEARD_MS)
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
    """A file for use here: a remote one is copied into a folder."""
    if not is_remote(path):
        if not os.path.isfile(path):
            raise StorageError(f"no such file: {path}")
        return path
    os.makedirs(folder, exist_ok=True)
    to = os.path.join(folder, split(path)[1])
    if not os.path.isfile(to):
        rclone("copyto", path.replace("\\", "/"), to)
        if not os.path.isfile(to):
            raise StorageError(f"{path} did not arrive")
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
