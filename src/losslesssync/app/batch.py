"""Batch mode: sync every episode in a folder, pairing reference and source files by name."""
from __future__ import annotations

import dataclasses
import fnmatch
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

from ..audio import media
from ..stretch import stems
from ..sync.pipeline import Options, auto_pick, sync, uses_stems
from ..sync.review import OFF_MS, clock, describe, dropouts, review
from . import report_html, tracks
from .progress import overall

MEDIA_EXT = {".mkv", ".m2ts", ".mts", ".ts", ".mp4", ".m4v", ".mka", ".wav", ".w64", ".flac",
             ".ac3", ".eac3", ".ec3", ".dts", ".thd", ".m4a", ".aac", ".opus", ".mp2", ".mpg",
             ".mp3", ".mov", ".avi", ".webm", ".vob", ".mpeg", ".wmv", ".ogg"}   # the window's MEDIA
REF_TOKENS = {"en", "eng", "english", "ingles"}
SRC_TOKENS = {"pt", "por", "ptpt", "portugues", "portuguese", "dub", "dobrado", "tv"}
_EP_RES = [re.compile(r"(?i)(?<![a-z0-9])[st](\d{1,2})[ ._-]?e(\d{1,3})(?!\d)"),
           re.compile(r"(?i)(?<![a-z0-9])(\d{1,2})x(\d{2,3})(?!\d)")]


def _tokens(name: str) -> list[str]:
    s = unicodedata.normalize("NFKD", os.path.splitext(name)[0].lower())
    s = "".join(c for c in s if not unicodedata.combining(c))   # Português -> portugues
    return [t for t in re.split(r"[^a-z0-9]+", s) if t]


def episode_key(name: str) -> str:
    """S01E02 / T01E02 / 1x02 -> 's1e2'; otherwise the name without language words."""
    for rx in _EP_RES:
        m = rx.search(name)
        if m:
            return f"s{int(m.group(1))}e{int(m.group(2))}"
    return " ".join(t for t in _tokens(name) if t not in REF_TOKENS | SRC_TOKENS)


def only(text: str):
    """--only "S01E03,S01E05-S01E08": what tells whether an episode key is among them. A name without
    a code is asked for as it is; one that nothing answers to raises (see `missing`)."""
    asked: list[tuple[str, str, str]] = []
    for part in (p.strip() for p in text.split(",") if p.strip()):
        a, dash, b = part.partition("-")
        ka = episode_key(a)
        short = re.fullmatch(r"\s*e?(\d+)\s*", b, re.I)     # S01E05-E08
        kb = f"{ka.partition('e')[0]}e{int(short.group(1))}" if short and _code(ka) else episode_key(b)
        if dash and _code(ka) and _code(kb):
            asked.append((part, ka, kb))
        else:
            asked.append((part, episode_key(part), episode_key(part)))
    if not asked:
        raise media.MediaError("--only names no episode")

    def one(key: str, a: str, b: str) -> bool:
        k, x, y = _code(key), _code(a), _code(b)
        return x <= k <= y if k and x and y else key == a

    def keep(keys: list[str]) -> set[str]:
        for part, a, b in asked:
            if not any(one(k, a, b) for k in keys):
                raise media.MediaError(f"--only: no episode {part}")
        return {k for k in keys if any(one(k, a, b) for _, a, b in asked)}
    return keep


def _code(key: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"s(\d+)e(\d+)", key)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _list(folder: str, pattern: str | None, files: dict[str, list[str]] | None = None) -> list[str]:
    out = []
    if files is None and not os.path.isdir(folder):
        raise media.MediaError(f"no such folder: {folder}")
    for n in sorted(os.listdir(folder) if files is None else files[folder]):
        p = os.path.join(folder, n)
        if ((files is not None or os.path.isfile(p)) and os.path.splitext(n)[1].lower() in MEDIA_EXT
                and not os.path.splitext(n)[0].lower().endswith("_synced")):  # our outputs
            if pattern is None or fnmatch.fnmatch(n.lower(), pattern.lower()):
                out.append(p)
    return out


def _lang(path: str) -> str | None:
    t = set(_tokens(os.path.basename(path)))
    r, s = bool(t & REF_TOKENS), bool(t & SRC_TOKENS)
    return "ref" if r and not s else "src" if s and not r else None


def pair_files(ref_dir: str, src_dir: str, ref_glob: str | None = None, src_glob: str | None = None,
               files: dict[str, list[str]] | None = None) -> tuple[list[tuple[str, str, str]], list[str]]:
    """Returns ([(key, ref, src)], warnings). In one shared folder without globs the
    language word in the name (EN / PT ...) tells reference from source. files: what each
    folder holds, for folders that are not on this machine."""
    rows, warn = pair_rows(ref_dir, src_dir, ref_glob, src_glob, files)
    return [r for r in rows if r[1] and r[2]], warn


def pair_rows(ref_dir: str, src_dir: str, ref_glob: str | None = None, src_glob: str | None = None,
              files: dict[str, list[str]] | None = None) -> tuple[list[tuple[str, str, str]], list[str]]:
    """pair_files, and after the pairs the files left without one, the other side empty."""
    same = os.path.normcase(os.path.abspath(ref_dir)) == os.path.normcase(os.path.abspath(src_dir))
    refs, srcs = _list(ref_dir, ref_glob, files), _list(src_dir, src_glob, files)
    if same:
        if ref_glob is None:
            refs = [p for p in refs if _lang(p) == "ref" or (src_glob and p not in srcs)]
        if src_glob is None:
            srcs = [p for p in srcs if _lang(p) == "src" or (ref_glob and p not in refs)]
        refs = [p for p in refs if p not in srcs]
    warn = []
    if same and (ref_glob is None or src_glob is None):
        unk = [p for p in _list(ref_dir, None, files) if p not in refs and p not in srcs]
        warn += [f"cannot tell if {os.path.basename(p)} is reference or source "
                 f"(no EN/PT in the name; use --ref-glob/--src-glob)" for p in unk]
    by_key: dict[str, list[str]] = {}
    for p in srcs:
        by_key.setdefault(episode_key(os.path.basename(p)), []).append(p)
    refs_by_key: dict[str, list[str]] = {}
    for r in refs:
        refs_by_key.setdefault(episode_key(os.path.basename(r)), []).append(r)
    pairs = []
    paired = set()
    for k, rs in refs_by_key.items():
        r = rs[0]
        cand = by_key.get(k, [])
        if len(rs) > 1:
            warn.append(f"several references for {k}: " + ", ".join(os.path.basename(x) for x in rs))
        elif len(cand) == 1:
            pairs.append((k, r, cand[0]))
            paired.add(k)
        elif not cand:
            warn.append(f"no source for {os.path.basename(r)}")
        else:
            warn.append(f"several sources for {os.path.basename(r)}: "
                        + ", ".join(os.path.basename(c) for c in cand))
    for k, ps in by_key.items():
        if k not in refs_by_key:
            warn += [f"no reference for {os.path.basename(p)}" for p in ps]
    left = [(k, r, "") for k, rs in refs_by_key.items() if k not in paired for r in rs]
    left += [(k, "", p) for k, ps in by_key.items() if k not in paired for p in ps]
    return pairs + left, warn


def load_pairs(path: str) -> list[tuple[str, str, str, bool]]:
    """--pairs FILE: [{"key": NAME, "ref": PATH, "src": PATH, "redo": BOOL}], the episodes to sync
    in that order; "redo" syncs one again that is already done. A key that comes twice gets a number."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        out: list[tuple[str, str, str, bool]] = []
        keys: set[str] = set()
        srcs: set[str] = set()
        for v in raw:
            key, ref, src = (v[n] for n in ("key", "ref", "src"))
            if not all(isinstance(x, str) and x for x in (key, ref, src)):
                raise ValueError("key, ref and src must be text")
            name, n = key, 2
            while name in keys:
                name, n = f"{key} ({n})", n + 1
            # two episodes of one source would write the same output
            if _key(src) in srcs:
                raise ValueError(f"{os.path.basename(src)} is there twice")
            keys.add(name)
            srcs.add(_key(src))
            out.append((name, ref, src, bool(v.get("redo"))))
        return out
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as e:
        raise media.MediaError(f"cannot read the pairs {path}: {e}") from e


def _natural(text: str) -> list:
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", text) if t]


def _key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _kind(v, what: str) -> tuple:
    """A kind of track as the map spells it, [language, codec, channels, title], as a signature."""
    if not (isinstance(v, list) and len(v) == 4 and isinstance(v[0], str) and isinstance(v[1], str)
            and type(v[2]) is int and isinstance(v[3], str)):
        raise ValueError(f"{what}: a kind is [language, codec, channels, title]")
    return (v[0].strip().lower(), v[1], v[2], " ".join(v[3].split()).casefold())


def load_track_map(path: str) -> dict[str, dict]:
    """--track-map FILE: {"ref": {"kind": KIND|null, "files": {PATH: {"aidx": N, "kind": KIND}}},
    "src": same}. "kind" is the folder's choice, "files" only the hand picks. Paths are normalised.
    Returns {role: {"kind": signature|None, "files": {path: (aidx, signature, path as given)}}}."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for role in ("ref", "src"):
            m = raw.get(role) or {}
            kind = m.get("kind")
            files = {}
            for p, v in (m.get("files") or {}).items():
                if type(v["aidx"]) is not int or v["aidx"] < 0:
                    raise ValueError(f"{role}: a track must be a whole number >= 0")
                files[_key(p)] = (v["aidx"], _kind(v["kind"], role), p)
            out[role] = {"kind": None if kind is None else _kind(kind, role), "files": files}
        return out
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as e:
        raise media.MediaError(f"cannot read the track map {path}: {e}") from e


def _resolve(role: str, key: str, path: str, spec: dict, ref_langs, warn: list[str]) -> int | None:
    """The audio track of `path` the map asks for: the hand pick (the track at its index while it
    is still that kind, else the best match of that kind), else the best match of the folder's
    kind; None when the map asks nothing of this file. Raises when the file cannot be probed."""
    pick = spec["files"].get(_key(path))
    words = spec.get("words")
    if spec["kind"] is None and pick is None and not words:
        return None
    streams = media.audio_streams(path)
    if not streams:
        raise media.MediaError(f"{os.path.basename(path)} has no audio track")
    auto = auto_pick(role, streams, ref_langs)
    if pick is not None:
        aidx, kind, _ = pick
        if any(s.aidx == aidx and tracks.signature(s) == kind for s in streams):
            return aidx
        got, _ = tracks.match(streams, kind, auto)
        warn.append(f"warning: {key}: the {role} track picked by hand (a:{aidx}) is not there any "
                    f"more, using a:{got}")
        return got
    if spec["kind"] is None:
        found = tracks.find(streams, str(words), auto)
        if found is None:
            raise media.MediaError(f"{os.path.basename(path)} has no audio track like {words!r}")
        return found
    got, exact = tracks.match(streams, spec["kind"], auto)
    if not exact:
        label = next(s.describe() for s in streams if s.aidx == got)
        warn.append(f"warning: {key}: no exact match for the chosen {role} track, using {label}")
    return got


def _resolve_tracks(todo: list, track_map: dict, results: dict, log_fn, n_tasks: int) -> list:
    """The tracks of the episodes about to run (probed in a small thread pool), put in their
    Options. An episode whose file cannot be probed fails alone (never automatic): it gets its
    error result and leaves the list."""
    def one(t):
        warn: list[str] = []
        try:
            got = {r: _resolve(r, t[0], t[i], track_map[r], t[6].ref_langs, warn)
                   for r, i in (("ref", 1), ("src", 2))}
            return t, got, warn, None
        except Exception as e:
            lines = str(e).strip().splitlines()
            return t, {}, warn, f"{type(e).__name__}: {lines[-1][:200] if lines else ''}"
    with ThreadPoolExecutor(max_workers=4) as ex:
        done = list(ex.map(one, todo))
    out = []
    for t, got, warn, err in done:
        for w in warn:
            log_fn(w)
        if err:
            msg = f"cannot choose the audio track: {err}"
            with open(t[5], "w", encoding="utf-8") as f:
                f.write(msg + "\n")
            results[t[0]] = {"status": "error", "seconds": 0.0, "error": msg}
            log_fn(f"[{len(results)}/{n_tasks}] {t[0]} error {msg}")
            continue
        o = dataclasses.replace(t[6], ref_track=got["ref"] if got["ref"] is not None else t[6].ref_track,
                                src_track=got["src"] if got["src"] is not None else t[6].src_track)
        out.append((*t[:6], o))
    return out


def _short(e: Exception, path: str) -> str:
    """The reason a file failed, in one short line: its last line without the file's path."""
    lines = [x for x in str(e).strip().splitlines() if x.strip()]
    text = lines[-1].replace(path, "").strip(" :") if lines else ""
    return (text or type(e).__name__)[:200]


def list_tracks(ref_dir: str, src_dir: str, ref_glob: str | None, src_glob: str | None,
                ref_langs: tuple[str, ...], workers: int = 4, track_map: dict | None = None,
                files: dict[str, list[str]] | None = None, read=None) -> dict:
    """The audio tracks of every pair, and of the files without one (then "ref" or "src" is empty),
    and for each kind of track (signature) the track each
    episode would use: {warnings, episodes: [{key, ref, src, ref_tracks, src_tracks, error}],
    ref: {choices: [{language, codec, channels, layout, title, count, picks: [[aidx, exact]
    per episode]}]}, src: same}. An unreadable file gets its error, never fails the listing.
    files, read(path): what the folders hold and a file's tracks, when they are not on this machine."""
    pairs, warn = pair_rows(ref_dir, src_dir, ref_glob, src_glob, files)
    pairs.sort(key=lambda p: _natural(p[0]))
    paths = sorted({p for _, r, s in pairs for p in (r, s) if p})

    def probe(path):
        try:
            return (read or media.audio_streams)(path), None
        except Exception as e:
            return [], _short(e, path)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        probed = dict(zip(paths, ex.map(probe, paths)))
    out: dict = {"warnings": warn, "episodes": []}
    streams: dict[str, list] = {"ref": [], "src": []}
    for k, ref, src in pairs:
        ep: dict = {"key": k, "ref": ref, "src": src}
        for role, path in (("ref", ref), ("src", src)):
            ss, err = probed[path] if path else ([], None)
            ep[f"{role}_error"] = err or ""
            auto = auto_pick(role, ss, ref_langs) if ss else None
            ep[f"{role}_tracks"] = [tracks.info(s, s is auto) for s in ss]
            streams[role].append((ss, auto))
        out["episodes"].append(ep)
    for role in ("ref", "src"):
        found = streams[role]
        out[role] = {"choices": [
            {"language": c["language"], "codec": c["codec"], "channels": c["channels"],
             "layout": c["layout"], "title": c["title"], "count": n,
             "picks": [list(tracks.match(ss, sig, auto)) if ss else [-1, False]
                       for ss, auto in found]}
            for sig, n, ex in tracks.choices([ss for ss, _ in found])
            for c in (tracks.info(ex, False),)]}
        kind = track_map[role]["kind"] if track_map else None
        if kind is not None and all(tracks.signature(ex) != kind for _, _, ex in
                                    tracks.choices([ss for ss, _ in found])):
            out[role]["choices"].append(
                {"language": kind[0], "codec": kind[1], "channels": kind[2], "layout": "",
                 "title": kind[3], "count": 0,
                 "picks": [list(tracks.match(ss, kind, auto)) if ss else [-1, False]
                           for ss, auto in found]})
    return out


def summarize(report: dict) -> dict:
    v = report.get("verify") or {}
    return {"coverage_pct": report.get("coverage_pct"), "speed": report.get("speed_fraction"),
            "stretch_mode": report.get("stretch_mode"), "gaps": len(report.get("gaps", [])),
            "dropouts": len(report.get("dropouts") or []),
            "median_ms": v.get("median_abs_ms"), "p95_ms": v.get("p95_abs_ms"),
            "max_ms": v.get("max_abs_ms"),
            "within_1ms_pct": v.get("within_1ms_pct"), "accepted": bool(report.get("accepted")),
            "review": [describe(x) for x in review(report)]
                      + [f"{clock(d['start'])} dropout" for d in dropouts(report)]}


class Skipped(Exception):
    """The user left this episode."""


def run_episode(ref: str, src: str, out: str, rep: str, log_path: str, opt: Options,
                threads: int | None, split=None, progress=None, skip=None) -> dict:
    """One episode; all its log lines go to log_path. Never raises. progress(stage, frac):
    the sync's own callback (in this process only). skip(): asked at every step, True leaves it."""
    me = threading.current_thread()
    if skip:
        skip()      # one asked for as the last episode ended is not for this one
    if threads:
        os.environ["LOSSLESSSYNC_THREADS"] = str(threads)
    t0 = time.time()
    if os.path.exists(rep):   # done again: a run that stops halfway must not pass for the old result
        os.remove(rep)
    with open(log_path, "w", encoding="utf-8") as lf:
        def log(msg):
            lf.write(msg + "\n")
            lf.flush()
            step()

        def step(*at):
            if skip and threading.current_thread() is me and skip():
                raise Skipped
            if at and progress:
                progress(*at)
        try:
            report = sync(ref, src, out, dataclasses.replace(opt, report=rep), log_fn=log,
                          split=split, progress=step)
            return {"status": "ok", "seconds": time.time() - t0, **summarize(report)}
        except Skipped:
            lf.write("skipped\n")
            return {"status": "skipped", "seconds": time.time() - t0}
        except Exception as e:  # keep going with the next episode
            lf.write(traceback.format_exc())
            return {"status": "error", "seconds": time.time() - t0, "error": f"{type(e).__name__}: {e}"}


def episode_html(rep: str, p95_ms: float) -> str | None:
    """Write the episode's HTML report next to its JSON one; None if there is no report."""
    try:
        with open(rep, encoding="utf-8") as f:
            report = json.load(f)
    except (OSError, ValueError):
        return None
    page = os.path.splitext(rep)[0] + ".html"
    with open(page, "w", encoding="utf-8") as f:
        f.write(report_html.episode_page(report, p95_ms))
    return page


def needs_check(r: dict, p95_ms: float) -> list[str]:
    if r.get("status") == "error":
        return ["failed, see log"]
    if r.get("accepted"):       # listened to (listen.accept)
        return []
    why = list(r.get("review") or [])
    if r.get("p95_ms") is not None and r["p95_ms"] > p95_ms:
        why.append(f"loose timing, p95 {r['p95_ms']:.2f} ms")
    if r.get("median_ms") is None and r.get("status") == "ok":
        why.append("not verified")
    return why


class _Prefetch:
    """An episode's vocals separation, started in a thread (the source decode takes a few
    seconds) into its own temp folder."""

    def __init__(self, src: str, opt: Options, out_dir: str):
        self.dir = tempfile.mkdtemp(prefix="losslesssync_sep_", dir=opt.tmp_dir or out_dir)
        self.keep = opt.keep_temp
        self.split = None
        self.thread = threading.Thread(target=self._start, args=(src, opt), daemon=True)
        self.thread.start()

    def _start(self, src, opt):
        try:
            st = auto_pick("src", media.audio_streams(src), opt.ref_langs, opt.src_track)
            self.split = stems.start_split(src, st, self.dir, opt, lambda m: None)
        except Exception:   # the episode's own sync starts it again and reports the error
            self.split = None

    def get(self):
        self.thread.join()
        return self.split

    def close(self):
        self.thread.join()
        if self.split:
            self.split[0].kill()
        if not self.keep:
            shutil.rmtree(self.dir, ignore_errors=True)


def _quiet(fn, arg, log_path):
    """Starting the next episode's separation must not fail the current episode."""
    try:
        fn(arg)
    except Exception as e:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"could not start the next episode's separation: {e}\n")


def _run_stems_pipelined(todo, done, log_fn, prog=None, stop=None, skip=None):
    """One episode at a time, but the next episode's separation (GPU) starts as soon as the
    current one's is done, so it runs while this one finishes on the CPU. All the
    separations run in one helper Python (stems.persistent): the model loads once."""
    if not todo:
        return
    opt = todo[0][6]
    d = tempfile.mkdtemp(prefix="losslesssync_serve_",
                         dir=opt.tmp_dir or os.path.dirname(os.path.abspath(todo[0][3])))
    try:
        with stems.persistent(opt, d):
            _pipeline(todo, done, log_fn, prog, stop, skip)
    finally:
        # on Windows the venv launcher returns before the real interpreter has let go
        # of serve.err: retry for a few seconds
        for _ in range(50 if not opt.keep_temp else 0):
            shutil.rmtree(d, ignore_errors=True)
            if not os.path.exists(d):
                break
            time.sleep(0.1)


def _pipeline(todo, done, log_fn, prog=None, stop=None, skip=None):
    pre: dict[int, _Prefetch] = {}

    def start(i):
        if i < len(todo) and i not in pre and not (stop and stop()):
            t = todo[i]
            pre[i] = _Prefetch(t[2], t[6], os.path.dirname(os.path.abspath(t[3])))

    try:
        for i, t in enumerate(todo):
            if stop and stop():
                break
            log_fn(f"syncing {t[0]} ...")
            start(i)
            split = pre[i].get() if i in pre else None
            if split:
                split[0].on_gpu_free = lambda i=i, t=t: _quiet(start, i + 1, t[5])
            done(t, run_episode(*t[1:], None, split, prog(i, t) if prog else None, skip))
            start(i + 1)              # if this episode never reached its stretch
            if i in pre:
                pre.pop(i).close()
    finally:
        for p in pre.values():
            p.close()


def first_line(text) -> str:
    return (str(text or "").strip().splitlines() or [""])[0][:200]


def result_line(key: str, r: dict) -> str:
    msg = (f"coverage {r['coverage_pct']:.1f}%, median {r['median_ms'] or 0:.3f} ms, "
           f"p95 {r['p95_ms'] or 0:.3f} ms" if r["status"] == "ok" else first_line(r.get("error")))
    return f"{key} {r['status']} ({r['seconds']:.0f} s) {msg}"


def table(episodes: list[dict]) -> list[str]:
    out = ["episode   status   coverage  median ms  p95 ms  dropouts  verdict"]
    for ep in episodes:
        cov = f"{ep['coverage_pct']:.1f}%" if ep.get("coverage_pct") is not None else "-"
        med = f"{ep['median_ms']:.3f}" if ep.get("median_ms") is not None else "-"
        mx = f"{ep['p95_ms']:.3f}" if ep.get("p95_ms") is not None else "-"
        st = "ok" if ep["status"] == "ok" else "skip" if ep["status"].startswith("skip") else "ERROR"
        out.append(f"{ep['episode']:<9} {st:<8} {cov:>8}  {med:>9}  {mx:>6}  {ep.get('dropouts', 0) or 0:>8}  "
                   + ("REVIEW: " + "; ".join(ep["check"]) if ep["check"] else "OK"))
    return out


def batch(ref_dir: str, src_dir: str, out_dir: str, opt: Options, fmt: str = "flac",
          ref_glob: str | None = None, src_glob: str | None = None, jobs: int = 1,
          overwrite: bool = False, mux: bool = False, check_p95_ms: float = OFF_MS,
          dry_run: bool = False, log_fn=print, progress=None, track_map: dict | None = None,
          given: list[tuple[str, str, str, bool]] | None = None, event=None,
          stop_file: str | None = None, stop_asked=None, skip=None, only=None) -> dict:
    """progress(fraction, label): the whole batch's progress (stage by stage when the
    episodes run in this process, -j 1; per finished episode otherwise).
    given: load_pairs' episodes instead of the folders'. event(n, state, *more): what episode n
    (its place in the list) does: "run" fraction stage, then "ok" | "review" | "failed", each with
    what there is to say ("done": was there already, the same). stop_file, stop_asked(): once it exists
    or answers True no other episode starts. skip(): True leaves the episode at work (-j 1). only: the
    episodes to do, see only()."""
    pairs: list[tuple[str, str, str]]
    if given is not None:
        pairs, warn = [g[:3] for g in given], list[str]()
    else:
        pairs, warn = pair_files(ref_dir, src_dir, ref_glob, src_glob)
    if only is not None:
        keys = only([p[0] for p in pairs])
        pairs = [p for p in pairs if p[0] in keys]
    redo = {g[0] for g in given or [] if g[3]}
    place = {p[0]: n for n, p in enumerate(pairs)}
    for w in warn:
        log_fn(f"warning: {w}")
    log_fn(f"{len(pairs)} episode(s)")
    for role, i in (("ref", 1), ("src", 2)):
        if track_map and given is None and only is None:
            here = {_key(p[i]) for p in pairs}
            for key, (_, _, asked) in track_map[role]["files"].items():
                if key not in here:
                    log_fn(f"warning: {os.path.basename(asked)}: hand-picked track ignored, "
                           f"the file is not in this batch")
    tasks = []
    for k, ref, src in pairs:
        stem = os.path.splitext(os.path.basename(src))[0] + "_synced"
        base = os.path.join(out_dir, stem)
        out, rep = f"{base}.{fmt}", f"{base}.json"
        o = dataclasses.replace(opt, mux=f"{base}.mkv" if mux else None)
        log_fn(f"  {k:<8} {os.path.basename(ref)}  <-  {os.path.basename(src)}")
        tasks.append((k, ref, src, out, rep, f"{base}.log", o))
    if dry_run:
        return {"episodes": [], "warnings": warn}
    os.makedirs(out_dir, exist_ok=True)

    results: dict[str, dict] = {}
    todo = []

    def _wanted(role, t):
        """The track asked for a skipped episode (None: nothing asked, or its file cannot be probed
        for the map). Probes only with a map."""
        i = 1 if role == "ref" else 2
        if track_map:
            try:
                got = _resolve(role, t[0], t[i], track_map[role], t[6].ref_langs, [])
            except Exception:
                return None
            if got is not None:
                return got
        return t[6].ref_track if role == "ref" else t[6].src_track
    for t in tasks:
        k, ref, src, out, rep = t[:5]
        if not overwrite and k not in redo and os.path.exists(out) and os.path.exists(rep):
            try:
                with open(rep, encoding="utf-8") as f:
                    old_rep = json.load(f)
                old = summarize(old_rep)
                results[k] = {"status": "skipped (exists)", "seconds": 0.0, **old}
                other = [f"a:{old_rep.get(n)}" for n, asked in (("reference_track", _wanted("ref", t)),
                         ("source_track", _wanted("src", t))) if asked is not None and old_rep.get(n) != asked]
                if other:
                    log_fn(f"warning: {k} was made with another track ({', '.join(other)}); "
                           f"use --overwrite to redo it")
                continue
            except (OSError, ValueError):
                log_fn(f"warning: unreadable report {rep}, redoing {k}")
        todo.append(t)
    if track_map and todo:
        todo = _resolve_tracks(todo, track_map, results, log_fn, len(tasks))
    jobs = max(1, min(jobs, len(todo) or 1))
    # --enhance decodes and pitch-shifts the reference in an ffmpeg next to the analysis
    extra = 1 if any(t[6].enhance for t in todo) else 0
    threads = max(1, (os.cpu_count() or 4) // jobs - extra) if jobs > 1 else None
    t0 = time.time()

    n_done = 0

    def ep_prog(i, t):
        """The sync callback of todo[i]: the batch's fraction and the episode's stage."""
        if progress is None:
            return None

        def say(stage, f):
            progress((i + overall(stage, f)) / len(todo), f"{t[0]} {stage}")
            if event:
                event(place[t[0]], "run", f"{overall(stage, f):.4f}", stage)
        return say

    def stop():
        return bool(stop_asked and stop_asked()) or (stop_file is not None and os.path.exists(stop_file))

    def verdict(k, r):
        if event:
            why = needs_check(r, check_p95_ms)
            if r["status"] == "error":
                why = [first_line(r.get("error")) or why[0]]
            event(place[k], "failed" if r["status"] == "error" else "review" if why else "ok", *why)

    for k, r in results.items():
        verdict(k, r)

    def done(t, r):
        nonlocal n_done
        n_done += 1
        if progress is not None:
            progress(n_done / len(todo), f"{t[0]} {r['status']}")
        if r["status"] == "skipped":
            log_fn(f"{t[0]} skipped")
            return
        results[t[0]] = r
        verdict(t[0], r)
        log_fn(f"[{len(results)}/{len(tasks)}] {result_line(t[0], r)}")

    if jobs == 1 and todo and uses_stems(todo[0][3], todo[0][6]):
        _run_stems_pipelined(todo, done, log_fn, ep_prog, stop, skip)
    elif jobs == 1:
        for i, t in enumerate(todo):
            if stop():
                break
            log_fn(f"syncing {t[0]} ...")
            done(t, run_episode(*t[1:], None, None, ep_prog(i, t), skip))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(run_episode, *t[1:], threads): t for t in todo}

            def running(i):
                if event and i < len(todo):
                    event(place[todo[i][0]], "run", "0", "start")
            for i in range(jobs):
                running(i)
            for n, fut in enumerate(as_completed(futs)):
                t = futs[fut]
                if stop():
                    for rest in futs:
                        rest.cancel()
                else:
                    running(n + jobs)
                if fut.cancelled():
                    continue
                try:
                    r = fut.result()
                except Exception as e:  # worker died (e.g. out of memory)
                    r = {"status": "error", "seconds": 0.0, "error": f"{type(e).__name__}: {e}"}
                done(t, r)

    episodes = []
    for k, ref, src, out, rep, lp, _ in tasks:
        if k not in results:     # stopped before it
            continue
        r = results[k]
        episodes.append({"episode": k, "reference": ref, "source": src, "output": out,
                         "report": rep, "log": lp, **r, "html": episode_html(rep, check_p95_ms),
                         "check": needs_check(r, check_p95_ms)})
    summary = {"seconds": time.time() - t0, "jobs": jobs, "warnings": warn, "episodes": episodes}
    with open(os.path.join(out_dir, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(report_html.batch_index(summary, out_dir))

    log_fn("")
    for line in table(episodes):
        log_fn(line)
    n_err = sum(e["status"] == "error" for e in episodes)
    n_chk = sum(bool(e["check"]) for e in episodes)
    log_fn(f"{len(episodes) - n_chk}/{len(episodes)} OK, {n_chk} to review ({n_err} failed); "
           f"total {summary['seconds']:.0f} s; report in {os.path.join(out_dir, 'index.html')}")
    return summary
