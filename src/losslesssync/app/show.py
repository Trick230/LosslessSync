"""What the command line shows of a folder's tracks, of a batch's results and of the cache."""
from __future__ import annotations

import contextlib
import glob
import json
import os
import subprocess
import sys

from .. import CMD, LLS, LOCAL
from ..audio import media
from ..stretch import stem_cache
from ..sync.review import HEARD_MS, clock, dropouts, review
from . import listen
from .batch import _natural, episode_key, list_tracks, needs_check, summarize
from .storage import is_remote


def label(key: str) -> str:
    """s1e2 -> S01E02; a name stays as it is."""
    s, _, e = key[1:].partition("e")
    return f"S{int(s):02d}E{int(e):02d}" if key[:1] == "s" and s.isdigit() and e.isdigit() else key


def kind(t: dict) -> str:
    layout = t["layout"].replace("(side)", "") or f"{t['channels']} ch"
    return ", ".join(x for x in (t["language"].upper(), t["codec"].upper(), layout, t["title"]) if x)


def file_tracks(path: str, langs, at: str = "") -> list[str]:
    """at: what to open for it, when that is not its path."""
    out = [path]
    streams = media.audio_streams(at or path)
    for s in streams:
        out.append("  " + s.describe())
    return out if streams else [*out, "  no audio track"]


def folder_tracks(ref_dir: str, src_dir: str, langs) -> list[str]:
    """The episodes of a folder and the track each side would use, then the kinds of track there are."""
    if is_remote(ref_dir) or is_remote(src_dir):
        from .remote import tracks_there
        got, _ = tracks_there(ref_dir, src_dir, None, "", None, None, langs, None)
    else:
        got = list_tracks(ref_dir, src_dir, None, None, langs)
    out = [f"warning: {w}" for w in got["warnings"]]
    for e in got["episodes"]:
        out.append(label(e["key"]))
        for role, name in (("ref", "reference"), ("src", "dub")):
            auto = next((t for t in e[f"{role}_tracks"] if t["auto"]), None)
            text = (e[f"{role}_error"] or (f"a:{auto['aidx']} {kind(auto)}" if auto else "no audio track")
                    if e[role] else "")
            out.append(f"  {name:<9}  {os.path.basename(e[role]) or 'none found'}  {text}".rstrip())
    for role, name, flag in (("ref", "Reference", "--ref-track"), ("src", "Dub", "--src-track")):
        out += ["", f"{name} tracks, and in how many episodes (choose with {flag} \"WORDS\")"]
        out += [f"  {c['count']:>4}  {kind(c)}" for c in got[role]["choices"]]
    return out


def results(folder: str) -> list[dict]:
    """The episodes of an output folder: {key, name, report, ref, dub, check, stretches, error}, from
    their reports, and from the last batch those that failed."""
    if not os.path.isdir(folder):
        raise media.MediaError(f"no such folder: {folder}")
    out = {}
    try:
        with open(os.path.join(folder, "batch_summary.json"), encoding="utf-8") as f:
            for e in json.load(f)["episodes"]:
                if e["status"] == "error":
                    lines = str(e.get("error") or "").strip().splitlines()
                    out[os.path.basename(e["report"])] = {
                        "key": e["episode"], "name": os.path.basename(e["source"]), "report": "", "ref": "",
                        "dub": "", "check": [], "stretches": [], "error": lines[0] if lines else "failed"}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for path in glob.glob(os.path.join(glob.escape(folder), "*_synced.json")):
        try:
            with open(path, encoding="utf-8") as f:
                rep = json.load(f)
            name = os.path.basename(rep["source"].replace("\\", "/"))
            spans = [(x["start"], x["end"], x["text"]) for x in review(rep) if x["kind"] != "shift"]
            spans += [(d["start"], d["end"], "dropout") for d in dropouts(rep)]
            check = needs_check({"status": "ok", **summarize(rep)}, HEARD_MS)
            out[os.path.basename(path)] = {
                "key": episode_key(name), "name": name, "report": path, "ref": rep["reference"],
                "dub": rep.get("output") or "", "check": check,
                "stretches": sorted(spans) if check else [],
                "other": [c for c in check if c.startswith(("loose", "not "))], "error": ""}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise media.MediaError(f"cannot read {path}: {e}") from e
    return sorted(out.values(), key=lambda e: _natural(e["key"]))


def review_text(folder: str, eps: list[dict]) -> list[str]:
    todo = [e for e in eps if e["check"] or e["error"]]
    out = []
    for e in todo:
        out.append(f"{label(e['key'])}  {e['name']}")
        if e["error"]:
            out.append(f"      failed: {e['error']}")
            continue
        for n, (a, b, text) in enumerate(e["stretches"], 1):
            out.append(f"  {n:>2}  {clock(a)}-{clock(b)}  {text}")
        out += [f"      {c}" for c in e["other"]]
    bad = sum(bool(e["error"]) for e in eps)
    ok = len(eps) - len(todo)
    out.append(f"{ok} OK, {len(todo) - bad} to review, {bad} failed")
    if len(todo) > bad:
        one = label(next(e["key"] for e in todo if e["check"]))
        out += ["", f"hear them:       {CMD} review \"{folder}\" {one} --listen",
                f"nothing wrong:   {CMD} review \"{folder}\" {one} --ok"]
    if bad:
        out.append(f"the failed ones: run the same {CMD} batch again")
    return out


def choose(eps: list[dict], names: list[str]) -> list[dict]:
    out = []
    for n in names:
        got = [e for e in eps if n.lower() == "all" or e["key"] == episode_key(n) or e["name"] == n]
        if not got:
            raise media.MediaError(f"no episode {n} here")
        out += [e for e in got if e not in out]
    return out


def clips(eps: list[dict], folder: str | None) -> list[str]:
    """A clip of every stretch to review of these episodes."""
    folder = folder or os.path.join(LOCAL, "cache", "listen")
    os.makedirs(folder, exist_ok=True)
    out = []
    for e in eps:
        for p in (e["ref"], e["dub"]) if e["stretches"] else ():
            if "://" not in p and not os.path.isfile(p):       # (a remote one is served, see Reach)
                raise media.MediaError(f"{label(e['key'])}: {p or 'the output'} is not there any more")
        for n, (a, b, _) in enumerate(e["stretches"], 1):
            stem = os.path.splitext(e["name"])[0]
            out.append(listen.clip(e["ref"], e["dub"], a, b, os.path.join(folder, f"{stem} {n}")))
    return out


def open_file(path: str) -> bool:
    """Opens it with the desktop's own program; False where there is no desktop."""
    try:
        if sys.platform == "win32":
            os.startfile(path)
            return True
        mac = sys.platform == "darwin"
        if not (mac or os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return False
        subprocess.Popen(["open" if mac else "xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        return True
    except OSError:
        return False


def cache_files() -> list[tuple[str, int]]:
    folder = os.path.join(LLS, "stem-cache")
    if os.path.islink(folder) or not os.path.isdir(folder):
        return []
    with os.scandir(folder) as d:
        return [(e.path, e.stat().st_size) for e in d
                if stem_cache.is_entry(e.name) and e.is_file(follow_symlinks=False)]


def cache(clear: bool) -> str:
    files = cache_files()
    size = sum(n for _, n in files) / 2**30
    if not clear:
        return f"{size:.1f} GB in {len(files)} separated voices ({os.path.join(LLS, 'stem-cache')})"
    gone = 0
    for path, _ in files:
        with contextlib.suppress(OSError):   # one in use stays
            os.remove(path)
            gone += 1
    return f"{gone} of {len(files)} removed, {size:.1f} GB in all"
