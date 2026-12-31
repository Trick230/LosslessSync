"""Command line interface."""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import subprocess
import sys

from .. import CMD, MODELS, venv_python
from ..audio import media
from ..sync.pipeline import Options, auto_pick, sync
from . import config, tracks
from .storage import Folder, Reach, StorageError, is_remote, split


def tracks_lines(role: str, streams, ref_langs) -> list[str]:
    """One TAB line per audio track: aidx, auto (1 = the sync's pick), language, codec,
    channels, layout, title."""
    auto = auto_pick(role, streams, ref_langs)
    return [track_line(tracks.info(s, s is auto)) for s in streams]


def track_line(t: dict) -> str:
    return "\t".join((str(t["aidx"]), "1" if t["auto"] else "0", t["language"], t["codec"],
                      str(t["channels"]), t["layout"], t["title"]))


def listing_lines(listing: dict) -> list[str]:
    """The `batch --list-tracks` answer, one TAB line per record, the first field its type:
    W warning; E n key ref src ref-error src-error; T n role + a track line; C role count + the track
    fields (language codec channels layout title) + picks ("aidx:exact" per episode, -1 none); D dub, one
    done already (only for an output folder somewhere else)."""
    out = [f"W\t{w}" for w in listing["warnings"]]
    for n, e in enumerate(listing["episodes"]):
        out.append("\t".join(("E", str(n), e["key"], e["ref"], e["src"], e["ref_error"], e["src_error"])))
        for role in ("ref", "src"):
            out += [f"T\t{n}\t{role}\t{track_line(t)}" for t in e[f"{role}_tracks"]]
    for role in ("ref", "src"):
        for c in listing[role]["choices"]:
            picks = ",".join(f"{a}:{int(x)}" for a, x in c["picks"])
            out.append("\t".join(("C", role, str(c["count"]), c["language"], c["codec"],
                                  str(c["channels"]), c["layout"], c["title"], picks)))
    return out


def cmd_probe(args):
    if args.tracks:
        langs = tuple(x.strip() for x in args.ref_lang.split(",") if x.strip())
        with Reach() as at:
            for path in args.files:
                print("\n".join(tracks_lines(args.tracks, media.audio_streams(at(path)), langs)))
        return
    for path in args.files:
        print(path)
        for s in media.audio_streams(path):
            print("  " + s.describe())


def langs_of(args) -> tuple[str, ...]:
    return tuple(x.strip() for x in args.ref_lang.split(",") if x.strip())


def cmd_tracks(args):
    from . import show
    from .batch import MEDIA_EXT
    if all(p.lower().endswith(tuple(MEDIA_EXT)) if is_remote(p) else os.path.isfile(p) for p in args.paths):
        with Reach() as at:
            lines = [x for p in args.paths for x in show.file_tracks(p, langs_of(args), at(p))]
    elif len(args.paths) <= 2:
        lines = show.folder_tracks(args.paths[0], args.paths[-1], langs_of(args))
    else:
        raise media.MediaError("files, or one folder, or the references' folder and the dubs'")
    print("\n".join(lines))


def cmd_review(args):
    if is_remote(args.folder):
        from . import remote
        with remote.workdir() as here:
            outs = Folder(args.folder)
            remote.mirror(outs, here, pages=args.open)
            _review(args, here, outs)
            if args.open and os.path.isfile(os.path.join(here, "index.html")):
                input("Enter closes it ")      # the copies go when this ends
        return
    _review(args, args.folder, None)


def _review(args, folder: str, outs: Folder | None):
    """folder: the reports, here; outs: where they are when that is somewhere else."""
    from . import remote, show
    from .listen import accept
    eps = show.results(folder)
    if args.open:
        page = os.path.join(folder, "index.html")
        if not os.path.isfile(page):
            raise media.MediaError(f"no index.html in {args.folder}")
        print(page)
        show.open_file(page)
        return
    if not args.episodes:
        if args.ok or args.listen:
            sys.exit("error: which episodes? (S01E02 ..., or all)")
        print("\n".join(show.review_text(args.folder, eps)))
        return
    chosen = [e for e in show.choose(eps, args.episodes) if e["report"]]
    if args.listen:
        with Reach() as at:
            made = show.clips([{**e, "ref": at(e["ref"]), "dub": at(e["dub"])} for e in chosen], args.clips_dir)
        print("\n".join(made) or "nothing to listen to")
        if made and not args.clips_dir:
            show.open_file(made[0] if len(made) == 1 else os.path.dirname(made[0]))
    elif args.ok:
        if outs:
            remote.accept_there(outs, folder, [e["report"] for e in chosen])
        for e in chosen:
            if not outs:
                accept(e["report"])
            print(f"{show.label(e['key'])}  OK")
    else:
        print("\n".join(show.review_text(args.folder, show.choose(eps, args.episodes))))


def cmd_config(args):
    if args.changes == ["reset"]:
        config.save(config.standard(config.stems_ready()))
    elif args.changes:
        pairs = [c.partition("=") for c in args.changes]
        if any(not eq for _, eq, _ in pairs):
            sys.exit(f"error: {CMD} config NAME=VALUE ..., or {CMD} config reset")
        config.save({k.strip(): v for k, _, v in pairs})
    print(config.show())


def cmd_cache(args):
    from . import show
    print(show.cache(args.action == "clear"))


def separate_there(args) -> None:
    """--separate-at, for the helper Python, which may run in another folder."""
    if args.separate_at:
        os.environ.update(LLS_SEPARATE_AT=str(Folder(args.separate_at)), LLS_ENV="cloud")


def voices_ready(args) -> None:
    """Refuses before the long work what needs the separated voices when nothing here separates."""
    why = ("--fill me" if args.fill == "me" else "--enhance" if args.enhance
           else "--keep-engine stems" if args.pitch == "keep" and args.keep_engine == "stems" else "")
    ready = (args.ext_python or os.environ.get("LOSSLESSSYNC_EXT_PYTHON") or os.path.isfile(venv_python("venv-sep"))
             or importlib.util.find_spec("soundfile"))
    if why and not ready:
        how = "--cloud" if args.separate_at else "--stems"
        saved = f" (saved: {CMD} config)" if args.saved else ""
        other = "; or --fill silence" if why == "--fill me" else ""
        raise media.MediaError(f"{why}{saved} separates the voice: run `{CMD} setup {how}` first{other}")


def use_saved(args, out_ext: str) -> None:
    """What the saved options changed, said once; and none of them where it cannot apply."""
    if "bit_depth" in args.saved and args.bit_depth == "32f" and (args.codec or out_ext) != "wav":
        args.bit_depth = None
    said = [f"{k.replace('_', '-')} {v}" for k, v in args.saved.items()
            if getattr(args, k, None) == v and v != PLAIN.get(k)
            and (args.pitch != "resample" or k not in ("keep_engine", "verify_deep"))]
    if said:
        print(f"saved options ({CMD} config): {', '.join(said)}")


def make_options(args, **extra) -> Options:
    # the helper Python for stems (flag, environment, or lls setup --stems)
    ext = args.ext_python or os.environ.get("LOSSLESSSYNC_EXT_PYTHON", "")
    if not ext and os.path.isfile(venv_python("venv-sep")):   # lls setup --stems
        ext = venv_python("venv-sep")
    return Options(
        ref_track=args.ref_track if isinstance(args.ref_track, int) else None,
        src_track=args.src_track if isinstance(args.src_track, int) else None, ref_langs=langs_of(args),
        speed=args.speed, pitch=args.pitch, keep_engine=args.keep_engine,
        wsola_tol_ms=args.wsola_tol_ms, wsola_max_ms=args.wsola_max_ms,
        ext_python=ext or sys.executable, sep_model=args.sep_model,
        vocal_engine=args.vocal_engine, hpss=args.hpss, rest_block_ms=args.rest_block_ms,
        rest_interval_ms=args.rest_interval_ms, sep_model_dir=args.sep_model_dir,
        stem_cache_gb=args.stem_cache, fill=args.fill,
        enhance=args.enhance, fade_ms=args.fade_ms,
        fade_opening=args.fade_opening, match_loudness=args.match_loudness,
        verify_deep=args.verify_deep, codec=args.codec, bitrate=args.bitrate,
        bit_depth=args.bit_depth, sample_rate=args.sample_rate,
        language=args.language, tmp_dir=args.tmp, **extra)


def _track(text: str) -> int | str:
    return int(text) if text.strip().isdigit() else text


def _by_words(role: str, path: str, want, langs) -> int | None:
    if not isinstance(want, str):
        return want
    streams = media.audio_streams(path)
    got = tracks.find(streams, want, auto_pick(role, streams, langs)) if streams else None
    if got is None:
        raise media.MediaError(f"{os.path.basename(path)} has no audio track like {want!r} (see {CMD} tracks)")
    return got


def cmd_sync(args):
    if not args.output and not args.analyze_only:
        sys.exit("error: -o/--output is required (or use --analyze-only)")
    separate_there(args)
    if not args.progress:
        use_saved(args, os.path.splitext(args.output or "")[1][1:].lower())
        if not args.analyze_only:
            voices_ready(args)
    from .remote import brought
    with brought(args, _emit() if args.progress else None):
        _sync(args)


def _sync(args):
    args.ref_track = _by_words("ref", args.ref, args.ref_track, langs_of(args))
    args.src_track = _by_words("src", args.src, args.src_track, langs_of(args))
    opt = make_options(args, mux=args.mux, report=args.report, keep_temp=args.keep_temp,
                       analyze_only=args.analyze_only)
    prog = None
    if args.progress:
        from .progress import emit, overall
        def prog(stage, f):
            emit(overall(stage, f), stage)
    sync(args.ref, args.src, args.output, opt, progress=prog)


def cmd_clip(args):
    from .listen import clip
    with Reach() as at:
        print(clip(at(args.ref), at(args.dub), args.start, args.end, args.output))


def cmd_accept(args):
    from . import remote
    from .listen import accept
    for path in args.reports:
        if is_remote(path):
            folder, name = split(path)
            with remote.workdir() as here:
                remote.mirror(Folder(folder), here, pages=True)
                remote.accept_there(Folder(folder), here, [os.path.join(here, name)])
        else:
            accept(path)


def cmd_look(args):
    from .remote import look
    print(look(args.report) if is_remote(args.report) else os.path.abspath(args.report))


def cmd_worker(args):
    python = os.environ.get("LOSSLESSSYNC_EXT_PYTHON") or venv_python("venv-sep")
    if not os.path.isfile(python):
        raise media.MediaError(f"the worker separates voices: run `{CMD} setup --stems` first")
    sys.exit(subprocess.call([python, "-m", "losslesssync.app.worker", "serve", args.queue,
                              "--idle", str(args.idle)]))


def cmd_batch(args):
    from . import console, remote
    from .batch import batch, list_tracks, load_pairs, load_track_map, only
    track_map = load_track_map(args.track_map) if args.track_map else None
    away = args.shared or any(map(is_remote, (args.ref_dir, args.src_dir, args.out_dir)))
    if args.list_tracks and away:
        got, done = remote.tracks_there(args.ref_dir, args.src_dir or args.ref_dir, args.out_dir, args.format,
                                        args.ref_glob, args.src_glob, langs_of(args), track_map)
        print("\n".join([*listing_lines(got), *(f"D\t{d}" for d in done)]))
        return
    if args.list_tracks:
        print("\n".join(listing_lines(list_tracks(args.ref_dir, args.src_dir or args.ref_dir,
                                                  args.ref_glob, args.src_glob, langs_of(args),
                                                  track_map=track_map))))
        return
    if not args.out_dir:
        sys.exit("error: --out-dir is required")
    separate_there(args)
    words = {"ref": args.ref_track, "src": args.src_track}
    if any(isinstance(w, str) for w in words.values()):
        track_map = track_map or {r: {"kind": None, "files": {}} for r in words}
        for role, w in words.items():
            if isinstance(w, str):
                track_map[role]["words"] = w
    if not args.progress:
        use_saved(args, args.format)
        if not args.dry_run:
            voices_ready(args)

    def run(**watched) -> dict:
        if away:
            return remote.run(args.ref_dir, args.src_dir or args.ref_dir, args.out_dir, make_options(args),
                              fmt=args.format, ref_glob=args.ref_glob, src_glob=args.src_glob,
                              overwrite=args.overwrite, mux=args.mux, track_map=track_map,
                              dry_run=args.dry_run, stop_file=args.stop_file,
                              given=load_pairs(args.pairs) if args.pairs else None,
                              only=only(args.only) if args.only else None, **watched)
        return batch(args.ref_dir, args.src_dir or args.ref_dir, args.out_dir, make_options(args),
                     fmt=args.format, ref_glob=args.ref_glob, src_glob=args.src_glob,
                     jobs=args.jobs, overwrite=args.overwrite, mux=args.mux, track_map=track_map,
                     dry_run=args.dry_run, stop_file=args.stop_file,
                     given=load_pairs(args.pairs) if args.pairs else None,
                     only=only(args.only) if args.only else None, **watched)
    if args.progress:
        summary = run(progress=_emit(), event=_event)
    elif console.interactive() and not args.dry_run:
        with console.Watch(1 if away else args.jobs) as w:
            summary = run(progress=w.progress, log_fn=w.log, stop_asked=w.stop, skip=w.skip)
    else:
        summary = run()
    if any(e["check"] for e in summary["episodes"]) and not args.progress:
        print(f"what to listen to: {CMD} review \"{args.out_dir}\"")
    if any(e["status"] == "error" for e in summary["episodes"]):
        sys.exit(1)


def _event(n: int, state: str, *more: str) -> None:
    """One `@episode` TAB line per change of a batch's episode (see batch())."""
    from .progress import event
    event(n, state, *more)


def _emit():
    from .progress import emit
    return emit


def _gb(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(v) or v < 0:
        raise argparse.ArgumentTypeError("must be a finite number >= 0")
    return v


def add_common(s):
    """The options sync and batch share, what most people need first."""
    g = s.add_argument_group("sound")
    g.add_argument("--pitch", default="auto", choices=["auto", "resample", "tempo", "keep"],
                   help="resample = undo PAL speed-up incl. pitch; tempo = keep pitch; "
                        "keep = cut on the resampled source, render it time-stretched "
                        "keeping the original (PAL) pitch")
    g.add_argument("--fill", default="silence", choices=["silence", "ref", "me"],
                   help="what to put where the source has no matching content (default: me when the voices "
                        f"can be separated here, see {CMD} setup --stems, else silence): silence, "
                        "ref (the reference as it is, dialogue included) or me (the "
                        "reference without its vocals: music and effects; separates only "
                        "around the gaps, needs the helper Python or a cloud GPU); the "
                        "track's fades cross-fade into the fill")
    g.add_argument("--enhance", action=argparse.BooleanOptionalAction, default=False,
                   help="bring a TV dub's sound closer to the reference's: EQ against the TV "
                        "chain, the highs it cut, its compression undone on the music and "
                        "effects; the voices keep their timbre (separates both tracks: about "
                        "a minute of GPU per episode)")
    g.add_argument("--match-loudness", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-match-loudness keeps the source's level (default: one constant gain so the synced "
                        "track has the reference's integrated loudness, EBU R128)")
    g = s.add_argument_group("tracks")
    g.add_argument("--ref-track", type=_track, metavar="N|WORDS",
                   help=f"the reference's audio track: its number (a:N in `{CMD} tracks`), or words its "
                        "language, codec, channels or title hold, e.g. \"eng 5.1\"")
    g.add_argument("--src-track", type=_track, metavar="N|WORDS", help="the dub's audio track, the same way")
    g.add_argument("--ref-lang", default="eng,jpn", help="preferred reference languages")
    g.add_argument("--language", default="por", help="language tag of the output track")
    g = s.add_argument_group("output format")
    g.add_argument("--bit-depth", choices=["16", "24", "32f"],
                   help="FLAC/WAV bit depth (default 24; 16 is dithered; 32f, float, is WAV only)")
    g.add_argument("--sample-rate", type=int,
                   help="resample the output to this rate in Hz, e.g. 48000 (default: the dub's)")
    g.add_argument("--codec", choices=list(media.CODECS), help="override output codec")
    g.add_argument("--bitrate", help="bitrate for lossy codecs, e.g. 448k")
    g = s.add_argument_group("advanced")
    g.add_argument("--speed", default="auto",
                   help="auto | pal (25 from 23.976) | pal24 | ntsc | 1 | ratio like 1001/960")
    g.add_argument("--keep-engine", default="auto",
                   choices=["auto", "signalsmith", "wsola", "rubberband", "stems"],
                   help="stretcher when the pitch is kept: signalsmith (Signalsmith Stretch on the "
                        "whole mix, through lls-dsp), wsola (no phase-vocoder smearing, "
                        "timing error bounded by --wsola-tol-ms), rubberband (R3), or stems "
                        "(vocals separated and stretched with WSOLA, the rest with Signalsmith "
                        "Stretch, also for parts at another speed, --pitch auto on a "
                        "pitch-corrected source and --fill ref; needs the helper Python and a "
                        "GPU). auto (default): "
                        "signalsmith when lls-dsp has it, else wsola")
    g.add_argument("--verify-deep", action=argparse.BooleanOptionalAction, default=False,
                   help="stems: also separate the reference's vocals, so verify measures "
                        "more of the windows its dialogue hides (about a minute of GPU)")
    g.add_argument("--stem-cache", type=_gb, default=10.0, metavar="GB",
                   help="stems: keep the separated vocals of every separation done on this "
                        "machine (--keep-engine stems, --enhance, --verify-deep, --fill me) on "
                        "disk (.lls/stem-cache, 24-bit FLAC) up to GB, oldest-used deleted "
                        "first, so a repeat skips the GPU (default 10; 0 = off)")
    g.add_argument("--fade-ms", type=float, default=300.0,
                   help="fade length (ms) where the track meets a gap (default 300)")
    g.add_argument("--fade-opening", action="store_true",
                   help="also fade into the opening titles (default: they start clean)")
    g.add_argument("--vocal-engine", choices=("psola", "wsola"), default="wsola",
                   help="stems: stretcher for the vocals; wsola splices 24 ms frames "
                        "(default), psola repeats whole pitch periods")
    g.add_argument("--hpss", action=argparse.BooleanOptionalAction, default=False,
                   help="stems: split the rest into tonal parts (Signalsmith) and attacks "
                        "(WSOLA, keeps them sharp); default off")
    g.add_argument("--rest-block-ms", type=float, default=0.0,
                   help="stems: Signalsmith block length for the rest (default 120)")
    g.add_argument("--rest-interval-ms", type=float, default=0.0,
                   help="stems: Signalsmith block interval for the rest (default block / 4)")
    g.add_argument("--wsola-tol-ms", type=float, default=5.0,
                   help="WSOLA search tolerance in ms (default 5)")
    g.add_argument("--wsola-max-ms", type=float, default=10.0,
                   help="WSOLA may widen its search up to this (ms) when that gives a "
                        "clearly better splice (default 10; set equal to --wsola-tol-ms "
                        "for a hard bound)")
    g.add_argument("--separate-at", metavar="FOLDER",
                   help=f"separate the voices on another machine, the one running `{CMD} worker FOLDER` "
                        "(REMOTE:path, or a folder both see)")
    g.add_argument("--sep-model", default="melband_roformer_inst_v1e_plus.ckpt",
                   help="audio-separator model (vocals, or music and effects) for --keep-engine stems")
    g.add_argument("--sep-model-dir", default=MODELS,
                   help="where separation models are kept (downloaded on first use)")
    g.add_argument("--ext-python",
                   help="Python with audio-separator and python-stretch, for --keep-engine "
                        "stems (default $LOSSLESSSYNC_EXT_PYTHON, else .lls/<platform>/venv-sep, else "
                        "this Python)")
    g.add_argument("--tmp", help="directory for temporary files (default: next to output)")
    g = s.add_argument_group("for scripts")
    g.add_argument("--progress", action="store_true",
                   help="also print machine-readable lines `@progress FRACTION LABEL` (front ends)")
    return g


USAGE = f"""\
  sync      one episode
  batch     a folder of episodes
  tracks    the audio tracks of files or folders, and which one is used
  review    what to listen to after a batch, clips of it, and marking it OK
  config    the options you want every time (the window has the same)
  cache     the separated voices kept on disk
  worker    separate the voices for other machines (the one with the GPU)

`{CMD} gui` opens the window. `{CMD} COMMAND --help` for the options of one; `{CMD} help` for setup and \
development."""
PLAIN: dict[str, object] = {}     # the shared options' own defaults, before the saved ones


def main(argv=None):
    p = argparse.ArgumentParser(prog=CMD, formatter_class=argparse.RawDescriptionHelpFormatter,
                                usage=f"{CMD} COMMAND ...", epilog=USAGE,
                                description="Sync a dubbed audio track to a reference release "
                                            "using the shared music & effects.")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND", help=argparse.SUPPRESS)

    s = sub.add_parser("sync", usage=f"{CMD} sync --ref FILE --src FILE -o FILE [options]",
                       description="Sync the audio of SRC to the timeline of REF.")
    s.add_argument("--ref", required=True, help="reference file (Blu-ray mkv/m2ts or audio)")
    s.add_argument("--src", required=True, help="file with the audio to sync (TV recording)")
    s.add_argument("-o", "--output", help="output audio (.flac/.wav/.ac3/.eac3/.m4a/.mka)")
    s.add_argument("--mux", help="also write an MKV: reference file + synced track")
    s.add_argument("--report", help="write a report: JSON, or an HTML page if the name ends in .html")
    s.add_argument("--analyze-only", action="store_true", help="only print the edit list")
    s.add_argument("--keep-temp", action="store_true", help="keep the temporary files")
    add_common(s)
    s.set_defaults(fn=cmd_sync)

    b = sub.add_parser("batch", usage=f"{CMD} batch --ref-dir DIR [--src-dir DIR] --out-dir DIR [options]",
                       description="Sync every episode of a folder, paired by the names. "
                       "In a terminal: [s] skips the episode at work, [q] stops after it.")
    b.add_argument("--ref-dir", required=True, help="folder with the reference files; this and the other two may be "
                                                     f"REMOTE:path, a storage of rclone (`{CMD} rclone config`)")
    b.add_argument("--src-dir", help="folder with the sources (default: same as --ref-dir; "
                                     "then EN/PT in the names tells them apart)")
    b.add_argument("--out-dir", help="folder for outputs, reports and logs")
    b.add_argument("--only", metavar="EPISODES", help="only these, e.g. S01E03,S01E05-E08")
    b.add_argument("--shared", action="store_true",
                   help="several machines run this same command on the same folders: each takes "
                        "episodes no other has (always so with REMOTE:path)")
    b.add_argument("--dry-run", action="store_true", help="only show the pairing")
    b.add_argument("--overwrite", action="store_true", help="redo episodes already done")
    b.add_argument("-j", "--jobs", type=int, default=1,
                   help="episodes in parallel (default 1; each already uses all cores); one at a "
                        "time with REMOTE:path or --shared")
    b.add_argument("--format", default="flac", help="output extension (default flac)")
    b.add_argument("--mux", action="store_true", help="also write reference + synced MKV")
    b.add_argument("--ref-glob", help="only reference files matching this, e.g. '* EN.*'")
    b.add_argument("--src-glob", help="only source files matching this, e.g. '* PT.*'")
    g = add_common(b)
    g.add_argument("--list-tracks", action="store_true",
                   help="only list the audio tracks of every pair and the best match of each "
                        "kind of track (TAB lines, see listing_lines); writes nothing")
    g.add_argument("--track-map", help="JSON {\"ref\": {\"kind\": [lang, codec, channels, title]|null, "
                                       "\"files\": {PATH: {\"aidx\": N, \"kind\": KIND}}}, \"src\": ...}: "
                                       "the kind of track chosen for the folder and the hand picks, "
                                       "resolved per episode when it runs (others: "
                                       "--ref-track/--src-track or the automatic pick)")
    g.add_argument("--pairs", help="JSON [{\"key\": NAME, \"ref\": PATH, \"src\": PATH, \"redo\": BOOL}]: "
                                   "the episodes to sync, instead of pairing the folders by name")
    g.add_argument("--stop-file", help="start no other episode once this file exists")
    b.set_defaults(fn=cmd_batch)

    t = sub.add_parser("tracks", description="The audio tracks of files; of folders, the pairs and the "
                                             "track each side would use.")
    t.add_argument("paths", nargs="+", metavar="PATH", help="files, a folder, or the references' and the dubs'")
    t.add_argument("--ref-lang", default="eng,jpn", help="preferred reference languages")
    t.set_defaults(fn=cmd_tracks)

    v = sub.add_parser("review", description="What is worth a listen in a batch's output folder.")
    v.add_argument("folder", metavar="FOLDER", help="the batch's --out-dir")
    v.add_argument("episodes", nargs="*", metavar="EPISODE", help="S01E02 ..., or all")
    v.add_argument("--listen", action="store_true",
                   help="a clip of each stretch: the picture with the dub (the reference is its second "
                        "track), or without one the reference on the left and the dub on the right")
    v.add_argument("--clips-dir", metavar="DIR", help="where the clips go (default: a cache folder, opened)")
    v.add_argument("--ok", action="store_true", help="listened to: nothing left to review")
    v.add_argument("--open", action="store_true", help="open the batch's page")
    v.set_defaults(fn=cmd_review)

    c = sub.add_parser("config", formatter_class=argparse.RawDescriptionHelpFormatter,
                       description="The saved options: sync and batch start from them, and so does the window "
                                   "(close it first).\nAn option on the command line wins.",
                       epilog=f"  {CMD} config                       what is set\n"
                              f"  {CMD} config fill=silence jobs=2   change some\n"
                              f"  {CMD} config reset                 back to the window's defaults")
    c.add_argument("changes", nargs="*", metavar="NAME=VALUE")
    c.set_defaults(fn=cmd_config)

    w = sub.add_parser("worker", description="Separates the voices for other machines, which only need the "
                       "same folder: they run sync or batch with --separate-at FOLDER. For the machine with "
                       f"the GPU, after `{CMD} setup --stems`.")
    w.add_argument("queue", metavar="FOLDER", help="where the audio comes and goes: REMOTE:path, or a folder "
                                                   "both machines see")
    w.add_argument("--idle", type=float, default=0, metavar="MIN", help="end after this long without work")
    w.set_defaults(fn=cmd_worker)

    k = sub.add_parser("cache", description="The separated voices kept on disk, so a repeat skips the GPU.")
    k.add_argument("action", nargs="?", choices=["clear"])
    k.set_defaults(fn=cmd_cache)

    # what front ends and older scripts call
    pr = sub.add_parser("probe")
    pr.add_argument("files", nargs="+")
    pr.add_argument("--tracks", choices=("ref", "src"),
                    help="one TAB line per audio track for that role (the window's list)")
    pr.add_argument("--ref-lang", default="eng,jpn", help="preferred reference languages")
    pr.set_defaults(fn=cmd_probe)
    c = sub.add_parser("clip", description="A short clip of the reference with the synced dub.")
    c.add_argument("--ref", required=True, help="the reference")
    c.add_argument("--dub", required=True, help="the synced track")
    c.add_argument("--start", type=float, required=True, help="seconds")
    c.add_argument("--end", type=float, required=True, help="seconds")
    c.add_argument("-o", "--output", required=True, help="path without an extension")
    c.set_defaults(fn=cmd_clip)
    ok = sub.add_parser("accept", description="Mark synced episodes as listened to.")
    ok.add_argument("reports", nargs="+", help="their JSON reports")
    ok.set_defaults(fn=cmd_accept)
    lk = sub.add_parser("look", description="A report of a remote folder, copied here: prints where.")
    lk.add_argument("report")
    lk.set_defaults(fn=cmd_look)

    argv = sys.argv[1:] if argv is None else argv
    try:
        saved: dict[str, object] = {}
        # the launcher asks for them; a front end (--progress) says all it wants itself
        if os.environ.get("LLS_CONFIG") and argv[:1] in (["sync"], ["batch"]) and "--progress" not in argv:
            ready = config.stems_ready() or any(a.startswith("--separate-at") for a in argv)
            parser = s if argv[0] == "sync" else b
            std, mine = (config.defaults(x) for x in (config.standard(ready), config.load()))
            std, mine = ({k: v for k, v in x.items() if k in _NONE or parser.get_default(k) is not None}
                         for x in (std, mine))
            PLAIN.update(std)
            parser.set_defaults(**{**std, **mine})
            saved = mine
        args = p.parse_args(argv, argparse.Namespace(saved=saved))
        args.fn(args)
    except (media.MediaError, StorageError) as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit("stopped")


_NONE = {"bit_depth", "sample_rate"}   # options whose default is None


if __name__ == "__main__":
    main()
