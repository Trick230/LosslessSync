"""Command line interface."""
from __future__ import annotations

import argparse
import math
import os
import sys

from .. import MODELS, venv_python
from ..audio import media
from ..sync.pipeline import Options, auto_pick, sync
from . import tracks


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
    fields (language codec channels layout title) + picks ("aidx:exact" per episode, -1 none)."""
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
        for path in args.files:
            print("\n".join(tracks_lines(args.tracks, media.audio_streams(path), langs)))
        return
    for path in args.files:
        print(path)
        for s in media.audio_streams(path):
            print("  " + s.describe())


def make_options(args, **extra) -> Options:
    # the helper Python for stems (flag, environment, or lls setup --stems)
    ext = args.ext_python or os.environ.get("LOSSLESSSYNC_EXT_PYTHON", "")
    if not ext and os.path.isfile(venv_python("venv-sep")):   # lls setup --stems
        ext = venv_python("venv-sep")
    return Options(
        ref_track=args.ref_track, src_track=args.src_track,
        ref_langs=tuple(x.strip() for x in args.ref_lang.split(",") if x.strip()),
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


def cmd_sync(args):
    opt = make_options(args, mux=args.mux, report=args.report, keep_temp=args.keep_temp,
                       analyze_only=args.analyze_only)
    if not args.output and not args.analyze_only:
        sys.exit("error: -o/--output is required (or use --analyze-only)")
    prog = None
    if args.progress:
        from .progress import emit, overall
        def prog(stage, f):
            emit(overall(stage, f), stage)
    sync(args.ref, args.src, args.output, opt, progress=prog)


def cmd_clip(args):
    from .listen import clip
    print(clip(args.ref, args.dub, args.start, args.end, args.output))


def cmd_accept(args):
    from .listen import accept
    for path in args.reports:
        accept(path)


def cmd_batch(args):
    from .batch import batch, list_tracks, load_pairs, load_track_map
    if args.list_tracks:
        langs = tuple(x.strip() for x in args.ref_lang.split(",") if x.strip())
        track_map = load_track_map(args.track_map) if args.track_map else None
        print("\n".join(listing_lines(list_tracks(args.ref_dir, args.src_dir or args.ref_dir,
                                                  args.ref_glob, args.src_glob, langs,
                                                  track_map=track_map))))
        return
    if not args.out_dir:
        sys.exit("error: --out-dir is required")
    track_map = load_track_map(args.track_map) if args.track_map else None
    summary = batch(args.ref_dir, args.src_dir or args.ref_dir, args.out_dir, make_options(args),
                    fmt=args.format, ref_glob=args.ref_glob, src_glob=args.src_glob,
                    jobs=args.jobs, overwrite=args.overwrite, mux=args.mux, track_map=track_map,
                    dry_run=args.dry_run, progress=_emit() if args.progress else None,
                    event=_event if args.progress else None, stop_file=args.stop_file,
                    given=load_pairs(args.pairs) if args.pairs else None)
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
    s.add_argument("--ref-track", type=int, help="reference audio track (a:N, see probe)")
    s.add_argument("--ref-lang", default="eng,jpn", help="preferred reference languages")
    s.add_argument("--src-track", type=int, help="source audio track (a:N)")
    s.add_argument("--speed", default="auto",
                   help="auto | pal (25 from 23.976) | pal24 | ntsc | 1 | ratio like 1001/960")
    s.add_argument("--pitch", default="auto", choices=["auto", "resample", "tempo", "keep"],
                   help="resample = undo PAL speed-up incl. pitch; tempo = keep pitch; "
                        "keep = cut on the resampled source, render it time-stretched "
                        "keeping the original (PAL) pitch")
    s.add_argument("--keep-engine", default="auto",
                   choices=["auto", "signalsmith", "wsola", "rubberband", "stems"],
                   help="stretcher for --pitch keep: signalsmith (Signalsmith Stretch on the "
                        "whole mix, through lls-dsp), wsola (no phase-vocoder smearing, "
                        "timing error bounded by --wsola-tol-ms), rubberband (R3), or stems "
                        "(vocals separated and stretched with WSOLA, the rest with Signalsmith "
                        "Stretch; needs the helper Python and a GPU). auto (default): "
                        "signalsmith when lls-dsp has it, else wsola")
    s.add_argument("--ext-python",
                   help="Python with audio-separator and python-stretch, for --keep-engine "
                        "stems (default $LOSSLESSSYNC_EXT_PYTHON, else .lls/<platform>/venv-sep, else "
                        "this Python)")
    s.add_argument("--sep-model", default="vocals_mel_band_roformer.ckpt",
                   help="audio-separator vocals model for --keep-engine stems")
    s.add_argument("--sep-model-dir", default=MODELS,
                   help="where separation models are kept (downloaded on first use)")
    s.add_argument("--stem-cache", type=_gb, default=10.0, metavar="GB",
                   help="stems: keep the separated vocals of every separation done on this "
                        "machine (--keep-engine stems, --enhance, --verify-deep, --fill me) on "
                        "disk (.lls/stem-cache, 24-bit FLAC) up to GB, oldest-used deleted "
                        "first, so a repeat skips the GPU (default 10; 0 = off)")
    s.add_argument("--vocal-engine", choices=("psola", "wsola"), default="wsola",
                   help="stems: stretcher for the vocals; wsola splices 24 ms frames "
                        "(default), psola repeats whole pitch periods")
    s.add_argument("--hpss", action=argparse.BooleanOptionalAction, default=False,
                   help="stems: split the rest into tonal parts (Signalsmith) and attacks "
                        "(WSOLA, keeps them sharp); default off")
    s.add_argument("--rest-block-ms", type=float, default=0.0,
                   help="stems: Signalsmith block length for the rest (default 120)")
    s.add_argument("--rest-interval-ms", type=float, default=0.0,
                   help="stems: Signalsmith block interval for the rest (default block / 4)")
    s.add_argument("--wsola-tol-ms", type=float, default=5.0,
                   help="WSOLA search tolerance in ms (default 5)")
    s.add_argument("--wsola-max-ms", type=float, default=10.0,
                   help="WSOLA may widen its search up to this (ms) when that gives a "
                        "clearly better splice (default 10; set equal to --wsola-tol-ms "
                        "for a hard bound)")
    s.add_argument("--fill", default="silence", choices=["silence", "ref", "me"],
                   help="what to put where the source has no matching content: silence, "
                        "ref (the reference as it is, dialogue included) or me (the "
                        "reference without its vocals: music and effects; separates only "
                        "around the gaps, needs the helper Python or a cloud GPU); the "
                        "track's fades cross-fade into the fill")
    s.add_argument("--enhance", action="store_true",
                   help="bring a TV dub's sound closer to the reference's: EQ against the TV "
                        "chain, the highs it cut, its compression undone on the music and "
                        "effects; the voices keep their timbre (separates both tracks: about "
                        "a minute of GPU per episode)")
    s.add_argument("--fade-ms", type=float, default=300.0,
                   help="fade length (ms) where the track meets a gap (default 300)")
    s.add_argument("--fade-opening", action="store_true",
                   help="also fade into the opening titles (default: they start clean)")
    s.add_argument("--no-match-loudness", dest="match_loudness", action="store_false",
                   help="keep the source's level (default: one constant gain so the synced "
                        "track has the reference's integrated loudness, EBU R128)")
    s.add_argument("--verify-deep", action="store_true",
                   help="stems: also separate the reference's vocals, so verify measures "
                        "more of the windows its dialogue hides (about a minute of GPU)")
    s.add_argument("--codec", choices=list(media.CODECS), help="override output codec")
    s.add_argument("--bitrate", help="bitrate for lossy codecs, e.g. 448k")
    s.add_argument("--bit-depth", choices=["16", "24", "32f"],
                   help="FLAC/WAV bit depth (default 24; 16 is dithered; 32f, float, is WAV only)")
    s.add_argument("--sample-rate", type=int,
                   help="resample the output to this rate in Hz, e.g. 48000 (default: the dub's)")
    s.add_argument("--language", default="por", help="language tag of the output track")
    s.add_argument("--tmp", help="directory for temporary files (default: next to output)")
    s.add_argument("--progress", action="store_true",
                   help="also print machine-readable lines `@progress FRACTION LABEL` (front ends)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="losslesssync",
                                description="Sync a dubbed audio track to a reference release "
                                            "using the shared music & effects.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("probe", help="list audio tracks")
    pr.add_argument("files", nargs="+")
    pr.add_argument("--tracks", choices=("ref", "src"),
                    help="one TAB line per audio track for that role (the window's list)")
    pr.add_argument("--ref-lang", default="eng,jpn", help="preferred reference languages")
    pr.set_defaults(fn=cmd_probe)

    s = sub.add_parser("sync", help="sync SRC audio to the REF timeline")
    s.add_argument("--ref", required=True, help="reference file (Blu-ray mkv/m2ts or audio)")
    s.add_argument("--src", required=True, help="file with the audio to sync (TV recording)")
    s.add_argument("-o", "--output", help="output audio (.flac/.wav/.ac3/.eac3/.m4a/.mka)")
    add_common(s)
    s.add_argument("--mux", help="also write an MKV: reference file + synced track")
    s.add_argument("--report", help="write a report: JSON, or an HTML page if the name ends in .html")
    s.add_argument("--analyze-only", action="store_true", help="only print the edit list")
    s.add_argument("--keep-temp", action="store_true")
    s.set_defaults(fn=cmd_sync)

    b = sub.add_parser("batch", help="sync every episode in a folder")
    b.add_argument("--ref-dir", required=True, help="folder with the reference files")
    b.add_argument("--src-dir", help="folder with the sources (default: same as --ref-dir; "
                                     "then EN/PT in the names tells them apart)")
    b.add_argument("--out-dir", help="folder for outputs, reports and logs (required, except "
                                     "with --list-tracks)")
    b.add_argument("--list-tracks", action="store_true",
                   help="only list the audio tracks of every pair and the best match of each "
                        "kind of track (TAB lines, see listing_lines); writes nothing")
    b.add_argument("--track-map", help="JSON {\"ref\": {\"kind\": [lang, codec, channels, title]|null, "
                                       "\"files\": {PATH: {\"aidx\": N, \"kind\": KIND}}}, \"src\": ...}: "
                                       "the kind of track chosen for the folder and the hand picks, "
                                       "resolved per episode when it runs (others: "
                                       "--ref-track/--src-track or the automatic pick)")
    b.add_argument("--pairs", help="JSON [{\"key\": NAME, \"ref\": PATH, \"src\": PATH, \"redo\": BOOL}]: "
                                   "the episodes to sync, instead of pairing the folders by name")
    b.add_argument("--stop-file", help="start no other episode once this file exists")
    b.add_argument("--ref-glob", help="only reference files matching this, e.g. '* EN.*'")
    b.add_argument("--src-glob", help="only source files matching this, e.g. '* PT.*'")
    b.add_argument("--format", default="flac", help="output extension (default flac)")
    b.add_argument("-j", "--jobs", type=int, default=1,
                   help="episodes in parallel (default 1; each already uses all cores)")
    b.add_argument("--overwrite", action="store_true", help="redo episodes already done")
    b.add_argument("--mux", action="store_true", help="also write reference + synced MKV")
    b.add_argument("--dry-run", action="store_true", help="only show the pairing")
    add_common(b)
    b.set_defaults(fn=cmd_batch)

    c = sub.add_parser("clip", help="a short clip of the reference with the synced dub, to judge the sync by")
    c.add_argument("--ref", required=True, help="the reference")
    c.add_argument("--dub", required=True, help="the synced track")
    c.add_argument("--start", type=float, required=True, help="seconds")
    c.add_argument("--end", type=float, required=True, help="seconds")
    c.add_argument("-o", "--output", required=True, help="path without an extension")
    c.set_defaults(fn=cmd_clip)

    ok = sub.add_parser("accept", help="mark synced episodes as listened to: nothing left to review")
    ok.add_argument("reports", nargs="+", help="their JSON reports")
    ok.set_defaults(fn=cmd_accept)

    g = sub.add_parser("gui", help="open the graphical interface")
    g.set_defaults(fn=lambda a: __import__("losslesssync.app.gui", fromlist=["main"]).main())

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except media.MediaError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
