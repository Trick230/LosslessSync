"""End-to-end sync: analyse, correct speed, segment, render, verify."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import fft as sp_fft

from .. import MODELS
from ..app import report_html
from ..audio import media, mend, wavio
from ..audio.render import render
from ..audio.wavio import read_info
from ..stretch import signalsmith, stems, wsola
from . import bridge, catchup, cuts, enhance, gaps, heard, picture, respeed, review, segments, speed, tune
from .features import ANA_SR, feature_energies, features, pmap, postprocess

SPEED_ALIASES = {"pal": 1001 / 960, "pal24": 25 / 24, "ntsc": 960 / 1001, "1": 1.0, "none": 1.0}


@dataclass
class Options:
    ref_track: int | None = None
    src_track: int | None = None
    ref_langs: tuple[str, ...] = ("eng", "jpn")
    speed: str = "auto"          # auto | pal | pal24 | ntsc | 1 | <float> | <a/b>
    pitch: str = "auto"          # auto | resample | tempo | keep
    keep_engine: str = "auto"    # what stretches: auto (signalsmith if lls-dsp has it, else
                                 # wsola) | signalsmith | wsola | stems
    wsola_tol_ms: float = 5.0    # WSOLA search tolerance (bounds the timing error)...
    wsola_max_ms: float = 10.0
    ext_python: str = ""          # Python with audio-separator and python-stretch (stems)
    sep_model: str = "melband_roformer_inst_v1e_plus.ckpt"
    vocal_engine: str = "wsola"  # stems: vocals stretcher, psola | wsola
    hpss: bool = False           # stems: split the rest into tonal (Signalsmith) and attacks (WSOLA)
    rest_block_ms: float = 0.0   # stems: Signalsmith block and interval (0: its default 120/30)
    rest_interval_ms: float = 0.0
    sep_model_dir: str = MODELS   # ...widened up to this for a clearly better splice
    stem_cache_gb: float = 0     # stems: size limit of the kept vocal stems (0: off)
    fill: str = "silence"        # silence | ref | me (the reference without its vocals)
    enhance: bool = False        # bring the dub's sound closer to the reference's (enhance.py)
    fade_ms: float = 300.0        # fade at edges next to a gap
    fade_opening: bool = False   # also fade into the opening titles
    dropout_fade_ms: float = 10.0  # fade at the edges of a signal dropout
    match_loudness: bool = True  # one constant gain so the track is as loud as the reference
    verify_deep: bool = False    # stems: verify also on the reference without its vocals
    codec: str | None = None
    bitrate: str | None = None
    bit_depth: str | None = None   # flac/wav: 16 | 24 | 32f (wav only); None: 24
    sample_rate: int | None = None  # resample the output (soxr); None: the dub's
    language: str = "por"
    mux: str | None = None
    report: str | None = None
    keep_temp: bool = False
    tmp_dir: str | None = None
    analyze_only: bool = False
    chunk_s: float = 6.0
    step_s: float = 1.5


def parse_speed(s: str) -> float | None:
    s = s.strip().lower()
    if s == "auto":
        return None
    if s in SPEED_ALIASES:
        return SPEED_ALIASES[s]
    return float(Fraction(s))


def fmt_t(t: float) -> str:
    sign = "-" if t < 0 else ""
    t = abs(t)
    return f"{sign}{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


class Log:
    def __init__(self, fn):
        self.fn = fn
        self.t0 = time.time()

    def __call__(self, msg: str):
        self.fn(f"[{time.time() - self.t0:6.1f}s] {msg}")


def verify_window(ref16: np.ndarray, out16: np.ndarray, t: float, win: float = 6.0,
                  sub: float = 3.0, off: float = 0.0) -> float | None:
    """Timing error (s) of out16 against ref16 over [t, t + win], or None. One correlation
    can lock onto a wrong peak (periodic music, the other language's dialogue: up to ~100 ms
    on a perfectly placed track), so the whole window and three overlapping halves are
    measured and only an error that at least three of them agree on is kept. out16 is
    placed at ref time - off."""
    oq = round(off * ANA_SR) / ANA_SR     # on the sample grid: the windows are cut exactly
    rs = [segments.fine_measure(ref16, out16, t, oq, win, max_lag=0.1)]
    rs += [segments.fine_measure(ref16, out16, u, oq, sub, max_lag=0.1)
           for u in np.linspace(t, t + win - sub, 3)]
    v = [r[0] - off for r in rs if r is not None]
    best: list = []
    for c in v:
        # (capped: 70 and 76 ms are two sounds matched by chance, not one error)
        g = [x for x in v if abs(x - c) <= max(0.001, min(review.WIDE_AGREE_S, 0.1 * abs(c)))]
        if len(g) > len(best):
            best = g
    return float(np.median(best)) if len(best) >= 3 else None


def verify(ref16: np.ndarray, out16: np.ndarray, pieces: list[dict], win: float = 6.0,
           step: float = 5.0, rest16: np.ndarray | None = None,
           ref_rest16: np.ndarray | None = None) -> dict:
    """rest16: the source without its vocals, in the pieces' source timing (offset). Where
    the reference's dialogue (another language) hides the shared sound, the windows the
    mix could not measure are measured again on it, and then (ref_rest16, the reference
    without its vocals) on both tracks without their vocals."""
    tp = [(t, next((q for q in pieces if q["start"] <= t + win / 2 <= q["end"]), p)) for p in review.joined(pieces)
          for t in np.arange(p["start"] + 1.0, p["end"] - 1.0 - win + 1e-9, step)]
    ts = [t for t, _ in tp]
    res = pmap(lambda t: verify_window(ref16, out16, t, win), ts)
    n_rest = 0
    if rest16 is not None:
        # (a piece at its own speed has no rest16 timing)
        miss = [i for i, r in enumerate(res) if r is None and "speed" not in tp[i][1]]
        alt = pmap(lambda i: verify_window(ref16, rest16, tp[i][0], win,
                                           off=tp[i][1]["offset"]), miss)
        for i, r in zip(miss, alt):
            if r is not None:
                res[i] = r
                n_rest += 1
        if ref_rest16 is not None:
            miss = [i for i in miss if res[i] is None]
            alt = pmap(lambda i: verify_window(ref_rest16, rest16, tp[i][0], win,
                                               off=tp[i][1]["offset"]), miss)
            for i, r in zip(miss, alt):
                if r is not None:
                    res[i] = r
                    n_rest += 1
    # window centre and signed error (ms), None where nothing could be measured
    points = [[round(float(t) + win / 2, 3), None if r is None else round(r * 1000, 4)]
              for t, r in zip(ts, res)]
    errs = [r for r in res if r is not None]
    if not errs:
        return {"windows": len(ts), "measured": 0, "points": points}
    e = np.abs(np.array(errs)) * 1000
    extra = {"measured_on_rest": n_rest} if rest16 is not None else {}
    return {"windows": len(ts), "measured": len(errs), "points": points, **extra,
            "median_abs_ms": float(np.median(e)), "p95_abs_ms": float(np.percentile(e, 95)),
            "max_abs_ms": float(e.max()), "within_1ms_pct": float((e <= 1.0).mean() * 100)}


def unmeasured_spans(points: list, win: float = 6.0) -> list[tuple[float, float]]:
    """Runs of verify windows that could not be measured, as (start, end) in seconds."""
    spans: list = []
    for c, e in points:
        if e is not None:
            continue
        a, b = c - win / 2, c + win / 2
        if spans and a <= spans[-1][1]:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


NO_MATCH = ("the source shares no audio with the reference: wrong file, episode or audio "
            "track (see --src-track)?")
# below this much of the reference covered AND of the source used, the pair is refused (a
# truncated recording uses most of its source; another episode shares only its titles)
LOW_MATCH_PCT = 40.0


def auto_pick(role: str, streams, ref_langs, explicit: int | None = None):
    """The audio track a sync uses for a role ("ref" or "src")."""
    if role == "ref":
        return media.pick_stream(streams, explicit, ref_langs, avoid=("por",))
    return media.pick_stream(streams, explicit, ("por",))


def uses_stems(out_path, opt: Options) -> bool:
    """Whether a sync separates the source (so the separation can start right away)."""
    return bool(out_path and not opt.analyze_only and opt.pitch == "keep"
                and opt.keep_engine == "stems")


def splits_voice(opt: Options, channels: int) -> bool:
    """Whether whatever is stretched gets its voices and the rest stretched apart, in every
    pitch mode and in the fill too."""
    return opt.keep_engine == "stems" and channels <= 2 and signalsmith.available()


def sync(ref_path: str, src_path: str, out_path: str | None, opt: Options,
         log_fn=print, progress=None, split=None) -> dict:
    """split: a separation already started with stems.start_split (batch mode starts the
    next episode's while this one finishes); it is killed when the sync ends."""
    try:
        return _prepare(ref_path, src_path, out_path, opt, log_fn, progress, split)
    except catchup.Found as e:
        # (without the traceback, which would keep the first pass's sound in memory)
        found = e.with_traceback(None)
    out_dir = os.path.dirname(os.path.abspath(out_path or opt.report or src_path))
    with tempfile.TemporaryDirectory(prefix="losslesssync_", dir=opt.tmp_dir or out_dir,
                                     ignore_cleanup_errors=True) as tmp:
        st, wav = found.stream, os.path.join(tmp, "recording.wav")
        media.decode_to_wav(src_path, st, wav, st.channels, st.sample_rate)
        catchup.repair(wav, found.lates, found.k)
        fixed = dataclasses.replace(st, aidx=0, codec="pcm_f32le")
        return _prepare(ref_path, src_path, out_path, opt, log_fn, progress, None,
                        (wav, fixed, found))


def _prepare(ref_path, src_path, out_path, opt, log_fn, progress, split, repaired=None) -> dict:
    """Start what runs beside the analysis, and clean up after it. repaired: the recording
    with its catch-ups undone (WAV path, stream, what was found), once they are."""
    log = Log(log_fn)
    prog = progress or (lambda stage, frac: None)
    if out_path and not opt.analyze_only:   # refuse a bad format before the long work
        media.encode_args(opt.codec or media.EXT_CODEC.get(os.path.splitext(out_path)[1].lower(), "flac"),
                          opt.bit_depth, opt.sample_rate)
    ref_streams = media.audio_streams(ref_path)
    src_streams = media.audio_streams(src_path)
    ref_st = auto_pick("ref", ref_streams, opt.ref_langs, opt.ref_track)
    src_st = given = auto_pick("src", src_streams, opt.ref_langs, opt.src_track)
    sound = src_path
    if repaired:
        sound, src_st, _ = repaired
    log(f"reference: {ref_st.describe()}")
    log(f"source   : {given.describe()}")

    out_dir = os.path.dirname(os.path.abspath(out_path or opt.report or src_path))
    tmp = tempfile.mkdtemp(prefix="losslesssync_", dir=opt.tmp_dir or out_dir)
    ref_sep = None
    bg: list = []      # background jobs writing into tmp (the early stretch)
    enh: list = []     # the --enhance separations, once started (closed below)
    # one helper Python for all of this sync's separations (a batch already runs its own;
    # not in batch --jobs workers, where each idle server would hold a model in VRAM)
    serve = bool(not split and out_path and not opt.analyze_only
                 and "LOSSLESSSYNC_THREADS" not in os.environ
                 and (uses_stems(out_path, opt) or opt.enhance))
    if out_path and not opt.analyze_only and (uses_stems(out_path, opt) or opt.enhance
                                              or opt.fill == "me"):
        stems.tell_download(opt, log)
    try:
        with stems.persistent_or_none(opt, tmp) if serve else contextlib.nullcontext():
            try:
                if split:
                    log("vocals separation already started in the background")
                elif uses_stems(out_path, opt):
                    split = stems.start_split(sound, src_st, tmp, opt, log)
                elif serve and opt.enhance and src_st.channels <= 2:
                    stems.warm(opt, tmp)      # the model loads during the analysis
                if split and opt.verify_deep and not (opt.enhance and src_st.channels <= 2):
                    ref_sep = stems.RefSeparation(ref_path, ref_st, tmp, opt, split[0])
                return _sync(ref_path, sound, out_path, opt, log, prog, ref_streams, ref_st,
                             src_st, tmp, split, ref_sep, bg, enh,
                             (src_path, given.aidx, repaired and repaired[2]))
            finally:
                for e in enh:             # first: kills its ffmpeg instead of waiting on bg
                    e.close()
                futures_wait(bg)          # an error mid-analysis: let it finish before rmtree
                if ref_sep:
                    ref_sep.close()
                if split:
                    split[0].kill()
    finally:
        if opt.keep_temp:
            log(f"temp files kept in {tmp}")
        else:
            # on Windows the venv launcher returns before the real interpreter has let go
            # of serve.err: retry for a few seconds
            for _ in range(50):
                shutil.rmtree(tmp, ignore_errors=True)
                if not os.path.exists(tmp):
                    break
                time.sleep(0.1)


def _sync(ref_path, src_path, out_path, opt, log, prog, ref_streams, ref_st, src_st, tmp,
          split=None, ref_sep=None, bg=None, enh=None, given=None):
    """given: the source as it was given (path, track, catch-ups undone in src_path)."""
    video, track, undone = given or (src_path, src_st.aidx, None)
    log("decoding analysis audio (mono 16 kHz)...")
    prog("decode", 0.0)
    with ThreadPoolExecutor(1) as dec:     # two ffmpeg processes at once (exit waits)
        src_job = dec.submit(media.decode_mono, src_path, src_st, ANA_SR)
        ref16 = media.decode_mono(ref_path, ref_st, ANA_SR)
        src16 = src_job.result()
    ref_dur = len(ref16) / ANA_SR
    log(f"  ref {fmt_t(ref_dur)}  src {fmt_t(len(src16) / ANA_SR)}")
    ref_e = feature_energies(ref16)        # R and, for the cut points, Rb
    R = postprocess(ref_e, 0.01, 1.0)

    def detect() -> tuple[float, dict]:
        log("detecting speed ratio...")
        prog("speed", 0.0)
        return speed.detect_speed(src16, R, log)

    def match(k: float) -> tuple[list, int]:
        log(f"  using x{k:.7f} for anchor search")
        log("matching anchors over the whole reference...")
        S = features(src16, speed=k)
        act = speed.active_mask(src16, len(S), k)
        anchors = speed.find_anchors(S, R, k, act, opt.chunk_s, opt.step_s,
                                     progress=lambda f: prog("anchors", f))
        n_conf = sum(speed.is_confident(a) for a in anchors)
        log(f"  {len(anchors)} anchors, {n_conf} confident")
        return anchors, n_conf

    # a forced speed is a hint (a nominal frame-rate ratio): refined like a detected one, and
    # dropped for detection when the audio does not follow it over a good part of the overlap
    # (too short an overlap for 30 s chains: the forced speed is kept)
    forced = parse_speed(opt.speed)
    k, speed_scores = detect() if forced is None else (forced, {})
    anchors, n_conf = match(k)
    overlap = min(ref_dur, len(src16) / ANA_SR * k)
    if forced is not None and (n_conf < 2 or overlap >= 60
                               and speed.chain_cover(anchors, k) < 0.25 * overlap):
        log(f"  WARNING: the audio does not follow the chosen speed x{k:.7f}; detecting it")
        k, speed_scores = detect()
        if k != forced:
            anchors, n_conf = match(k)
    if n_conf < 2:
        raise media.MediaError(NO_MATCH)

    k_ref, snapped = speed.refine_speed(anchors, k)
    log(f"  speed refined to x{k_ref:.7f}" + (" (exact ratio)" if snapped else ""))
    k = k_ref

    if opt.pitch == "auto":
        mode, pitch_info = speed.detect_pitch_mode(ref16, src16, anchors, k, opt.chunk_s)
        if abs(k - 1) > 1e-4:
            what = ("speed-up with pitch shift -> resample" if mode == "resample"
                    else "pitch already corrected -> time-stretch")
            log(f"  pitch: {what}"
                f" (shift {pitch_info.get('best_shift_bins')} bins, "
                f"expected {pitch_info.get('expected_shift_bins', 0):.1f})")
        elif abs(pitch_info.get("best_shift_bins") or 0) >= 4:
            sh = pitch_info["best_shift_bins"]
            log(f"  WARNING: source pitch is {sh:+d}/96 octave ({(2 ** (sh / 96) - 1) * 100:+.1f}%) "
                f"off the reference: it was probably time-stretched from PAL with the pitch "
                f"kept; that removes phase coherence, so timing is limited to ~1 ms. "
                f"The original (unstretched) recording would sync sample-exact.")
    elif opt.pitch == "keep":
        # analyse on the plain resampled source (sample-exact); the stretch comes at render
        mode, pitch_info = "resample", {}
    else:
        mode, pitch_info = opt.pitch, {}
    # the fill comes from the reference: shifted to the synced track's pitch (a PAL dub kept
    # at its pitch, or a TV dub time-stretched back with the PAL pitch left in)
    fill_pitch = 1.0
    if (opt.fill in ("ref", "me") or opt.enhance) and out_path and not opt.analyze_only:
        if not pitch_info:
            pitch_info = speed.detect_pitch_mode(ref16, src16, anchors, k, opt.chunk_s)[1]
        fill_pitch = speed.output_pitch(pitch_info, opt.pitch == "keep" or mode == "tempo")

    enh_ref = None
    if opt.enhance and out_path and not opt.analyze_only and src_st.channels <= 2 and enh is not None:
        # as soon as its pitch is known: the reference is decoded and shifted on the CPU
        # while the analysis runs, then separated once the source's separation frees the GPU
        # (keep_pitch fires the split job's GPU-free hook); closed by _prepare() on any error
        enh_ref = stems.EnhanceRef(ref_path, ref_st, src_st.channels, src_st.sample_rate,
                                   fill_pitch, tmp, opt, split[0] if split else None)
        enh.append(enh_ref)
        if not split:
            # no split job to wait for. A wrong episode found later only wastes what the GPU
            # did until then
            enh_ref.gpu_free()

    inter_wav = os.path.join(tmp, "inter.wav")
    for it in range(3):
        log(f"speed-correcting source (x{k:.7f}, {mode})...")
        prog("correct", 0.0)
        inter16 = media.make_intermediate(src_path, src_st, k, mode, inter_wav, ANA_SR)
        segs = segments.build_segments(anchors, k, opt.chunk_s)
        log(f"  {len(segs)} segments; refining offsets (GCC-PHAT)...")
        segments.fine_segments(segs, ref16, inter16, k, opt.chunk_s,
                               progress=lambda f: prog("fine", f))
        slope, n, span = segments.residual_drift(segs)
        log(f"  residual drift {slope * 1e6:+.2f} ppm over {n} windows")
        if abs(slope) > 1e-6 and n >= 6 and span >= 60 and it < 2:
            k *= 1 + slope
            continue
        break
    if not undone:
        lates = catchup.find(ref16, inter16, [(*s.src_core(k, opt.chunk_s), s.offset) for s in segs])
        if lates:
            log("the receiver fell behind at some stops of the signal, and caught up by leaving "
                "sound out. Starting again with that undone:")
            for t in lates:
                log(f"  recording {fmt_t(t.start / k)} - {fmt_t(t.end / k)}: {t.late * 1000:.0f} ms late at first")
            raise catchup.Found(lates, k, src_st)
    bad = mend.mend_wav(inter_wav)
    if bad:
        inter16 = mend.mend_at(inter16, ANA_SR, bad)
        log(f"  {len(bad)} corrupted frame(s) in the recording mended, at "
            + ", ".join(fmt_t(a / k) for a, _ in bad))
    # a stretched source is analysed on Rubber Band's stretch, which keeps cuts and mutes sharp,
    # and rendered from Signalsmith's, which sounds cleaner
    restretch = mode == "tempo" and abs(k - 1) > 1e-4 and signalsmith.available()
    stretches = restretch or (opt.pitch == "keep" and abs(k - 1) > 1e-4)
    enh_dub = None
    if enh_ref and not split and stems.EnhanceDub.possible() and not stretches:
        enh_dub = stems.EnhanceDub(inter_wav, tmp, opt)
        enh.append(enh_dub)
    early = None
    if out_path and not opt.analyze_only and restretch and splits_voice(opt, src_st.channels):
        # with --pitch keep it started before the analysis; here only now is it known to stretch
        stems.tell_download(opt, log)
        try:
            split = stems.start_split(src_path, src_st, tmp, opt, log)
            if enh is not None:
                enh.append(types.SimpleNamespace(close=split[0].kill))
        except (RuntimeError, OSError) as e:
            log(f"  warning: the voices are not separated ({e})")
    if (out_path and not opt.analyze_only and stretches and not split
            and (restretch or opt.keep_engine in ("auto", "signalsmith"))
            and signalsmith.available() and bg is not None):
        # k is final here and the stretch needs nothing else: lls-dsp runs beside the cut
        # points instead of after them
        log("time-stretching source keeping its pitch (Signalsmith Stretch, in the background)...")
        pool = ThreadPoolExecutor(1)
        early = pool.submit(signalsmith_keep, src_path, src_st, k, tmp, opt)
        pool.shutdown(wait=False)
        bg.append(early)
    segs = segments.split_on_jumps(segs, k, opt.chunk_s)
    dropped = [s for s in segs if s.method == "coarse" and len(s.anchors) < 4]
    # an unconfirmed segment whose offset is close to a confirmed neighbour's is that
    # neighbour mis-measured in a weak passage (e.g. dialogue only); let it extend instead
    conf = sorted((s for s in segs if s.method != "coarse"), key=lambda s: s.core(k, opt.chunk_s)[0])
    for s in segs:
        if s.method != "coarse" or s in dropped:
            continue
        c = s.core(k, opt.chunk_s)[0]
        before = [x for x in conf if x.core(k, opt.chunk_s)[0] < c]
        after = [x for x in conf if x.core(k, opt.chunk_s)[0] > c]
        near = ([before[-1]] if before else []) + ([after[0]] if after else [])
        if any(abs(s.offset - x.offset) < 0.5 for x in near):
            dropped.append(s)
    segs = [s for s in segs if s not in dropped]
    segs = segments.drop_ref_nested(segs, k, opt.chunk_s)
    if dropped:
        log(f"  dropped {len(dropped)} unconfirmed segment(s)")
    if not segs:
        raise media.MediaError(NO_MATCH)
    segs = segments.merge_equal(segs, k, opt.chunk_s)

    log("placing cut points...")
    Rb = postprocess(ref_e, 0.01, 0.15)
    del ref_e
    Sb = features(inter16, hp_s=0.15)
    slips: list[gaps.Slip] = []
    segs = gaps.split_on_dropouts(segs, ref16, inter16, Rb, Sb, k, opt.chunk_s, ref_dur,
                                  progress=lambda f: prog("dropouts", f), slips=slips)
    segs = segments.merge_equal(segs, k, opt.chunk_s)
    segs = cuts.place_segments(segs, Rb, Sb, ref_dur, opt.chunk_s, k, ref16, inter16)
    segs = cuts.refine_edges(segs, inter16, ref_dur, ref16)
    log("looking for songs with other voices...")
    segs = tune.find(segs, Rb, Sb, ref16, inter16, ref_dur, log)
    del Rb, Sb
    segs, through = gaps.play_through(segs, ref16, inter16)
    segs, ends = gaps.play_ends(segs, ref16, inter16)
    log("looking for parts at another speed...")
    extra = respeed.find(segs, ref16, inter16, ref_dur, log, stretched=mode != "resample")
    taken = [(x["ref_start"], x["ref_end"]) for x in extra]
    segs, stalled, holes = gaps.close_stalls(segs, ref16, inter16, taken)
    for t0, t1, _ in stalled:
        log(f"  {fmt_t(t0)} - {fmt_t(t1)}: the signal stopped in there: the sound on both sides of the stop is kept")
    segs, late = gaps.play_through(segs, ref16, inter16, taken)
    through = sorted(through + late)
    for t0, t1 in sorted([(a, b) for a, b, _ in through] + ends):
        log(f"  {fmt_t(t0)} - {fmt_t(t1)}: nothing shared, but the source runs on: its own sound is kept")
    segs, seen = picture.close_cuts(segs, ref_path, video, inter16, k, taken)
    for t0, t1, _ in seen:
        log(f"  {fmt_t(t0)} - {fmt_t(t1)}: nothing shared, but the picture shows the cut: the source's sound is kept")
    through = sorted(through + seen + stalled)
    if extra and enh_dub:                 # they carry the full mix: enhance separates the track
        enh_dub.close()
        enh_dub = None
    # a splice of a slip may fall in a mute, or cut the opening short
    muted = gaps.muted_spans(segs, ref16, inter16)
    opening = None if opt.fade_opening else cuts.find_opening(segs, ref16, inter16, ref_dur)
    opens = None if opening is None else segs[opening].ref_start
    segs = gaps.follow_slips(segs, slips, inter16)
    segs = gaps.follow_slips(segs, gaps.find_short_slips(segs, ref16, inter16), inter16)
    segs, played = gaps.play_out(segs, inter16, ref_dur, [x["ref_start"] for x in extra])
    for t in played:
        log(f"  {fmt_t(t)}: no gap, the sound plays on to its end")
    # only the music and effects may stand in for them: the original voices are worse than a stop
    segs, stops = gaps.cut_stalls(segs, ref16, inter16) if opt.fill == "me" else (segs, [])
    muted = [m for m in muted if not any(a < m[1] and m[0] < b for a, b in stops)]
    # pieces, dropouts and the opening after respeed: an edge next to such a part may move
    pieces = [{"start": s.ref_start, "end": s.ref_end, "offset": s.offset} for s in segs]
    drops = sorted(gaps.dropout_gaps(segs, ref16))
    for i in drops:
        pieces[i]["fade_out_ms"] = opt.dropout_fade_ms
        pieces[i + 1]["fade_in_ms"] = opt.dropout_fade_ms
    for p, q in zip(pieces, pieces[1:]):
        if (p["end"], q["start"]) in stops + holes:
            p["fade_out_ms"] = q["fade_in_ms"] = opt.dropout_fade_ms
    dropouts = [{"start": segs[i].ref_end, "end": segs[i + 1].ref_start, "kind": "lost"}
                for i in drops]
    dropouts += [{"start": a, "end": b, "kind": "muted"}
                 for a, b in muted]
    dropouts += [{"start": a, "end": b, "kind": "filled"}
                 for a, b in stops]
    dropouts.sort(key=lambda d: d["start"])
    if dropouts:
        log(f"  {len(dropouts)} signal dropout(s) in the recording:")
        for d in dropouts:
            what = {"lost": "audio lost", "filled": "stopped, filled"}.get(d["kind"], "muted")
            log(f"    {fmt_t(d['start'])} - {fmt_t(d['end'])}  "
                f"({(d['end'] - d['start']) * 1000:.0f} ms, {what})")
    if opening is not None:
        opening = next(i for i, s in enumerate(segs) if s.ref_start <= opens < s.ref_end)
        pieces[opening]["fade_in"] = False
        log(f"  opening titles at {fmt_t(segs[opening].ref_start)}: no fade-in")

    report = {
        "reference": ref_path, "reference_track": ref_st.aidx, "source": video,
        "source_track": track, "speed": k, "speed_fraction": str(Fraction(k).limit_denominator(100000)),
        "speed_scores": speed_scores, "stretch_mode": mode, "pitch": pitch_info,
        "reference_duration": ref_dur, "reference_audio_delay_s": ref_st.start_time,
        "segments": [], "gaps": [], "opening_segment": opening, "dropouts": dropouts,
        "played_through": [[round(x, 3) for x in t] for t in through],
    }
    if undone:
        report["caught_up"] = [{"src_start": t.start / undone.k, "src_end": t.end / undone.k,
                                "late_ms": round(t.late * 1000)} for t in undone.lates]
    covered = 0.0
    prev = 0.0
    rows = [{"ref_start": s.ref_start, "ref_end": s.ref_end,
             "src_start": (s.ref_start - s.offset) / k, "src_end": (s.ref_end - s.offset) / k,
             "offset_s": s.offset, "method": s.method, "spread_ms": s.spread_ms,
             "anchors": len(s.anchors), "fine_windows": len(s.fine)} for s in segs]
    rows += [{"ref_start": x["ref_start"], "ref_end": x["ref_end"],
              "src_start": x["src_start"] / k,
              "src_end": (x["src_start"] + (x["ref_end"] - x["ref_start"]) / x["speed"]) / k,
              "offset_s": x["ref_start"] - x["src_start"], "method": "speed",
              "speed": x["speed"], "spread_ms": None, "anchors": 0,
              "fine_windows": x["windows"]} for x in extra]
    for r in sorted(rows, key=lambda r: r["ref_start"]):
        if r["ref_start"] - prev > 0.01:
            report["gaps"].append({"start": prev, "end": r["ref_start"]})
        prev = r["ref_end"]
        covered += r["ref_end"] - r["ref_start"]
        report["segments"].append(r)
    if ref_dur - prev > 0.01:
        report["gaps"].append({"start": prev, "end": ref_dur})
    report["coverage_pct"] = covered / ref_dur * 100
    src_dur = len(src16) / ANA_SR
    report["source_used_pct"] = covered / k / src_dur * 100

    log_segments(log, report)
    if report["coverage_pct"] < LOW_MATCH_PCT and report["source_used_pct"] < LOW_MATCH_PCT:
        raise media.MediaError(
            f"the source matches only {report['coverage_pct']:.0f}% of the reference and only "
            f"{report['source_used_pct']:.0f}% of the source is used: probably another episode "
            f"(shared titles or credits) or the wrong file")
    if not opt.analyze_only and out_path:
        prog("render", 0.0)               # stretch, fill and render: building the track
        pool = ThreadPoolExecutor(1)
        ref_loud = (pool.submit(media.loudness, ref_path, ref_st,
                                [(p["start"], p["end"]) for p in pieces]
                                + [(x["ref_start"], x["ref_end"]) for x in extra])
                    if opt.match_loudness else None)     # while the source is stretched
        pool.shutdown(wait=False)
        try:
            rest16 = voc_keep = None
            mask = read_info(inter_wav).mask
            if stretches:
                kinds = ([None] if not restretch else
                         ["stems", "signalsmith"] if split else ["signalsmith"])
                for kind in kinds:
                    try:
                        inter_wav, rest16, voc_keep = keep_pitch(
                            src_path, src_st, k, inter16, pieces, tmp, log, report, opt, split,
                            early, kind)
                        break
                    except (RuntimeError, OSError) as e:
                        if not restretch:
                            raise
                        # too short or quiet to line up, or a tool failed: the stretch the
                        # analysis used is complete and already in place
                        log(f"  warning: {kind} stretch not used ({e}); " + (
                            "stretching the whole mix" if kind == "stems" else
                            "keeping Rubber Band's"))
                        if kind == "stems" and split:
                            split[0].kill()
            info = read_info(inter_wav)
            info.mask = info.mask or mask     # lls-dsp writes no channel layout
        except BaseException:
            if ref_loud:                  # do not leave its ffmpeg running behind the error
                futures_wait([ref_loud])
            raise
        codec = opt.codec or media.EXT_CODEC.get(os.path.splitext(out_path)[1].lower(), "flac")
        gain = (match_loudness(ref_loud, inter_wav, info, pieces, extra, codec, log, report,
                resampled=bool(opt.sample_rate) and opt.bit_depth != "32f")
                if ref_loud else 1.0)
        n_out = int(round(ref_dur * info.sr))
        out_pieces = pieces + extra_pieces(src_path, src_st, k, extra, mode, opt, tmp, info, log, bad)
        out_pieces.sort(key=lambda p: p["start"])
        fill = None
        enh_got = None
        bridges: list[dict] = []
        if opt.fill in ("ref", "me"):
            fill_wav = os.path.join(tmp, "fill.wav")
            regions = fill_regions(out_pieces, n_out, info.sr, opt.fade_ms)
            if fill_pitch != 1.0 and regions:
                log(f"  fill: the reference's pitch shifted x{fill_pitch:.5f} "
                    f"({(fill_pitch - 1) * 100:+.2f}%) to match the synced track")
                report["fill_pitch"] = fill_pitch
            # the enhance copy's pitch was shifted whole: not for a fill that keeps the voices
            apart = opt.fill == "ref" and fill_pitch != 1.0 and splits_voice(opt, info.channels)
            enh_got = enh_result(enh_ref, info, log) if regions and not apart else None
            if enh_got:
                shutil.copyfile(enh_got[0], fill_wav)   # already decoded and pitch-shifted
            else:
                media.decode_to_wav(ref_path, ref_st, fill_wav, info.channels, info.sr)
                if fill_pitch != 1.0 and regions:
                    pitch_regions(fill_wav, regions, fill_pitch, tmp, opt.keep_temp,
                                  stretcher(tmp, opt, "fill_pitch", log) if apart else None)
            # the reference was measured in its own channels, the fill plays in the dub's
            loud = report.get("loudness") if ref_st.channels == info.channels else None
            base = fill_base(loud, out_pieces, info, fill_wav, gain)
            matches = fill_match(out_pieces, n_out, info, fill_wav, gain, opt.fade_ms, base)
            if opt.fill == "me":
                # the dub's and the reference's vocals around cut lines go in the same job
                cands, chunks = bridge.spans(out_pieces, n_out, info, fill_wav, opt)
                vocs: list[np.ndarray] = []
                ev = read_info(enh_got[1]).memmap() if enh_got else None
                ok = stems.remove_vocals(fill_wav, regions, tmp, opt, log, chunks, vocs, ev)
                del ev
                if not ok:
                    log("  --fill me: no gaps, or more than 2 channels (cannot separate): "
                        "gaps left silent")
                    fill_wav = None
                elif cands:
                    if enh_dub:           # prepare also takes the moved lines out of them
                        voc_keep, enh_dub = dub_vocals(enh_dub, log), None
                    bridges, skips = bridge.prepare(cands, vocs, info, inter_wav, opt, gain,
                                                   voc_keep)
                    for t, why in skips:
                        log(f"  gap at {fmt_t(t)}: the dub's line is not kept ({why})")
            if fill_wav:
                apply_fill_match(fill_wav, matches, info.sr, opt.fade_ms)
                for m in matches:
                    db = [20 * np.log10(m["gp"]), 20 * np.log10(m["gq"])]
                    ms = [m["lag_p"] * 1000 / info.sr, m["lag_q"] * 1000 / info.sr]
                    if max(map(abs, db)) >= 1.0 or max(map(abs, ms)) >= 1.0:
                        log(f"  fill at {fmt_t(m['a'] / info.sr)}: matched to the dub "
                            f"(p {db[0]:+.1f} dB, {ms[0]:+.0f} ms; q {db[1]:+.1f} dB, "
                            f"{ms[1]:+.0f} ms)")
                if matches:
                    report["fill_match"] = [
                        {"at": m["a"] / info.sr, "base_db": 20 * np.log10(m["base"]),
                         "gain_p_db": 20 * np.log10(m["gp"]),
                         "gain_q_db": 20 * np.log10(m["gq"]),
                         "lag_p_ms": m["lag_p"] * 1000 / info.sr,
                         "lag_q_ms": m["lag_q"] * 1000 / info.sr,
                         "split_s": None if m["split"] is None else m["split"] / info.sr} for m in matches]
                stop = out_pieces[-1]["end"]
                if ("src" not in out_pieces[-1] and 0.01 < ref_dur - stop <= gaps.END_WIN_S
                        and abs(len(inter16) / ANA_SR + segs[-1].offset - ref_dur) <= gaps.END_TOGETHER_S):
                    log(f"  the recording ends at {fmt_t(stop)}: silent from there")
                    silence_from(fill_wav, stop - out_pieces[-1].get("fade_out_ms", opt.fade_ms) / 1000)
            fill = read_info(fill_wav) if fill_wav else None
        log("rendering...")
        out_wav = os.path.join(tmp, "out.wav")
        render(info, bridge.soften(out_pieces, bridges, info.sr), n_out, out_wav, fill,
               fade_ms=opt.fade_ms, gain=gain)
        bridge.add_lines(out_wav, bridges, gain, info.sr, opt.fade_ms)
        out_voc = None
        if enh_dub:
            voc_keep = dub_vocals(enh_dub, log)
        if voc_keep and os.path.exists(voc_keep) and not any("src" in p for p in out_pieces):
            # the dub's vocals on the rendered timeline (enhance excludes the bridge lines'
            # gaps); extra pieces carry the full mix, so those syncs separate the track
            out_voc = os.path.join(tmp, "out_vocals.wav")
            render(read_info(voc_keep), bridge.soften(out_pieces, bridges, info.sr), n_out,
                   out_voc, None, fade_ms=opt.fade_ms, gain=gain)
        for c in bridges:
            log(f"  gap at {fmt_t(c['ref_s'])}: the dub's line kept over the fill "
                f"({c['unused_s'] + c['tail_s']:.1f} s, {c['tail_s']:.1f} s of it moved out of "
                f"the next part's start)")
        if bridges:
            report["bridges"] = [{"ref_s": c["ref_s"], "until_s": c["q_start_out"] / info.sr,
                                  "unused_s": c["unused_s"],
                                  "tail_s": c["tail_s"]} for c in bridges]
        rest_job = None                    # shared_rest, made while the track is enhanced
        if opt.enhance:
            def enh_pair():
                nonlocal rest_job
                got = enh_result(enh_ref, info, log)
                if got and opt.verify_deep and rest16 is not None and not ref_sep:
                    pool = ThreadPoolExecutor(1)
                    rest_job = pool.submit(shared_rest, got, ref16, fill_pitch, log)
                    pool.shutdown(wait=False)
                    if bg is not None:
                        bg.append(rest_job)     # reads the temp files: waited for on an error
                return got

            resampled = bool(opt.sample_rate) and opt.bit_depth != "32f"
            try:
                rep = enhance.run(out_wav, ref_path, ref_st, fill_pitch,
                                  fill_regions(out_pieces, n_out, info.sr, opt.fade_ms), tmp,
                                  opt, log, -(HEADROOM_LOSSY_DB if resampled else
                                              HEADROOM_DB.get(codec, HEADROOM_LOSSY_DB)),
                                  vocals_wav=out_voc, ref=enh_pair)
            except Exception as e:      # opt-in: the synced track stands without it
                log(f"  WARNING: --enhance skipped ({type(e).__name__}: {e})")
                rep = None
            if rep:
                report["enhance"] = rep
        # the encoder runs on one core: it works while verify measures the same file
        enc_pool = ThreadPoolExecutor(1)
        enc = enc_pool.submit(media.encode, out_wav, out_path, codec, opt.bitrate,
                             opt.language, opt.bit_depth, opt.sample_rate)
        enc_pool.shutdown(wait=False)
        try:
            log("verifying result against the reference...")
            prog("verify", 0.0)
            out_st = media.audio_streams(out_wav)[0]
            out16 = media.decode_mono(out_wav, out_st, ANA_SR)
            ref_rest16 = None
            if opt.verify_deep and rest16 is not None:
                try:
                    got = ref_sep.result() if ref_sep else None
                    if rest_job:
                        ref_rest16 = rest_job.result()
                        if bg is not None:
                            bg.remove(rest_job)
                        rest_job = None         # it held the array until the sync's end
                    elif not got:
                        ref_rest16 = shared_rest(enh_result(enh_ref, info, log), ref16,
                                                 fill_pitch, log)
                    if ref_rest16 is not None:
                        raw = voc = None
                    elif got:
                        log("  the reference's vocals were separated while the source was "
                            "stretched")
                        raw, voc = got
                    else:
                        log("separating the reference's vocals for verify...")
                        raw, voc = stems.separate_vocals(ref_path, ref_st, tmp, opt, "ref_sep")
                    if raw:
                        ref_rest16 = (
                            media.decode_mono(raw, media.audio_streams(raw)[0], ANA_SR)
                            - media.decode_mono(voc, media.audio_streams(voc)[0], ANA_SR))
                except (RuntimeError, OSError) as e:
                    if opt.pitch == "keep":
                        raise
                    log(f"  warning: --verify-deep skipped ({e})")
            elif opt.verify_deep:
                log("  --verify-deep needs the source stretched with --keep-engine stems: skipped")
            report["verify"] = verify(ref16, out16, out_pieces, rest16=rest16,
                                      ref_rest16=ref_rest16)
            del rest16, ref_rest16
            v = report["verify"]
            v["searched"] = review.search_unmeasured(ref16, out16, v["points"])
            v["short"] = review.search_short(ref16, out16, pieces)
            # what a song runs on past its proven part is told
            v["run_on"] = [[float(a), float(b)] for s in segs if s.agreed for a, b in
                           ((s.ref_start, s.agreed[0]), (s.agreed[1], s.ref_end)) if b > a]
            songs = [(max(s.ref_start, a), min(s.ref_end, b)) for s in segs if s.method == "tune"
                     for a, b in [s.agreed or (s.ref_start, s.ref_end)]]
            v["songs"] = [[float(a), float(b)] for a, b in songs if tune.check(ref16, out16, a, b)]
            v["silent"] = review.silent(ref16, out16, v["points"])
            try:
                # a line kept over the fill (bridge) is not cut, and its tail left the next piece
                kept = [(b["ref_s"], b["until_s"]) for b in report.get("bridges", [])]
                moved = [(b["until_s"], b["until_s"] + b["tail_s"] + bridge.END_FADE_S)
                         for b in report.get("bridges", [])]
                dub = heard.bands(inter16)
                differs = heard.differs(dub, heard.bands(out16), segs, moved,
                                        max(heard.EDGE_S, opt.fade_ms / 1000))
                v["cuts"] = heard.cut_sounds(
                    dub, segs, ref_dur, kept + [(x["ref_start"], x["ref_end"]) for x in extra])
                v["differs"] = differs
                del dub
            except Exception as e:      # only a check: the track stands without it
                log(f"  warning: the track was not compared with the dub ({type(e).__name__}: {e})")
            if v.get("measured"):
                on_rest = (f" ({v['measured_on_rest']} on the source without its vocals)"
                           if v.get("measured_on_rest") else "")
                log(f"  {v['measured']}/{v['windows']} windows measured{on_rest}: median "
                    f"{v['median_abs_ms']:.3f} ms, p95 {v['p95_abs_ms']:.3f} ms, "
                    f"max {v['max_abs_ms']:.3f} ms, {v['within_1ms_pct']:.1f}% within 1 ms")
            um = unmeasured_spans(v["points"])
            if um:
                log(f"  not measurable (too little shared sound): {len(um)} stretch(es), "
                    f"{sum(b - a for a, b in um):.0f} s in all")
            if rest := review.notes(report):
                log(f"  nothing to do: {rest}")
            todo = review.to_listen(report)
            for x in todo:
                log(f"  listen: {x}")
            if not todo:
                log("  nothing to listen to")
        except BaseException:
            futures_wait([enc])     # no encoder left writing behind the error
            if enc.exception() is None and os.path.exists(out_path):
                os.remove(out_path)
            raise
        log(f"encoding {codec} -> {out_path}")
        prog("encode", 0.0)
        enc.result()
        report["output"] = out_path
        if opt.mux:
            log(f"muxing into {opt.mux}")
            media.mux(ref_path, out_path, opt.mux, ref_st.start_time, len(ref_streams),
                      opt.language)
            report["mux"] = opt.mux
        if abs(ref_st.start_time) > 1e-4:
            log(f"  NOTE: the reference audio track starts at {ref_st.start_time * 1000:+.1f} ms; "
                f"give the synced track the same delay when muxing by hand")
    if opt.report:
        write_report(report, opt.report)
    prog("done", 1.0)
    log("done")
    return report


# the gain never takes the source's sample peak above this; lossy codecs overshoot it
# between samples, so they get more room
HEADROOM_DB = {"flac": 0.1, "wav": 0.1}
HEADROOM_LOSSY_DB = 1.0


def _peak_dbfs(info) -> float:
    """Sample peak of a whole WAV (the pieces plus the few samples around them that the
    render splices in)."""
    m, peak = info.memmap(), 0.0
    for a in range(0, len(m), 1 << 20):
        peak = max(peak, float(np.abs(m[a:a + (1 << 20)]).max(initial=0.0)))
    return 20 * float(np.log10(peak)) if peak > 0 else -200.0


def stretcher(tmp, opt, name, log):
    """stretch(in, out, k) with the voices through WSOLA and the rest through Signalsmith;
    the whole mix through Signalsmith when that fails."""
    def stretch(in_wav, out_wav, k):
        try:
            stretch_apart(in_wav, out_wav, k, tmp, opt, name, log)
        except (RuntimeError, OSError) as e:
            log(f"  warning: {name}: voices not stretched apart ({e}); stretching the whole mix")
            signalsmith.stretch(in_wav, out_wav, k)
    return stretch


def stretch_apart(in_wav, out_wav, k, tmp, opt, name, log):
    """in_wav stretched by k into out_wav, its voices with WSOLA and the rest with
    Signalsmith; the voices exactly in time, the rest within Signalsmith's ~1.5 ms."""
    info = read_info(in_wav)
    voc, voc_k, voc_r, rest, rest_k = (os.path.join(tmp, f"{name}_{s}.wav")
                                       for s in ("voc", "voc_k", "voc_r", "rest", "rest_k"))

    def write(views):
        v, x = views[0], info.memmap()
        for path, f in ((voc, lambda a, b: v[a:b]), (rest, lambda a, b: x[a:b] - v[a:b])):
            w = wavio.WavWriter(path, info.frames, info.channels, info.sr, info.mask)
            for a in range(0, info.frames, 1 << 20):
                w.write(f(a, min(info.frames, a + (1 << 20))))
            w.close()

    stems.tell_download(opt, log)
    try:
        x = info.memmap()
        stems.separate_spans([x], info.sr, info.mask, tmp, opt, name + "_apart", then=write)
        del x
        wsola.stretch(voc, voc_k, k, opt.wsola_tol_ms, opt.wsola_max_ms)
        signalsmith.stretch(rest, rest_k, k)
        # WSOLA runs up to its tolerance early (k > 1) or late on voices: measured against
        # the same voices resampled, which are exactly in time
        media.resample_speed(voc, voc_r, k, info.sr)
        a16, b16 = (media.decode_mono(p, media.audio_streams(p)[0], ANA_SR) for p in (voc_r, voc_k))
        lim = (opt.wsola_max_ms + 5) / 1000
        end = min(len(a16), len(b16)) / ANA_SR - 3.1
        got = [m[0] for m in (segments.fine_measure(a16, b16, t, 0.0, 3.0, max_lag=lim)
                              for t in np.arange(0.1, end, min(1.0, max(end / 10, 0.1))))
               if m is not None and abs(m[0]) < lim]
        lat = float(np.median(got)) if len(got) >= 3 else 0.0
        stems.mix(rest_k, [(voc_k, int(round(lat * info.sr)))], out_wav, int(round(info.frames * k)))
        log(f"  {name}: voices WSOLA (moved {lat * 1000:+.1f} ms, {len(got)} windows), "
            f"rest Signalsmith")
    finally:
        if not opt.keep_temp:
            for p in (voc, voc_k, voc_r, rest, rest_k):
                with contextlib.suppress(OSError):
                    os.remove(p)


def extra_pieces(src_path, src_st, k, extra, mode, opt, tmp, info, log, bad=()) -> list[dict]:
    """Render pieces for the parts at their own speed (respeed.find), each from its own WAV
    of the source corrected by k in the main mode, then resampled by speed. A stretch is
    Signalsmith's (Rubber Band's without it; with the stems engine the voices
    are WSOLA's), its latency measured against
    the piece in the main mode, what the analysis saw. In the tempo mode that piece is a
    finished stretch too, used when Signalsmith fails or cannot be measured.
    bad: the corrupted frames found in the corrected source, mended in the pieces too."""
    out = []
    keep = opt.pitch == "keep" and abs(k - 1) > 1e-4
    tempo = mode == "tempo" and abs(k - 1) > 1e-4
    smith = (tempo or keep) and signalsmith.available()
    sr = src_st.sample_rate
    for i, x in enumerate(extra):
        c = x["speed"]
        ia = x["src_start"] - 1.0
        ib = x["src_start"] + (x["ref_end"] - x["ref_start"]) / c + 1.0
        n0, n1 = max(0, int(np.floor(ia / k * sr))), int(np.ceil(ib / k * sr))
        wav = os.path.join(tmp, f"piece{i}.wav")
        hurt = [((a / k - n0 / sr) * c, (b / k - n0 / sr) * c) for a, b in bad]
        if smith:
            raw = os.path.join(tmp, f"piece{i}_raw.wav")
            media.make_piece(src_path, src_st, n0, n1, 1.0, c, "resample", raw)
            mend.mend_wav_at(raw, hurt)
            try:
                if splits_voice(opt, src_st.channels):
                    stretcher(tmp, opt, f"piece{i}", log)(raw, wav, k)
                else:
                    signalsmith.stretch(raw, wav, k)
            except RuntimeError as e:
                if not tempo:
                    raise
                log(f"  warning: piece {i}: {e}; using Rubber Band's stretch")
                smith = False
            if not opt.keep_temp:
                os.remove(raw)
        if not smith:
            media.make_piece(src_path, src_st, n0, n1, k, c, "keep" if keep else mode, wav)
            mend.mend_wav_at(wav, [(a * k, b * k) for a, b in hurt])
        pi = read_info(wav)
        if pi.sr != info.sr or pi.channels != info.channels:
            raise media.MediaError(f"piece {i}: layout {pi.channels}ch/{pi.sr} Hz differs")
        lat = 0.0
        if keep or smith:
            res_wav = os.path.join(tmp, f"piece{i}_res.wav")
            media.make_piece(src_path, src_st, n0, n1, k, c, mode, res_wav)
            mend.mend_wav_at(res_wav, [(a * k, b * k) for a, b in hurt])
            a16 = media.decode_mono(res_wav, media.audio_streams(res_wav)[0], ANA_SR)
            b16 = media.decode_mono(wav, media.audio_streams(wav)[0], ANA_SR)
            ts = np.arange(1.0, min(len(a16), len(b16)) / ANA_SR - 4.0, 1.0)
            got = [r[0] for r in (segments.fine_measure(a16, b16, t, 0.0, 3.0, max_lag=0.2)
                                  for t in ts) if r is not None]
            if len(got) >= 3:
                lat = float(np.median(got))
            elif tempo:
                log(f"  piece {i}: too short to line up Signalsmith's stretch, using Rubber Band's")
                wav, pi = res_wav, read_info(res_wav)
            else:
                log(f"  piece {i}: stretch latency not measurable, taken as 0")
        # its sample 0 is the corrected source at n0 / sr * k; ref = offset + that * c
        out.append({"start": x["ref_start"], "end": x["ref_end"], "src": pi, "speed": c,
                    "offset": x["offset"] + (n0 / sr * k - x["src_offset"]) * c + lat})
    return out


def match_loudness(ref_loud, inter_wav: str, info, pieces, extra, codec: str, log, report,
                   resampled: bool = False) -> float:
    """The constant gain that gives the synced track the reference's integrated loudness,
    both measured over the synced pieces only (the parts at their own speed included). One
    multiplier for the whole track: no compression or limiting, so the dynamics and the
    sound stay the original's. Capped so it cannot push peaks into clipping."""
    try:
        # the source is measured while the reference's measure (a pool job) still runs
        try:
            src_loud = media.loudness(inter_wav, media.audio_streams(inter_wav)[0],
                                      [(p["start"] - p["offset"], p["end"] - p["offset"])
                                       for p in pieces]
                                      + [(x["src_start"], x["src_start"]
                                          + (x["ref_end"] - x["ref_start"]) / x["speed"])
                                         for x in extra])
        except BaseException:
            futures_wait([ref_loud])  # do not leave its ffmpeg running behind the error
            raise
        ref_loud = ref_loud.result()
    except media.MediaError as e:
        log(f"  loudness: {str(e).splitlines()[0][:200]}")
        ref_loud = src_loud = None
    if not ref_loud or not src_loud:
        log("  loudness: could not measure, gain left at 0 dB")
        report["loudness"] = {"gain_db": 0.0, "measured": False}
        return 1.0
    (ref_i, _), (src_i, _) = ref_loud, src_loud
    src_peak = _peak_dbfs(info)
    want = ref_i - src_i
    room = max(-(HEADROOM_LOSSY_DB if resampled else HEADROOM_DB.get(codec, HEADROOM_LOSSY_DB)) - src_peak, 0.0)
    gain_db = min(want, room)
    log(f"  loudness: reference {ref_i:.1f} LUFS, source {src_i:.1f} LUFS (peak {src_peak:.1f} "
        f"dBFS) -> gain {gain_db:+.2f} dB"
        + (f" (capped from {want:+.2f} dB so the peaks do not clip)" if gain_db < want else ""))
    report["loudness"] = {"measured": True, "reference_lufs": ref_i, "source_lufs": src_i,
                          "source_peak_dbfs": src_peak, "wanted_db": want, "gain_db": gain_db,
                          "capped": gain_db < want, "output_lufs": src_i + gain_db}
    return 10 ** (gain_db / 20)


def write_report(report: dict, path: str):
    """JSON report, or a self-contained HTML page when the path ends in .htm/.html."""
    if path.lower().endswith((".html", ".htm")):
        text = report_html.episode_page(report)
    else:
        text = json.dumps(report, indent=2)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def stretch_latency(inter16, x16, step=5.0):
    """Median offset of a pitch-kept stretch against the resampled source, with the windows."""
    dur = min(len(inter16), len(x16)) / ANA_SR
    ts = np.arange(10.0, dur - 16.0, step)
    res = pmap(lambda t: segments.fine_measure(inter16, x16, t, 0.0, 6.0, max_lag=0.2), ts)
    ok = [(t, r[0]) for t, r in zip(ts, res) if r is not None]
    if len(ok) < 10:
        raise media.MediaError("could not measure the time-stretch latency")
    t, off = (np.array(x) for x in zip(*ok))
    return float(np.median(off)), t, off


def pitch_regions(wav: str, regions: list[tuple[int, int]], ratio: float, tmp: str,
                  keep_temp: bool, stretch=None, pad_s: float = 1.0):
    """Shifts the pitch of wav (in place) over regions only, each cut out with pad_s around
    it (the shifter's warm-up and the seams between regions land in the padding)."""
    info = read_info(wav)
    pad = int(pad_s * info.sr)
    spans = [(max(0, a - pad), min(info.frames, b + pad)) for a, b in regions]
    x = np.memmap(wav, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    raw, shifted = os.path.join(tmp, "fill_pitch_in.wav"), os.path.join(tmp, "fill_pitch.wav")
    w = wavio.WavWriter(raw, sum(b - a for a, b in spans), info.channels, info.sr, info.mask)
    for a, b in spans:
        w.write(x[a:b])
    w.close()
    signalsmith.pitch_shift(raw, shifted, ratio, stretcher=stretch)
    y = read_info(shifted).memmap()
    pos = 0
    for (a, b), (sa, sb) in zip(regions, spans):
        x[a:b] = y[pos + a - sa:pos + b - sa]
        pos += sb - sa
    x.flush()
    del x, y
    if not keep_temp:
        os.remove(raw)
        os.remove(shifted)


def silence_from(wav: str, t: float):
    """Silences the fill from t on: after a recording that ends with the reference, its last
    seconds alone would be a scrap of the closing jingle."""
    info = read_info(wav)
    x = np.memmap(wav, dtype="<f4", mode="r+", offset=info.offset, shape=(info.frames, info.channels))
    x[max(0, int(t * info.sr)):] = 0
    x.flush()


def fill_regions(pieces: list[dict], n_out: int, sr: int, fade_ms: float,
                 margin_s: float = 2.0) -> list[tuple[int, int]]:
    """Frame ranges of the output not covered by pieces (the gaps a fill shows through),
    widened by the fades into them and a margin for the separation's context, merged."""
    pad = int(round((fade_ms * 1e-3 + margin_s) * sr))
    out: list[tuple[int, int]] = []
    cur = 0
    for p in sorted(pieces, key=lambda q: q["start"]):
        n0 = min(max(int(round(p["start"] * sr)), cur), n_out)
        if n0 > cur:
            out.append((cur, n0))
        cur = max(cur, min(int(round(p["end"] * sr)), n_out))
    if cur < n_out:
        out.append((cur, n_out))
    merged: list[tuple[int, int]] = []
    for a, b in out:
        a, b = max(0, a - pad), min(n_out, b + pad)
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


FILL_WINDOW_S = 3.0
FILL_MIN_WINDOW_S = 0.5
FILL_MAX_DB = 6.0
FILL_FRAME_S = 0.25          # the level is the median over frames this long
FILL_MAX_IQR_DB = 6.0        # ...and not trusted when the frames spread more than this
FILL_MIN_FRAMES = 4
FILL_LAG_ZERO_S = 0.005      # a lag this small is noise: left at 0
FILL_SILENCE = 1e-3          # RMS (-60 dBFS) under which a window tells nothing
FILL_LAG_S = 0.05            # the dub's lag against the reference is searched this far
FILL_LAG_MIN_CORR = 0.3
FILL_SPLIT_S = 0.1           # a silent stretch this long is where the fill switches sides
FILL_XFADE_S = 0.05
FILL_RELAX_S = 2.0           # this far from the dub the fill is back at its base level


def flux_lag(d: np.ndarray, r: np.ndarray, sr: int) -> int:
    """How many frames later the dub window d plays than the reference window r (d(t) ~
    r(t - lag), within +-50 ms), from the cross-correlation of their onset fluxes (log
    spectrum, 150-6000 Hz, 2.5 ms hops: pitch and voices matter little); 0 without a clear
    peak."""
    def flux(x):
        m = x.mean(axis=1) if x.ndim == 2 else x
        hop, n = max(1, int(sr * 0.0025)), 2048
        if len(m) < n + 2 * hop:
            return np.zeros(0)
        idx = np.arange(0, len(m) - n, hop)
        z = np.abs(np.fft.rfft(m[idx[:, None] + np.arange(n)] * np.hanning(n), axis=1))
        f = np.fft.rfftfreq(n, 1 / sr)
        return np.maximum(np.diff(np.log(z + 1e-6), axis=0), 0)[:, (f > 150) & (f < 6000)].sum(1)

    fd, fr = flux(d), flux(r)
    n, L = min(len(fd), len(fr)), int(FILL_LAG_S / 0.0025)
    if n < 8 * L:
        return 0
    c = np.zeros(2 * L + 1)
    for i, lag in enumerate(range(-L, L + 1)):
        x = fd[max(0, lag):n + min(0, lag)]
        y = fr[max(0, -lag):n - max(0, lag)]
        x, y = x - x.mean(), y - y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        c[i] = (x * y).sum() / den if den > 0 else 0.0
    i = int(c.argmax())
    far = np.r_[c[:max(0, i - 3)], c[i + 4:]]
    if c[i] < FILL_LAG_MIN_CORR or (len(far) and c[i] < far.max() + 0.1):
        return 0
    lag = int(round((i - L) * 0.0025 * sr))
    return 0 if abs(lag) <= FILL_LAG_ZERO_S * sr else lag


def fill_base(loud: dict | None, pieces: list[dict], info, fill_wav: str, gain: float) -> float:
    """The gain that puts the whole reference at the synced track's loudness: 1 when the track
    was matched to it. Without a loudness measure, the median level difference of the dub
    (x gain) and the reference over 250 ms frames all along the pieces."""
    if loud and loud["measured"]:
        return float(10 ** ((loud["output_lufs"] - loud["reference_lufs"]) / 20))
    dub, ref = info.memmap(), read_info(fill_wav).memmap()
    h = int(FILL_FRAME_S * info.sr)
    diff = []
    for p in pieces:
        if "src" in p:
            continue
        off = int(round(p["offset"] * info.sr))
        lo, hi = max(int(p["start"] * info.sr), off, 0), min(int(p["end"] * info.sr), len(ref), len(dub) + off)
        for a in range(lo, hi - h + 1, 4 * h):
            d = np.sqrt((dub[a - off:a - off + h].astype(np.float64) ** 2).mean()) * gain
            r = np.sqrt((ref[a:a + h].astype(np.float64) ** 2).mean())
            if d > FILL_SILENCE and r > FILL_SILENCE:
                diff.append(d / r)
    return float(np.median(diff)) if len(diff) >= FILL_MIN_FRAMES else 1.0


def fill_match(pieces: list[dict], n_out: int, info, fill_wav: str, gain: float,
               fade_ms: float, base: float = 1.0) -> list[dict]:
    """Per gap, the level and the timing of the fill against the dub on each side: over up to
    3 s inside the piece next to the gap (past its fade), the dub (x gain) against fill_wav
    (the whole reference). {'a','b' (gap frames), 'gp','gq' (linear gains, each clamped to
    +-6 dB around base), 'lag_p','lag_q' (frames the dub is later than the fill), 'base'
    (fill_base), 'outer' (at the track's start or end)}. A side without a usable window takes
    the other side's values, else base and 0; the track's own start and end have no dub to
    match: base there."""
    base_db = 20 * np.log10(base)
    sr = info.sr
    F = max(1, int(round(fade_ms * 1e-3 * sr)))
    W, M = int(FILL_WINDOW_S * sr), int(FILL_MIN_WINDOW_S * sr)
    dub, ref = info.memmap(), read_info(fill_wav).memmap()
    def side(p, a, b):
        """(gain, lag) of the dub against the fill over out frames a..b, or None: the median
        of the dB differences of 250 ms frames (a frame under -60 dBFS on either side left
        out), not trusted when they spread over 6 dB (IQR) or fewer than 4 are left."""
        if p is None or "src" in p or b - a < M:
            return None
        off = int(round(p["offset"] * sr))
        if a - off < 0 or b - off > len(dub) or b > len(ref):
            return None
        d = dub[a - off:b - off].astype(np.float64) * gain
        r = ref[a:b].astype(np.float64)
        h = int(FILL_FRAME_S * sr)
        n = (b - a) // h
        ed = np.sqrt((d[:n * h] ** 2).reshape(n, h, -1).mean(axis=(1, 2)))
        er = np.sqrt((r[:n * h] ** 2).reshape(n, h, -1).mean(axis=(1, 2)))
        ok = (ed > FILL_SILENCE) & (er > FILL_SILENCE)
        if ok.sum() < FILL_MIN_FRAMES:
            return None
        diff = 20 * np.log10(ed[ok] / er[ok])
        q1, med, q3 = np.percentile(diff, [25, 50, 75])
        if q3 - q1 > FILL_MAX_IQR_DB:
            return None
        db = min(max(float(med), base_db - FILL_MAX_DB), base_db + FILL_MAX_DB)
        return 10 ** (db / 20), flux_lag(d, r, sr)

    out: list[dict] = []
    cur = 0
    prev: dict | None = None

    def fade(p, key):
        return max(1, int(round(p[key] * 1e-3 * sr))) if key in p else F

    def close(a, b, p, q):
        ps = qs = None
        if p is not None:
            e = a - fade(p, "fade_out_ms")
            ps = side(p, max(e - W, int(round(p["start"] * sr))), e)
        if q is not None:
            s0 = b + fade(q, "fade_in_ms")
            qs = side(q, s0, min(s0 + W, int(round(q["end"] * sr)), n_out))
        ps, qs = ps or qs, qs or ps
        (gp, lp), (gq, lq) = ps or (base, 0), qs or (base, 0)
        out.append({"a": a, "b": b, "gp": base if p is None else gp, "gq": base if q is None else gq,
                    "lag_p": lp, "lag_q": lq, "base": base,
                    "outer": p is None or q is None})

    for p in sorted(pieces, key=lambda q: q["start"]):
        n0 = min(max(int(round(p["start"] * sr)), cur), n_out)
        if n0 > cur:
            close(cur, n0, prev, p)
        cur = max(cur, min(int(round(p["end"] * sr)), n_out))
        prev = p
    if cur < n_out:
        close(cur, n_out, prev, None)
    return out


def split_point(seg: np.ndarray, sr: int) -> int | None:
    """Frame (in seg) in the middle of the longest stretch of RMS under -60 dBFS (10 ms
    blocks) that lasts 100 ms or more; None when there is none."""
    h = max(1, sr // 100)
    n = len(seg) // h
    if n == 0:
        return None
    m = seg[:n * h].mean(axis=1) if seg.ndim == 2 else seg[:n * h]
    quiet = np.sqrt((m.astype(np.float64).reshape(n, h) ** 2).mean(axis=1)) < FILL_SILENCE
    best, i = None, 0
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * h >= FILL_SPLIT_S * sr and (best is None or j - i > best[1] - best[0]):
                best = (i, j)
            i = j
        else:
            i += 1
    return None if best is None else (best[0] + best[1]) * h // 2


def apply_fill_match(fill_wav: str, matches: list[dict], sr: int, fade_ms: float):
    """Rewrites fill_wav (in place, after the vocals are removed) around each gap. With a
    silence in the gap (the middle of the longest one is the split): before the split the fill
    as it plays against the piece before (shifted by lag_p, x gp), after it against the piece
    after (lag_q, gq), cross-faded over 50 ms inside the silence. Without one: a single
    version, shifted by the mean lag, or not at all when the two lags differ by more than
    5 ms. gp and gq hold only next to the dub (and over the fades): within 2 s the gain
    returns to base, the reference at the track's loudness; a gap inside the track too short
    for that stays at gp and gq, or goes linearly from one to the other. Adds 'split' (frame,
    or None) to each match."""
    info = read_info(fill_wav)
    x = np.memmap(fill_wav, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    F = max(1, int(round(fade_ms * 1e-3 * sr)))
    X = max(1, int(FILL_XFADE_S * sr / 2))
    R = int(FILL_RELAX_S * sr)
    todo = []
    for i, m in enumerate(matches):
        a, b = m["a"], m["b"]
        cut = split_point(np.asarray(x[a:b]), sr)
        m["split"] = None if cut is None else a + cut
        gp, gq, g0 = m["gp"], m["gq"], m["base"]
        short = b - a <= 2 * R and not m["outer"]
        if gp == gq == g0 == 1.0 and m["lag_p"] == m["lag_q"] == 0:
            continue
        lo = (matches[i - 1]["b"] + a) // 2 if i else 0
        hi = (b + matches[i + 1]["a"]) // 2 if i + 1 < len(matches) else info.frames
        s0, s1 = max(a - F, lo), min(b + F, hi)
        t = np.arange(s0, s1)
        if m["split"] is not None:
            u = np.clip((t - (m["split"] - X)) / (2 * X), 0, 1)
            w = (0.5 + 0.5 * np.cos(np.pi * u)).astype(np.float32)[:, None]
            fp, fq = (gp, gq) if short else (g0, g0)
            ep = np.interp(t, [a, a + R], [gp, fp]).astype(np.float32)[:, None]
            eq = np.interp(t, [b - R, b], [fq, gq]).astype(np.float32)[:, None]
            todo.append((s0, s1, w, _frames(x, s0 - m["lag_p"], s1 - s0) * ep,
                         _frames(x, s0 - m["lag_q"], s1 - s0) * eq))
        else:
            lag = (m["lag_p"] + m["lag_q"]) // 2 \
                if abs(m["lag_p"] - m["lag_q"]) <= FILL_LAG_ZERO_S * sr else 0
            if short:
                g = np.interp(t, [a, b], [gp, gq])
            else:            # at the track's ends gp or gq is g0: only the dub's side bends
                g = g0 + np.interp(t, [a, a + R], [gp - g0, 0]) + np.interp(t, [b - R, b], [0, gq - g0])
            g = g.astype(np.float32)[:, None]
            todo.append((s0, s1, np.ones_like(g), _frames(x, s0 - lag, s1 - s0) * g, 0 * g))
    for s0, s1, w, vp, vq in todo:
        x[s0:s1] = w * vp + (1 - w) * vq
    x.flush()


def _frames(x: np.ndarray, a: int, n: int) -> np.ndarray:
    """n frames of x from frame a, zeros outside it."""
    out = np.zeros((n, x.shape[1]), np.float32)
    s0, s1 = max(a, 0), min(a + n, len(x))
    if s1 > s0:
        out[s0 - a:s1 - a] = x[s0:s1]
    return out


def signalsmith_keep(src_path, src_st, k, tmp, opt):
    """The whole source stretched by k with Signalsmith into tmp/keep.wav: (engine, keep16)."""
    keep_wav = os.path.join(tmp, "keep.wav")
    raw_wav = os.path.join(tmp, "raw.wav")
    media.decode_to_wav(src_path, src_st, raw_wav, src_st.channels, src_st.sample_rate)
    mend.mend_wav(raw_wav)
    engine = signalsmith.stretch(raw_wav, keep_wav, k)
    if not opt.keep_temp:
        os.remove(raw_wav)
    return engine, media.decode_mono(keep_wav, media.audio_streams(keep_wav)[0], ANA_SR)


def keep_pitch(src_path, src_st, k, inter16, pieces, tmp, log, report, opt, split=None,
               early=None, engine_kind=None):
    """Stretch the source to the film timing keeping its pitch (opt.keep_engine) and
    shift the pieces by the stretcher's latency, measured against inter16.
    Returns the stretched WAV and, with stems, the analysis copy of everything but the
    vocals in its timing (for verify), else None. early: signalsmith_keep already running
    (started once k was final). engine_kind: instead of opt.keep_engine."""
    rest16 = voc_out = None
    keep_wav = os.path.join(tmp, "keep.wav")
    kind = engine_kind or opt.keep_engine
    if kind == "auto":
        kind = "signalsmith" if signalsmith.available() else "wsola"
    if early is not None:
        engine, keep16 = early.result()
    elif kind == "stems":
        log("time-stretching source keeping its pitch (separated stems)...")
        split = split or stems.start_split(src_path, src_st, tmp, opt, log)
        n_out = int(round(wavio.read_info(split[1]).frames * k))
        dec = {}
        def measure(path, step):
            dec[path] = media.decode_mono(path, media.audio_streams(path)[0], ANA_SR)
            return stretch_latency(inter16, dec[path], step)[0]
        parts, engine = stems.stretch(split, tmp, k, opt, log, measure)
        (voc_k, lat_v), others = parts[0], parts[1:]
        # latency > 0: content early; every stem is lined up with the vocals
        shifts = [int(round((lat - lat_v) * src_st.sample_rate)) for _, lat in others]
        log("  stem latencies: " + ", ".join(
            f"{name} {lat * 1000:+.3f} ms" for name, (_, lat) in zip(engine["order"], parts)))
        for name, (_, lat) in zip(engine["order"], parts):
            engine[name]["latency_ms"] = lat * 1000
        stems.mix(voc_k, [(p, s) for (p, _), s in zip(others, shifts)], keep_wav, n_out)
        if opt.enhance:               # the dub's vocals on keep.wav's timeline, for enhance
            voc_out = os.path.join(tmp, "keep_vocals.wav")
            stems.mix(voc_k, [], voc_out, n_out)
        if not opt.keep_temp:
            for p, _ in parts:
                os.remove(p)
        # the analysis copy of the mix, from the stem decodes (the resampler is linear)
        # instead of decoding keep.wav again; the other stems get their fractional shift
        # exactly (band-limited, in the frequency domain)
        n16 = int(round(n_out * ANA_SR / src_st.sample_rate))
        rest16 = np.zeros(n16, np.float32)
        for (p, _), shift in zip(others, shifts):
            r16 = dec.pop(p, None)
            if r16 is None:                   # not decoded when its measurement failed
                r16 = media.decode_mono(p, media.audio_streams(p)[0], ANA_SR)
            d = shift * ANA_SR / src_st.sample_rate
            nf = sp_fft.next_fast_len(max(n16, len(r16)) + int(abs(d)) + 64, real=True)
            R16 = sp_fft.rfft(r16, nf, workers=-1)
            del r16
            R16 *= np.exp(-2j * np.pi * np.fft.rfftfreq(nf) * d)
            rest16 += sp_fft.irfft(R16, nf, workers=-1)[:n16].astype(np.float32)
            del R16
        v16 = dec.pop(voc_k)
        keep16 = rest16.copy()
        keep16[:min(n16, len(v16))] += v16[:n16]
        del v16
    elif kind == "signalsmith":
        log("time-stretching source keeping its pitch (Signalsmith Stretch)...")
        engine, keep16 = signalsmith_keep(src_path, src_st, k, tmp, opt)
    else:
        log(f"time-stretching source keeping its pitch (WSOLA, +-{opt.wsola_tol_ms:g} ms, "
            f"up to +-{opt.wsola_max_ms:g} ms)...")
        raw_wav = os.path.join(tmp, "raw.wav")
        media.decode_to_wav(src_path, src_st, raw_wav, src_st.channels, src_st.sample_rate)
        mend.mend_wav(raw_wav)
        engine = wsola.stretch(raw_wav, keep_wav, k, opt.wsola_tol_ms, opt.wsola_max_ms)
        if not opt.keep_temp:
            os.remove(raw_wav)
        keep16 = media.decode_mono(keep_wav, media.audio_streams(keep_wav)[0], ANA_SR)
    lat, t, off = stretch_latency(inter16, keep16)
    dev = np.abs(off - lat) * 1000
    slope = float(np.polyfit(t, off, 1)[0]) if len(t) > 2 else 0.0
    log(f"  stretch latency {lat * 1000:+.3f} ms over {len(off)} windows: "
        f"median deviation {np.median(dev):.3f} ms, p95 {np.percentile(dev, 95):.3f} ms, "
        f"drift {slope * 1e6:+.2f} ppm")
    report["keep_pitch"] = {**engine, "latency_ms": lat * 1000,
                            "windows": len(off), "median_dev_ms": float(np.median(dev)),
                            "p95_dev_ms": float(np.percentile(dev, 95)), "drift_ppm": slope * 1e6}
    if opt.pitch == "keep":
        report["stretch_mode"] = "keep"
    for p in pieces:
        p["offset"] += lat
    return keep_wav, rest16, voc_out


def shared_rest(got, ref16, pitch, log):
    """The reference without its vocals (16 kHz mono, on ref16's timeline) from the
    separation --enhance made, got = (ref, vocals) at the track's pitch, so verify needs none
    of its own. The pitch shifter's own delay is measured and taken out. None: not usable."""
    if not got:
        return None
    mix, voc = (media.decode_mono(p, media.audio_streams(p)[0], ANA_SR) for p in got)
    lat = 0.0
    if pitch != 1.0:
        try:
            lat = stretch_latency(ref16, mix)[0]
        except media.MediaError:
            return None
    n = min(len(mix), len(voc))
    rest = mix[:n] - voc[:n]
    del mix, voc
    s = int(round(lat * ANA_SR))                      # > 0: early, so delayed
    rest = np.concatenate([np.zeros(s, rest.dtype), rest]) if s > 0 else rest[-s:]
    log(f"  the reference's vocals come from the enhance separation ({lat * 1000:+.2f} ms)")
    return rest


def enh_result(enh_ref, info, log):
    """The --enhance reference separation's (ref, vocals) WAVs when it ran and matches the
    track's layout, else None."""
    if not enh_ref:
        return None
    if enh_ref.resolved:               # asked before (fill, then enhance): same answer, no log
        return enh_ref.resolved[0]
    got = None
    try:
        got = enh_ref.result()
        if got:
            ri = read_info(got[0])
            if (ri.channels, ri.sr) != (info.channels, info.sr):
                got = None
    except Exception as e:
        log(f"  WARNING: the enhance reference separation is not used ({type(e).__name__}: {e})")
        got = None
    enh_ref.resolved = (got,)
    return got


def dub_vocals(enh_dub, log) -> str | None:
    """The vocals WAV of stems.EnhanceDub; None when it failed (enhance then separates the
    finished track)."""
    log("waiting for the dub's vocals (enhance)...")
    try:
        return enh_dub.result()
    except media.MediaError as e:
        log(f"  WARNING: the dub's early separation is not used ({e})")
        return None


def log_segments(log, report):
    k = report["speed"]
    log(f"speed x{k:.7f} ({report['speed_fraction']}), mode {report['stretch_mode']}, "
        f"coverage {report['coverage_pct']:.1f}%")
    log("  #  ref start      ref end        src start      src end        offset(ms)   method  spread")
    for i, s in enumerate(report["segments"]):
        sp = f"{s['spread_ms']:.3f}" if s["spread_ms"] is not None else "-"
        log(f"  {i:<2} {fmt_t(s['ref_start'])}  {fmt_t(s['ref_end'])}  {fmt_t(s['src_start'])}  "
            f"{fmt_t(s['src_end'])}  {s['offset_s'] * 1000:11.3f}  {s['method']:<6}  {sp}")
    for g in report["gaps"]:
        log(f"  gap {fmt_t(g['start'])} - {fmt_t(g['end'])} ({g['end'] - g['start']:.2f} s, no source)")
