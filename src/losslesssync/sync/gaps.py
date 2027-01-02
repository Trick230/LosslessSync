"""Signal dropouts and muted spans."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

from . import review
from .features import ANA_SR, pmap
from .segments import Segment, fine_measure, phase_coherent, summarize_fine
from .speed import DROPOUT_MAX_JUMP, HOP, NCC_REG, Anchor, _hann32, parabolic

# ---------------------------------------------------------------- signal dropouts

def _energy_db(x: np.ndarray, t0: float, t1: float, hop: int = 32, win: int = 64):
    """Short-term level (dB) of x between t0 and t1 (s): one value per `hop` samples."""
    sr = ANA_SR
    i0, i1 = int(round(t0 * sr)), int(round(t1 * sr))
    if i0 < 0 or i1 + win > len(x) or i1 <= i0:
        return None
    n = (i1 - i0) // hop
    idx = i0 + np.arange(n)[:, None] * hop + np.arange(win)
    return 10 * np.log10((x[idx] ** 2).mean(1) + 1e-12)




def track_offsets(ref16, src16, Rb, Sb, base_off: float, t0: float, t1: float,
                  win: float = 1.5, step: float = 0.25, max_jump: float = 1.5,
                  min_ncc: float = 0.25, min_ratio: float = 1.1, coarse: int = 4,
                  edge: int = 8, tol: float = 0.002) -> list[tuple]:
    """Offset measured in short sliding ref windows over [t0, t1), searching +-max_jump
    around base_off: (window centre, offset, confidence, method) where it is reliable."""
    fps = 1.0 / HOP
    T = int(round(win * fps))
    L = int(round(max_jump * fps))
    excl = 5
    starts = []
    t = max(0.0, t0)
    while t + win <= t1:
        starts.append(t)
        t += step

    def one(t):
        f = int(round(t * fps))
        g = f - int(round(base_off * fps))
        if f + T > len(Rb) or g - L < 0 or g + T + L > len(Sb):
            return None
        C = Rb[f:f + T]
        Sseg = Sb[g - L:g + T + L]
        num = fftconvolve(Sseg, C[::-1], mode="valid", axes=0).sum(1)
        e = np.concatenate([[0.0], np.cumsum((Sseg * Sseg).sum(1))])
        es = e[T:] - e[:-T]
        B = C.shape[1]
        ncc = num / (np.sqrt(es + NCC_REG * T * B) * (np.sqrt(float((C * C).sum())) + 1e-9))
        j = int(np.argmax(ncc))
        v2 = ncc.copy()
        v2[max(0, j - excl):j + excl + 1] = -np.inf
        second = float(v2.max()) if np.isfinite(v2).any() else 0.0
        if ncc[j] >= min_ncc and ncc[j] >= min_ratio * max(second, 1e-3):
            off = base_off + (L - (j + parabolic(ncc, j))) / fps
            res = fine_measure(ref16, src16, t, off, win, max_lag=0.03)
            if res is not None:
                return (t + win / 2, res[0], res[1], res[2])
        return None

    # Measure on a coarse grid first and fill in the full grid only between neighbours
    # that disagree (or where a window failed). Dropouts only move the offset forward and
    # edits leave windows unmatched, so two coarse windows at one offset cannot have a
    # change between them. The dense grid is used at both ends of the range and for
    # `edge` windows on both sides of every disagreement, so a short run next to a change
    # still gets the consecutive measurements offset_runs needs to confirm it.
    n = len(starts)
    first = sorted(set(range(0, n, coarse)) | set(range(min(n, edge)))
                   | set(range(max(0, n - edge), n)))
    res = dict(zip(first, pmap(lambda i: one(starts[i]), first)))
    fill: set = set()
    for i, j in zip(first, first[1:]):
        a, b = res[i], res[j]
        if j - i > 1 and (a is None or b is None or abs(a[1] - b[1]) >= tol):
            fill.update(range(max(0, i - edge), min(n, j + edge + 1)))
    redo = sorted(fill - res.keys())
    res.update(zip(redo, pmap(lambda i: one(starts[i]), redo)))
    return [res[i] for i in sorted(res) if res[i] is not None]


def offset_runs(obs: list[tuple], tol: float = 0.004, min_n: int = 4) -> list[list[tuple]]:
    """Split time-ordered offset measurements into runs of one constant offset.

    A new run starts only once min_n consecutive measurements agree on a new value, so a
    single bad window (straddling a dropout, weak passage) cannot start or end a run."""
    runs: list[list[tuple]] = []
    cur: list[tuple] = []
    pend: list[tuple] = []

    def level(r):
        return float(np.median([o[1] for o in r[-8:]]))

    for o in obs:
        if cur and abs(o[1] - level(cur)) < tol:
            cur.append(o)
            pend = []
            continue
        if pend and abs(o[1] - level(pend)) >= tol:
            pend = []
        pend.append(o)
        if len(pend) >= min_n:
            if cur:
                runs.append(cur)
            cur, pend = pend, []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if len(r) >= min_n]
    merged: list[list[tuple]] = []
    for r in runs:
        if merged and abs(level(merged[-1]) - level(r)) < tol:
            merged[-1] = merged[-1] + r
        else:
            merged.append(r)
    return merged


def _monotonic_runs(runs: list[list[tuple]], max_jump: float,
                    tol: float = 0.004, ref16=None, src16=None) -> list[list[tuple]]:
    """Keep the runs that a recording with dropouts can produce: lost audio only ever moves
    the offset forward (by at most max_jump), so a run that steps back, or one that sits
    between two runs at the same offset, is a false match (repeated music, weak passage).
    Only a stop of the signal, where the reference plays, sets the offset back, by its length at most.
    The shorter run of each offending pair is dropped; equal neighbours are merged."""
    runs = [list(r) for r in runs]

    def level(r):
        return float(np.median([o[1] for o in r]))

    def stopped(a, b):
        back = level(a) - level(b)
        if src16 is None or not STALL_MIN_S <= back <= STALL_MAX_S:
            return False
        # both on the source, half a window out: the windows at a run's end may reach into the stop
        stops = [(x, y) for x, y in _stalls(src16, a[-1][0] - a[-1][1] - 0.75, b[0][0] - b[0][1] + 0.75)
                 if _plays(ref16, x + level(a), y + level(a))]
        return (bool(stops) and stops[-1][1] - stops[0][0] <= STALL_SPAN_S
                and sum(y - x for x, y in stops) >= back - STALL_JUMP_S)

    while True:
        merged: list[list[tuple]] = []
        for r in runs:
            if merged and abs(level(merged[-1]) - level(r)) < tol:
                merged[-1] = merged[-1] + r
            else:
                merged.append(r)
        runs = merged
        bad = next((i for i in range(len(runs) - 1)
                    if not 0.0 < level(runs[i + 1]) - level(runs[i]) <= max_jump
                    and not stopped(runs[i], runs[i + 1])), None)
        if bad is None:
            return runs
        if bad > 0 and abs(level(runs[bad + 1]) - level(runs[bad - 1])) < tol:
            del runs[bad]   # a detour between two runs at one offset
        else:
            del runs[bad if len(runs[bad]) < len(runs[bad + 1]) else bad + 1]


SLIP_MAX_S = 0.05  # a detour this small cannot be repeated music ...
SLIP_MIN_S = 20.0  # ... and one this long is worth its two splices. Real mixes hold many shorter ones, of
#                    4-12 ms: too small to hear, and following them would cut the music every few seconds


@dataclass
class Slip:
    """A stretch the source's mix plays some ms away from what surrounds it. Its splices go
    somewhere in start and in end."""
    around: float                   # the offset of what surrounds it (s)
    start: tuple[float, float]
    end: tuple[float, float]
    obs: list[tuple]


def _take_slips(runs: list[list[tuple]]) -> tuple[list[list[tuple]], list[Slip]]:
    """The runs without the slips, and those: only between two runs at one offset, where
    the recording spends more time than in the slip (or it is they that wander from it)."""
    def level(r):
        return float(np.median([o[1] for o in r]))

    rest, slips = runs[:1], []
    for r, after in zip(runs[1:], [*runs[2:], None]):
        before = rest[-1]
        if after and abs(level(before) - level(after)) < 0.004:
            base = level(before + after)
            held = sum(len(q) for q in runs if abs(level(q) - base) < 0.004)
            if (0.004 <= abs(level(r) - base) <= SLIP_MAX_S and held > len(r) and r[-1][0] - r[0][0] >= SLIP_MIN_S
                    and sum(o[3] == "phat" for o in r) >= 0.5 * len(r)):
                slips.append(Slip(base, (before[-1][0], r[0][0]), (r[-1][0], after[0][0]), r))
                continue
        rest.append(r)
    return rest, slips


SHORT_SLIP_S = 0.015   # a shorter slip is followed from here on, where it starts to be heard
SHORT_SLIP_N = 5       # ... with this many windows (1.5 s, one every 0.25 s) at one place, ...
SHORT_SLIP_STRONG = 2  # ... this many of them beyond any chance peak (review.WIDE_PHAT) ...
SHORT_SLIP_PHAT = 6.5  # ... and the others from here on, as they agree
SHORT_SLIP_REACH_S = 5.0   # how far from them its splices may go; stretches closer than two of these are one


def find_short_slips(segs: list[Segment], ref16, src16) -> list[Slip]:
    """Slips too short for _take_slips: one sound or scene of the dub laid some ms away. Only where
    the waveform itself says so, with nothing in place, and in place right before and after."""
    win, m, near = int(1.5 * ANA_SR), int(SLIP_MAX_S * ANA_SR), int(0.002 * ANA_SR)
    rival = int(SHORT_SLIP_S * ANA_SR) - near       # (a slow pulse, a bit off, peaks a period away too)
    hann = _hann32(win)
    slips: list[Slip] = []
    for s in segs:
        if s.method == "tune":      # placed by its rhythm: other voices
            continue
        shift = int(round(s.offset * ANA_SR))

        def one(t: float, shift: int = shift) -> tuple[float, float, float] | None:
            i = int(t * ANA_SR)
            a, b = ref16[i:i + win], src16[max(0, i - shift):max(0, i - shift + win)]
            if len(a) < win or len(b) < win:
                return None
            c = np.abs(review._phat(a * hann, b * hann, m))     # dubs turn some sounds upside down
            here = float(c[m - near:m + near + 1].max())
            if here >= review.SHORT_HERE:
                return t + win / ANA_SR / 2, 0.0, here
            j = int(c.argmax())
            early = (j - m) / ANA_SR
            if c[j] < SHORT_SLIP_PHAT or abs(early) >= 0.004 and c[m - rival:m + rival + 1].max() >= review.SHORT_HERE:
                return None
            return t + win / ANA_SR / 2, early, float(c[j])

        seen = [x for x in pmap(one, np.arange(s.ref_start, s.ref_end - win / ANA_SR, 0.25)) if x]
        runs: list[list[tuple[float, float, float]]] = []
        for x in seen:
            if runs and abs(x[1] - runs[-1][0][1]) < 0.002 and x[0] - runs[-1][-1][0] <= 2 * SHORT_SLIP_REACH_S:
                runs[-1].append(x)
            else:
                runs.append([x])
        for before, r, after in zip(runs, runs[1:], runs[2:]):
            if (len(r) < SHORT_SLIP_N or sum(p >= review.WIDE_PHAT for _, _, p in r) < SHORT_SLIP_STRONG
                    or abs(r[0][1]) < SHORT_SLIP_S
                    or max(abs(before[-1][1]), abs(after[0][1])) >= 0.004):
                continue
            slips.append(Slip(s.offset, (max(before[-1][0], r[0][0] - SHORT_SLIP_REACH_S), r[0][0]),
                              (r[-1][0], min(after[0][0], r[-1][0] + SHORT_SLIP_REACH_S)),
                              [(c, s.offset + early, p, "phat") for c, early, p in r]))
    return slips


def follow_slips(segs: list[Segment], slips: list[Slip], src16) -> list[Segment]:
    """The placed segments with the slips spliced in: pieces that touch, no audio lost. Each
    splice goes where the source is quietest."""
    def quietest(span: tuple[float, float], offset: float) -> float:
        e = _energy_db(src16, span[0] - offset, span[1] - offset, 80, 320)
        return span[0] if e is None or not len(e) else span[0] + 0.01 + int(np.argmin(e)) * 80 / ANA_SR

    out = list(segs)
    for x in sorted(slips, key=lambda x: x.start):
        i = next((i for i, s in enumerate(out) if abs(s.offset - x.around) < 0.004
                  and s.ref_start < x.start[0] and x.end[1] < s.ref_end), None)
        if i is None:
            continue
        s = out[i]
        a, b = quietest(x.start, s.offset), quietest(x.end, s.offset)
        slip = Segment(anchors=[], fine=[(c - o, o, cf, m) for c, o, cf, m in x.obs])
        summarize_fine(slip)
        slip.ref_start, slip.ref_end = a, b
        out[i:i + 1] = [replace(s, ref_end=a), slip, replace(s, ref_start=b)]
    return out


TRIM_MIN_S = 30.0  # least left of a segment cut where a better one overlaps it


def split_on_dropouts(segs: list[Segment], ref16, src16, Rb, Sb, k: float, chunk_s: float,
                      ref_dur: float, max_jump: float = DROPOUT_MAX_JUMP, progress=None,
                      slips: list[Slip] | None = None) -> list[Segment]:
    """Re-segment on a fine time grid so that signal dropouts in the recording (lost audio
    shifts everything after it a little) become their own cuts, even several in a row.

    Each segment is tracked from the end of its predecessor to the start of its successor,
    so short pieces between dropouts that the coarse 6 s anchors could not confirm are
    recovered. The slips found go to slips, for follow_slips() once the segments are placed."""
    segs = sorted(segs, key=lambda s: s.core(k, chunk_s)[0])
    found: list[Segment] = []
    for i, s in enumerate(segs):
        if progress:
            progress(i / max(1, len(segs)))
        lo = segs[i - 1].core(k, chunk_s)[1] if i > 0 else 0.0
        hi = segs[i + 1].core(k, chunk_s)[0] if i + 1 < len(segs) else ref_dur
        obs = track_offsets(ref16, src16, Rb, Sb, s.offset, lo, hi, max_jump=max_jump)
        runs = offset_runs(obs)
        if phase_coherent(s):
            # lost audio does not change what the source is: in a phase-coherent recording
            # a run matched only by levels is unrelated audio (another programme after
            # the episode), not the episode after a dropout
            def fits(r, base=s.offset):
                lock = sum(o[3] == "phat" for o in r)
                # at the segment's own offset it is the episode, where little keeps its phase
                own = abs(np.median([o[1] for o in r]) - base) < 0.002
                return lock >= max(2, (0.25 if own else 0.5) * len(r))
            runs = [r for r in runs if fits(r)]
        runs, slipped = _take_slips(runs)
        if slips is not None:
            slips += slipped
        runs = _monotonic_runs(runs, max_jump, ref16=ref16, src16=src16)
        if not runs:
            found.append(s)
            continue
        for r in runs:
            anchors = [Anchor(src_raw=(c - chunk_s / 2 - o) / k, ref=c - chunk_s / 2,
                              ncc=1.0, ratio=10.0) for c, o, _, _ in r]
            n = Segment(anchors=anchors, fine=[(c - o, o, cf, m) for c, o, cf, m in r])
            summarize_fine(n)
            found.append(n)
    # the same stretch can be found from two neighbouring searches: the better one keeps it, and
    # the other what it has outside it, if that is most of it, all on one side and long enough
    # not to be a false match that ran into the better one
    def overlap(a: Segment, b: Segment) -> bool:
        (a0, a1), (b0, b1) = a.core(k, chunk_s), b.core(k, chunk_s)
        return min(a1, b1) - max(a0, b0) > 0.5

    keep: list[Segment] = []
    while found:
        found.sort(key=lambda s: -len(s.fine))
        s = found.pop(0)
        better = next((b for b in keep if overlap(s, b)), None)
        if better is None:
            keep.append(s)
            continue
        (a0, a1), (b0, b1) = s.core(k, chunk_s), better.core(k, chunk_s)
        anchors = [a for a in s.anchors if not b0 <= a.ref + chunk_s / 2 <= b1]
        fine = [f for f in s.fine if not b0 <= f[0] + f[1] <= b1]
        if not anchors or not fine:
            continue
        rest = Segment(anchors=anchors, fine=fine)
        summarize_fine(rest)
        r0, r1 = rest.core(k, chunk_s)
        if r1 - r0 >= max(TRIM_MIN_S, 0.5 * (a1 - a0)) and not overlap(rest, better):
            found.append(rest)  # back in the queue, at its new size
    return sorted(keep, key=lambda s: s.core(k, chunk_s)[0])


PLAY_OUT_JUMP_S = 0.3   # shorter holes pass in the cross-fade of the two sides
PLAY_OUT_S = 8.0        # how far past the hole the sound may play on, out of step by its length
PLAY_OUT_DB = 25.0      # over: this far under its level at the hole ...
PLAY_OUT_QUIET_S = 0.2  # ... for this long
PLAY_OUT_MIN_S = 2.0    # it sounds this long past the hole, longer than any hole ...
PLAY_OUT_RISE_DB = 6.0  # ... and only dies away: speech and a tune rise again after each dip


def play_out(segs: list[Segment], src16, ref_dur: float,
             taken: list[float] | None = None) -> tuple[list[Segment], list[float]]:
    """(segments, where a hole was closed). The source runs on across a hole and is over a few
    seconds later, dying away, as when a broadcast shortens the last note of a song: a hole there
    would interrupt the note, and after it there is nothing left to keep in step. So the first
    side plays on until the source falls quiet, in place of the second. taken: reference times
    where parts that are not in segs start."""
    out, closed = list(segs), []
    i = 0
    while i + 1 < len(out):
        a, b = out[i], out[i + 1]
        s0 = a.ref_end - a.offset
        i += 1
        if not (PLAY_OUT_JUMP_S <= b.ref_start - a.ref_end <= DROPOUT_MAX_JUMP + 0.05
                and abs(b.ref_start - b.offset - s0) < 0.05
                and b.ref_end - b.ref_start <= PLAY_OUT_S):
            continue
        hop = ANA_SR // 50
        before = _energy_db(src16, s0 - 1.0, s0, hop, hop)
        if before is None or not len(before):
            continue
        m = round(PLAY_OUT_S * ANA_SR)
        x = src16[round(s0 * ANA_SR):][:m + hop]      # the recording may end with the song
        after = _energy_db(np.pad(x, (0, m + hop - len(x))), 0.0, PLAY_OUT_S, hop, hop)
        n = round(PLAY_OUT_QUIET_S * ANA_SR / hop)
        low = after < np.median(before) - PLAY_OUT_DB
        quiet = np.convolve(low, np.ones(n), "valid") > n - 0.5
        if not quiet.any():
            continue
        q = int(quiet.argmax())
        w = ANA_SR // 10
        level = _energy_db(src16, s0 - 0.5, s0 + q * hop / ANA_SR - 0.1, w, w)
        if (q * hop < PLAY_OUT_MIN_S * ANA_SR or level is None
                or (level - np.minimum.accumulate(level)).max() > PLAY_OUT_RISE_DB):
            continue
        s1 = max(s0 + q * hop / ANA_SR, b.ref_end - b.offset)
        nxt = out[i + 1] if i + 1 < len(out) else None
        room = min([t for t in taken or [] if t > a.ref_end]
                   + [nxt.ref_start if nxt else ref_dur])
        # all there is to hear of the second side is played, and nothing of what follows
        if (not low[q:int((b.ref_end - b.offset - s0) * ANA_SR / hop)].all() or s1 + a.offset > room
                or nxt and s1 > nxt.ref_start - nxt.offset):
            continue
        closed.append(a.ref_end)
        i -= 1
        out[i:i + 2] = [replace(a, ref_end=s1 + a.offset)]
    return out, closed


THROUGH_MIN_S = 0.3       # shortest hole looked at: below, an edge is only a little off
THROUGH_JUMP_S = 0.25     # the source beside a hole is as long as the hole, to this
THROUGH_STRAY_S = 2.0     # a piece this short at an offset of its own, beside the hole, is a mismatch
DRIFT, DRIFT_MIN_S = 0.01, 4.0    # a speed that far off, over that long, is respeed.find's to place
STRAY_GAP_S = 0.1         # ... this close to the piece it belongs with
DEAD_S = 1.0              # the signal is gone when for this long the source is ...
DEAD_DB = 30.0            # ... this far under the reference, or ...
STEADY_DB = 1.5           # ... level to this (static, hum); programme moves by far more


def _signal_lost(src16, ref16, s0: float, r0: float, dur: float) -> bool:
    """Whether the source has a stretch of silence or of steady noise where the reference plays."""
    hop = ANA_SR // 20
    dur = min(dur, *((len(z) - hop - 1) / ANA_SR - t for z, t in ((src16, s0), (ref16, r0))))
    x, y = (_energy_db(z, t, t + dur, hop, hop) for z, t in ((src16, s0), (ref16, r0)))
    n = round(DEAD_S * ANA_SR / hop)
    if x is None or y is None:
        return True
    if min(len(x), len(y)) < n:
        return bool(np.median(x) < np.median(y) - DEAD_DB)
    m = min(len(x), len(y))
    X, Y = (np.lib.stride_tricks.sliding_window_view(z[:m], n) for z in (x, y))
    quiet = X.max(1) < np.median(Y, axis=1) - DEAD_DB
    steady = np.ptp(X, axis=1) < STEADY_DB
    return bool((quiet | (steady & (np.ptp(Y, axis=1) >= 2 * STEADY_DB))).any())


END_MIN_S = 3.0           # shortest unused opening or ending worth checking
END_MAX_S = 120.0         # the part of it next to the segment that is compared
END_WIN_S = 8.0           # its far end is checked over this much
END_LAG_S = 3.0           # ... against the same sound this far to either side
END_SIGMA = 4.5           # ... which its own place must beat by this many deviations
END_TOGETHER_S = 5.0      # a source that stops this close to the reference's end was cut there as its ending
SCRAP_S = 1.5             # less than this after its last pause is the start of a phrase it cuts off
PAUSE_S = 0.25            # ... a pause being this long ...
PAUSE_DB = 15.0           # ... and this far under the level of the ending
MOVED_MIN_S = 10.0        # shortest ending looked for at an offset of its own
MOVED_TOL_S = 0.005       # its parts must agree on that offset to this
MOVED_CLEAR = 10.0        # deviations the peak stands out by when two parts are enough ...
MOVED_FAIR = 5.0          # ... and when all three agree
MOVED_BAND = (100.0, 7000.0)
END_BANDS = ((60.0, 300.0), (300.0, 3400.0), (3500.0, 7000.0))
CUT_LEFT_S = 120.0        # the reference goes on this long, more than credits, after a recording cut off
CUT_TOL = 2               # its voices pause where the reference's do, to this many 100 ms steps ...
CUT_LIKE = 0.3            # ... and their levels correlate this much


def _onsets(x) -> np.ndarray:
    """Rises of level per band, every 10 ms: what two dubs over the same music have in common."""
    hop, out = ANA_SR // 100, []
    for band in END_BANDS:
        y = sosfiltfilt(butter(4, band, "bandpass", fs=ANA_SR, output="sos"), x)
        n = len(y) // hop
        db = 10 * np.log10((y[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-8)
        out.append(np.maximum(np.diff(db, prepend=db[0]), 0.0))
    return np.array(out)


def _belongs(src16, ref16, offset: float, t0: float, t1: float) -> bool:
    """Whether the source over [t0, t1] of the reference is the same scene, at that offset."""
    lag, pad = round(END_LAG_S * 100), END_LAG_S
    a, b = round((t0 - offset) * ANA_SR), round((t1 - offset) * ANA_SR)
    x = np.asarray(src16[max(a, 0):b], float)
    i0, i1 = round((t0 - pad) * ANA_SR), round((t1 + pad) * ANA_SR)
    y = np.asarray(ref16[max(i0, 0):i1], float)
    y = np.pad(y, (max(-i0, 0), max(i1 - len(ref16), 0)))
    if len(x) < 2 * ANA_SR or len(y) < len(x):
        return False
    X, Y = _onsets(x), _onsets(y)
    n = X.shape[1]
    c = np.zeros(min(2 * lag + 1, Y.shape[1] - n + 1))
    for u, v in zip(X, Y):
        w = np.lib.stride_tricks.sliding_window_view(v, n)[:len(c)]
        u = u - u.mean()
        c += (w @ u) / (w.std(1) * np.sqrt(n) * np.sqrt((u ** 2).sum()) + 1e-9)
    if len(c) <= lag:
        return False
    k = int(np.argmax(c))
    return abs(k - lag) <= 4 and c[k] > np.median(c) + END_SIGMA * c.std()


def _speaks_along(src16, ref16, offset: float, t0: float, t1: float) -> bool:
    """Whether the voices over [t0, t1] of the reference pause in both at the same moments. Two
    languages share no more than that. Another scene passes one time in ten, so it is only for a
    short rest of a recording that was in place until then."""
    hop, pad = ANA_SR // 10, round(END_LAG_S * 10)
    a, b = round((t0 - offset) * ANA_SR), round(t0 * ANA_SR) - pad * hop
    n = round((t1 - t0) * ANA_SR) // hop
    if a < 0 or b < 0 or a + n * hop > len(src16) or b + (n + 2 * pad) * hop > len(ref16):
        return False
    x, y = (10 * np.log10((np.asarray(z, float).reshape(-1, hop) ** 2).mean(1) + 1e-8)
            for z in (src16[a:a + n * hop], ref16[b:b + (n + 2 * pad) * hop]))
    w = np.lib.stride_tricks.sliding_window_view(y, n)
    c = (w @ (x - x.mean())) / (w.std(1) * x.std() * n + 1e-9)
    k = int(np.argmax(c))
    return abs(k - pad) <= CUT_TOL and c[k] > CUT_LIKE


def _shift(x, y) -> tuple[float, float]:
    """(seconds x comes later in y, deviations the peak stands out by), of either polarity.
    Without a window: an announcer over the middle must not outweigh the clean edges."""
    n = 2 * max(len(x), len(y))
    c = np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n))
    f = np.fft.rfftfreq(n, 1 / ANA_SR)
    c = np.where((f > MOVED_BAND[0]) & (f < MOVED_BAND[1]), c / (np.abs(c) + 1e-12), 0)
    r = np.fft.irfft(c, n)
    lag = round(END_LAG_S * ANA_SR)
    r = np.concatenate((r[-lag:], r[:lag + 1]))
    k = int(np.abs(r).argmax())
    return (k - lag) / ANA_SR, float(abs(r[k]) / (r.std() + 1e-12))


def _moved(src16, ref16, offset: float, t0: float) -> float | None:
    """How much later than at offset the source's ending from t0 on plays, when it is the
    reference's: the whole and the last quarter must agree, and the quarter before it too
    unless both are clear. So must its far end: an advert after the credits is not theirs."""
    a, b = round((t0 - offset) * ANA_SR), round(t0 * ANA_SR)
    n = min(len(src16) - a, len(ref16) - b)
    if not MOVED_MIN_S <= n / ANA_SR <= END_MAX_S:
        return None
    (d, c), (d1, c1), (d2, c2), (d3, _) = (
        _shift(np.asarray(src16[a + i:a + j], float), np.asarray(ref16[b + i:b + j], float))
        for i, j in ((0, n), (n // 2, 3 * n // 4), (3 * n // 4, n),
                     (n - round(END_WIN_S * ANA_SR), n)))
    if max(abs(d - d2), abs(d - d3)) > MOVED_TOL_S:
        return None
    third = abs(d - d1) <= MOVED_TOL_S and min(c, c1, c2) >= MOVED_FAIR
    return d if third or min(c, c2) >= MOVED_CLEAR else None


def _scrap(x) -> float:
    """Seconds to leave out at the end of x, the last of a recording: what follows its last
    pause when that is only a scrap of sound, cut off. The pause keeps PAUSE_S to fade out in."""
    hop = ANA_SR // 20
    n = len(x) // hop
    if not n:
        return 0.0
    level = 10 * np.log10((np.asarray(x[:n * hop], float).reshape(n, hop) ** 2).mean(1) + 1e-10)
    quiet = level < np.median(level) - PAUSE_DB
    end, pause = n, round(PAUSE_S * ANA_SR / hop)
    while end and (n - end) * hop < SCRAP_S * ANA_SR:
        first = end
        while first and quiet[first - 1]:
            first -= 1
        if end - first >= pause:
            return 0.0 if end == n else len(x) / ANA_SR - (first + pause) * hop / ANA_SR
        end = min(first, end - 1)
    return 0.0


def play_ends(segs: list[Segment], ref16, src16) -> tuple[list[Segment], list[tuple[float, float]]]:
    """(segments, stretches added). The source's opening (or ending) is left unused when voices
    cover what it shares with the reference. It is taken, at the offset of the segment beside it,
    when both the whole of it and its far end are the reference's scene there: an advert or
    another programme before the episode is not. An ending whose music sits at another offset
    (the credits, cut differently) becomes a segment of its own. The last seconds of a recording
    cut off in mid-episode may be voices alone: their pauses tell. A short rest of a source that
    stops when the reference does is its own ending (the credits of the dub), whatever it shares,
    but for the start of a phrase it cuts off."""
    out = list(segs)
    added: list[tuple[float, float]] = []
    if not out:
        return out, added
    a, z = out[0], out[-1]
    t0, t1 = max(a.offset, 0.0), a.ref_start
    if (a.method != "coarse" and t1 - t0 >= END_MIN_S
            and not _signal_lost(src16, ref16, t0 - a.offset, t0, t1 - t0)
            and _belongs(src16, ref16, a.offset, max(t0, t1 - END_MAX_S), t1)
            and _belongs(src16, ref16, a.offset, t0, min(t0 + END_WIN_S, a.ref_end))):
        out[0] = replace(a, ref_start=t0)
        added.append((t0, t1))
    ref_end, src_end = len(ref16) / ANA_SR, len(src16) / ANA_SR + z.offset
    t0, t1 = z.ref_end, min(ref_end, src_end)
    if z.method == "coarse":
        return out, added
    if (0 < t1 - t0 <= END_WIN_S and abs(ref_end - src_end) <= END_TOGETHER_S
            and not _signal_lost(src16, ref16, t0 - z.offset, t0, t1 - t0)):
        i = max(0, round((t1 - END_WIN_S - z.offset) * ANA_SR))
        t1 -= _scrap(src16[i:round((t1 - z.offset) * ANA_SR)])
        if t1 > t0:
            out[-1] = replace(out[-1], ref_end=t1)
            added.append((t0, t1))
        return out, added
    if t1 - t0 < END_MIN_S:
        return out, added
    cut_off = t1 - t0 <= END_WIN_S and len(ref16) / ANA_SR - t1 >= CUT_LEFT_S
    if (not _signal_lost(src16, ref16, t0 - z.offset, t0, t1 - t0)
            and (_belongs(src16, ref16, z.offset, t0, min(t1, t0 + END_MAX_S))
                 and _belongs(src16, ref16, z.offset, max(t1 - END_WIN_S, z.ref_start), t1)
                 or cut_off and _speaks_along(src16, ref16, z.offset, t0, t1))):
        out[-1] = replace(out[-1], ref_end=t1)
        added.append((t0, t1))
        return out, added
    d = _moved(src16, ref16, z.offset, t0)
    if d is not None:
        offset, t0 = z.offset + d, t0 + max(d, 0.0)
        t1 = min(len(ref16) / ANA_SR, len(src16) / ANA_SR + offset)
        if not _signal_lost(src16, ref16, t0 - offset, t0, t1 - t0):
            out.append(Segment([], offset=offset, ref_start=t0, ref_end=t1, method="phat"))
            added.append((t0, t1))
    return out, added


def _quietest(x, s0: float, dur: float, step: float) -> float:
    """Seconds into [s0, s0 + dur] of the source where leaving it, and entering it again `step`
    later, is quietest. In blocks: a hole may last minutes."""
    best, at = np.inf, 0.0
    for t in np.arange(0.0, dur, 30.0):
        d = min(30.0, dur - t)
        e = [_energy_db(x, s0 + t + u, s0 + t + u + d, 80, 320) for u in {0.0, step}]
        if any(v is None or not len(v) for v in e):
            continue
        lev = np.max(e, axis=0)
        k = int(np.argmin(lev))
        if lev[k] < best:
            best, at = float(lev[k]), t + 0.01 + k * 80 / ANA_SR
    return min(at, dur)


def play_through(segs: list[Segment], ref16, src16, taken=None
                 ) -> tuple[list[Segment], list[tuple[float, float, float]]]:
    """(segments, holes closed: start, end, change of offset). Where voices cover what the two
    recordings share, nothing matches and a hole is left; but the source beside it is exactly as long as the hole,
    so the recording was never cut there and its own sound is what belongs in it, not the reference's. The two sides
    meet where the source is quietest. A change of offset that another speed would explain is left
    to respeed.find, until `taken` says which spans of the reference it filled."""
    out, closed = list(segs), []
    i = 0
    while i + 1 < len(out):
        a, b = out[i], out[i + 1]
        hole, jump = b.ref_start - a.ref_end, b.offset - a.offset
        i += 1
        if (hole < THROUGH_MIN_S or abs(jump) > THROUGH_JUMP_S or hole - jump < THROUGH_MIN_S
                or "coarse" in (a.method, b.method)
                or (taken is None and hole >= DRIFT_MIN_S and abs(jump) >= DRIFT * hole)
                or any(t0 < b.ref_start and t1 > a.ref_end for t0, t1 in taken or [])
                or _signal_lost(src16, ref16, a.ref_end - a.offset, a.ref_end, hole - max(jump, 0.0))):
            continue
        t0, t1 = a.ref_end, b.ref_start
        # a stray piece on either side of the hole, between two that agree
        if (i >= 2 and a.ref_end - a.ref_start < THROUGH_STRAY_S
                and abs(out[i - 2].offset - b.offset) < 0.005
                and a.ref_start - out[i - 2].ref_end <= STRAY_GAP_S):
            i -= 1
            del out[i]
            a = out[i - 1]
        elif (i + 1 < len(out) and b.ref_end - b.ref_start < THROUGH_STRAY_S
                and abs(out[i + 1].offset - a.offset) < 0.005
                and out[i + 1].ref_start - b.ref_end <= STRAY_GAP_S):
            del out[i]
            b = out[i]
        jump = b.offset - a.offset
        # audio lost in there (jump > 0) leaves a gap that long, as at any other dropout
        at = t0 + _quietest(src16, t0 - a.offset, t1 - t0 - max(jump, 0.0), max(-jump, 0.0))
        out[i - 1] = replace(a, ref_end=at)
        out[i] = replace(b, ref_start=at + max(jump, 0.0))
        closed.append((t0, t1, jump))
    return out, closed


STALL_DB = -48.0          # the signal stops: under this, ...
STALL_STEP_DB = 18.0      # ... from a sound this much louder, and back to one, at once ...
STALL_FLOOR_DB = -55.0    # ... (louder than this: digital silence would make any fade a hard edge)
STALL_MIN_S = 0.1         # a shorter stop may be a pause between two sounds of a clean recording
STALL_JUMP_S = 0.06       # the source that stops have in excess is as long as they are, to this
STALL_SPAN_S = 10.0       # stops further apart are not one fault; bad stretches hold two, 6 s apart
STALL_MAX_S = 1.5         # longest change of offset looked at


def _stalls(src16, s0: float, s1: float) -> list[tuple[float, float]]:
    """Spans of the source, in [s0, s1], where the signal stops dead and comes back: a hard edge on both sides,
    which the pauses and fades of a programme do not have."""
    hop = 32
    pad = 20
    s0, s1 = max(s0, pad * hop / ANA_SR), min(s1, len(src16) / ANA_SR - pad * hop / ANA_SR)
    e = _energy_db(src16, s0 - pad * hop / ANA_SR, s1 + (pad - 1) * hop / ANA_SR, hop, hop)
    if e is None or not len(e):
        return []
    d = np.diff(np.concatenate([[False], e < STALL_DB, [False]]).astype(np.int8))
    runs: list[list[int]] = []
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        if runs and a - runs[-1][1] <= 1:
            runs[-1][1] = int(b)
        else:
            runs.append([int(a), int(b)])
    out = []
    for a, b in runs:
        if (b - a) * hop / ANA_SR < STALL_MIN_S or a < 8 or b + 8 > len(e):
            continue
        if (min(np.median(e[a - 8:a - 1]), np.median(e[b + 1:b + 8])) - max(np.median(e[a:b]), STALL_FLOOR_DB)
                >= STALL_STEP_DB):
            t = s0 - pad * hop / ANA_SR
            out.append((t + a * hop / ANA_SR, t + b * hop / ANA_SR))
    return out


def _plays(ref16, r0: float, r1: float, active_db: float = -45.0) -> bool:
    e = _energy_db(ref16, r0, r1, 160, 160)
    return e is not None and len(e) > 0 and bool(np.median(e) > active_db)


def close_stalls(segs: list[Segment], ref16, src16, taken=()
                 ) -> tuple[list[Segment], list[tuple[float, float, float]], list[tuple[float, float]]]:
    """(segments, holes closed: start, end, change of offset; what is left of them).
    A recording whose signal stopped while it ran on holds more sound than the reference, by the length
    of the stop: both sides of the hole are its own sound up to there.
    `taken`: spans of the reference that hold another speed."""
    out, closed, left = list(segs), [], []
    for i, (a, b) in enumerate(zip(segs, segs[1:])):
        jump = b.offset - a.offset
        if (b.ref_start - a.ref_end < THROUGH_MIN_S or not STALL_MIN_S <= -jump <= STALL_MAX_S
                or "coarse" in (a.method, b.method)
                or any(x < b.ref_start and y > a.ref_end for x, y in taken)):
            continue
        s0, s1 = a.ref_end - a.offset, b.ref_start - b.offset
        stops = [(x, y) for x, y in _stalls(src16, s0 - 0.1 + jump, s1 + 0.1 - jump)     # an edge may lie in one
                 if y > s0 - 0.1 and x < s1 + 0.1]
        if (not stops or sum(y - x for x, y in stops) < -jump - STALL_JUMP_S
                or stops[-1][1] - stops[0][0] > STALL_SPAN_S):
            continue
        t0, t1 = stops[0][0] + a.offset, stops[-1][1] + b.offset
        if t1 - t0 < STALL_JUMP_S:             # the stop is as long as what is in excess: nothing to fill
            t0 = t1 = 0.5 * (t0 + t1)
        if t0 - a.ref_start < STALL_MIN_S or b.ref_end - t1 < STALL_MIN_S or any(
                y - x >= DEAD_S and _signal_lost(src16, ref16, x - s.offset, x, y - x)
                for s, x, y in ((a, a.ref_end, t0), (b, t1, b.ref_start))):
            continue
        out[i] = replace(out[i], ref_end=t0)
        out[i + 1] = replace(b, ref_start=t1)
        closed.append((a.ref_end, b.ref_start, jump))
        if t1 > t0:
            left.append((t0, t1))
    return out, closed, left


def cut_stalls(segs: list[Segment], ref16, src16) -> tuple[list[Segment], list[tuple[float, float]]]:
    """(segments, spans cut out of them on the reference): where the signal stops and the timing holds, while the
    reference plays. The reference fills them like any other gap."""
    out, cut = [], []
    for s in segs:
        # (a song sung again is checked whole)
        for x, y in _stalls(src16, s.ref_start - s.offset, s.ref_end - s.offset) if s.method != "tune" else []:
            r0, r1 = x + s.offset, y + s.offset
            if r0 - s.ref_start < 0.25 or s.ref_end - r1 < 0.25 or not _plays(ref16, r0, r1):
                continue
            out.append(replace(s, ref_end=r0))
            s = replace(s, ref_start=r1)
            cut.append((r0, r1))
        out.append(s)
    return out, cut


def dropout_gaps(segs: list[Segment], ref16, max_len: float = DROPOUT_MAX_JUMP + 0.05,
                 active_db: float = -45.0) -> set[int]:
    """Indices i whose gap to segs[i + 1] is a signal dropout rather than an edit: the
    source runs on across it (the lost audio just is not there) and the reference has
    programme in it (edits on the Blu-ray side fall in black/silence)."""
    out = set()
    for i, (a, b) in enumerate(zip(segs, segs[1:])):
        gap = b.ref_start - a.ref_end
        s_a, s_b = a.ref_end - a.offset, b.ref_start - b.offset
        if not (0.0 < gap <= max_len and abs(s_b - s_a) < 0.05):
            continue
        m = 0.5 * (a.ref_end + b.ref_start)
        h = max(0.5 * gap, 0.01)
        e = _energy_db(ref16, m - h, m + h, hop=32, win=160)
        if e is not None and len(e) and float(np.median(e)) > active_db:
            out.add(i)
    return out


def muted_spans(segs: list[Segment], ref16, src16, min_len: float = 0.02,
                silent_db: float = -70.0, active_db: float = -45.0,
                edge: float = 0.25) -> list[tuple]:
    """Ref spans where the recording kept its timing but the sound dropped to digital
    silence while the reference has programme (muted dropouts)."""
    hop = 32
    step = hop / ANA_SR
    out = []
    for s in segs:
        last = len(src16) / ANA_SR - 2 * step           # the segment may end with the recording
        e = _energy_db(src16, s.ref_start - s.offset, min(s.ref_end - s.offset, last), hop, hop)
        if e is None:
            continue
        q = np.concatenate([[False], e < silent_db, [False]])
        d = np.diff(q.astype(np.int8))
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if (b - a) * step < min_len:
                continue
            r0 = s.ref_start + a * step
            r1 = s.ref_start + b * step
            if r0 - s.ref_start < edge or s.ref_end - r1 < edge:
                continue   # silence at a cut belongs to the edit, not to a dropout
            er = _energy_db(ref16, r0, r1, hop=160, win=160)
            if er is not None and len(er) and float(np.median(er)) > active_db:
                out.append((r0, r1))
    return out
