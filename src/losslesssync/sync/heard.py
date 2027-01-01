"""Does the delivered track play the dub? The track against the dub it was made from, band by band:
the dub's sound that is missing, sound that is not the dub's, and places where the dub is cut
while it sounds. The timing check cannot tell: it hears only what the dub shares with the reference."""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from .segments import ANA_SR, Segment, pmap

HOP, WIN = ANA_SR // 100, 512
STEP = HOP / ANA_SR
EDGES_HZ = (100, 250, 500, 900, 1500, 2400, 3800, 6500)
BLOCK = 4096
SLACK = 2               # frames a stretcher may move a sound by
ACTIVE_BANDS = 3        # a frame counts with this many bands above the quiet ...
QUIET_DB = -15.0        # ... which is this far from a band's median
DIFF_DB = 8.0           # the track and the dub differ: real episodes stay within ~5 dB for 99.9% of the time
DIFF_S = 0.1            # ... for this long
JOIN = 3                # frames between two runs of the same difference
EDGE_S = 0.25           # left out at a piece's edges, if its fades are not longer
FLOOR_DB = -60.0        # digital silence is below
CUT_S = 0.1             # sound of the dub, or time, skipped at a cut from here on is a hole
NEAR_S = 0.05           # a span this close to the edge of a hole starts there
CUT_SIDE_S = 0.1        # the sound on both sides of the cut, this long ...
CUT_OFF_S = 0.03        # ... this far from it, is ...
CUT_DB = -20.0          # ... above this (from the loudest quarter of the dub)
CUT_ALIKE_DB = 8.0      # ... and alike, band by band: one sound, cut in the middle


def bands(x: np.ndarray) -> np.ndarray:
    """Levels (dB) of x's bands, a row every HOP samples."""
    n = (len(x) - WIN) // HOP + 1
    if n <= 0:
        return np.zeros((0, len(EDGES_HZ) - 1), np.float32)
    f = np.fft.rfftfreq(WIN, 1 / ANA_SR)
    at = np.searchsorted(f, EDGES_HZ)
    w = np.hanning(WIN).astype(np.float32)

    def block(i):
        v = np.lib.stride_tricks.sliding_window_view(x[i * HOP:(min(n, i + BLOCK) - 1) * HOP + WIN], WIN)[::HOP]
        p = np.abs(sfft.rfft(v * w, axis=1)) ** 2
        return np.stack([p[:, a:b].sum(1) for a, b in zip(at, at[1:])], 1)
    return 10 * np.log10(np.concatenate(pmap(block, range(0, n, BLOCK))) + 1e-7).astype(np.float32)


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    i = np.flatnonzero(m)
    if not len(i):
        return []
    return [(int(r[0]), int(r[-1]) + 1) for r in np.split(i, np.flatnonzero(np.diff(i) > JOIN) + 1)]


def differs(dub: np.ndarray, out: np.ndarray, segs: list[Segment], skip=(),
            edge: float = EDGE_S) -> list[list]:
    """[start, end, "missing" | "foreign"]: where the track (bands) is not the dub its segments
    say. skip: reference spans changed on purpose; edge: length of the fades at a piece's edges."""
    spans = []
    for s in segs:
        off = round(s.offset / STEP)
        a = max(round((s.ref_start + edge) / STEP), off, 0)
        b = min(round((s.ref_end - edge) / STEP), len(dub) + off, len(out))
        if b - a > 2 * SLACK:
            spans.append((a, b, off))
    if not spans:
        return []
    x = np.concatenate([dub[a - o:b - o] for a, b, o in spans])
    y = np.concatenate([out[a:b] for a, b, _ in spans])
    top = x.max(1)
    loud = top > max(FLOOR_DB, np.percentile(top, 40))
    if not loud.any():
        return []
    eq = np.median((y - x)[loud], axis=0)           # the loudness gain, the enhancement
    quiet = np.maximum(np.median(x, axis=0) + QUIET_DB + eq, FLOOR_DB + np.abs(eq))
    found = []
    for a, b, o in spans:
        q, y = dub[a - o:b - o] + eq, out[a:b]
        e = y - q
        for k in range(1, SLACK + 1):
            for z in (np.concatenate([q[:k], q[:-k]]), np.concatenate([q[k:], q[-k:]])):
                e = np.where(np.abs(y - z) < np.abs(e), y - z, e)
        on = np.maximum(q, y) > quiet
        n = on.sum(1)
        level, shape = (np.where(n >= ACTIVE_BANDS, np.where(on, v, 0.0).sum(1) / np.maximum(1, n), 0.0)
                        for v in (e, np.abs(e)))
        for s, e in skip:
            level[max(0, int(s / STEP) - a):max(0, int(e / STEP) + 1 - a)] = 0
            shape[max(0, int(s / STEP) - a):max(0, int(e / STEP) + 1 - a)] = 0
        for what, m in (("missing", level < -DIFF_DB), ("foreign", (shape > DIFF_DB) & (level >= -DIFF_DB))):
            found += [[(a + i) * STEP, (a + j) * STEP, what] for i, j in _runs(m) if (j - i) * STEP >= DIFF_S]
    return sorted(found)


def cut_sounds(dub: np.ndarray, segs: list[Segment], ref_dur: float, skip=()) -> list[list[float]]:
    """[start, end] of the holes (or the place of the cut) where the dub is cut while it sounds: the
    same sound, loud, on both sides of the cut in the recording. skip: spans of them the dub still
    plays (at another speed, or its line kept over the fill)."""
    if not segs or not len(dub):
        return []
    used = [dub[max(0, round((s.ref_start - s.offset) / STEP)):max(0, round((s.ref_end - s.offset) / STEP))]
            for s in segs]
    top = np.concatenate(used).max(1)
    if not len(top):
        return []
    least = np.percentile(top, 75) + CUT_DB
    w, off = round(CUT_SIDE_S / STEP), round(CUT_OFF_S / STEP)

    def sounds(t):
        c = round(t / STEP)
        p, q = dub[max(0, c - off - w):max(0, c - off)], dub[c + off:c + off + w]
        return (len(p) == w == len(q) and min(p.max(1).mean(), q.max(1).mean()) > least
                and float(np.abs(p.mean(0) - q.mean(0)).mean()) <= CUT_ALIKE_DB)
    out = []
    for a, b in zip([None, *segs], [*segs, None]):
        r0, r1 = a.ref_end if a else 0.0, b.ref_start if b else ref_dur
        s0, s1 = a.ref_end - a.offset if a else 0.0, b.ref_start - b.offset if b else np.inf
        if max(r1 - r0, s1 - s0 if a and b else 0.0) < CUT_S:
            continue
        # a side the dub goes on playing is no cut; the rest of the hole still is
        after = max((e for s, e in skip if abs(s - r0) < NEAR_S), default=None)
        until = min((s for s, e in skip if abs(e - r1) < NEAR_S), default=None)
        lo, hi = r0 if after is None else after, r1 if until is None else until
        if (after is not None or until is not None) and hi - lo < CUT_S:
            continue
        if (a and after is None and sounds(s0)) or (b and until is None and sounds(s1)):
            out.append([float(lo), float(hi)])
    return out
