"""Catch-ups of a broadcast receiver, undone in the recording.

After a stop of the signal (0.4 s) some receivers go on 0.36 s late, and catch up by leaving 1.5 ms
of sound out of every 96: for half a minute the recording runs 1/63 fast at its own pitch, and
no single offset fits it. The sound in between is intact, so each stretch goes back to its
time: earlier by what it is late, over the stop, with the missing time given back in a few
repeats of some ms, where the sound repeats itself anyway."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from ..audio.mend import conceal
from ..audio.wavio import read_info
from .features import ANA_SR
from .gaps import _stalls

FAST = 63                 # seconds of the recording in which one second is caught up
STOP_S = (0.37, 0.43)     # the stops that start a catch-up ...
FIRST_S = ((0.33, 0.41), (0.18, 0.21))   # ... and how late the sound goes on after one
AGAIN_S = (0.14, 0.25)    # what another one before the end adds
LATE_S = (0.1, 0.62)
LOOK_S = 40.0             # no catch-up lasts longer
SR = 2000                 # the offsets are searched at this rate ...
BAND_HZ = (90, 900)       # ... in the band where the sound left out costs little
WIN_S, HOP_S = 2.0, 0.5
AFTER_S = (WIN_S - HOP_S) / 2   # from the first window on a line to where the line starts
SAME_S = 0.04             # offsets closer than this are one
CORE_S = 20.0             # a segment this long tells the offset it returns to
SWITCH = 60.0             # evidence (squared peaks over their mean) that a change of line needs ...
SCORE = 90.0              # ... and a line, to be one
SURE = 45.0               # enough for a catch-up that is seen to end
LOST_S = 0.05             # later than this where it is in time again: the rest was lost
STEP_S = 0.01             # a larger step without a stop is sound that was lost
REPEAT_S = (0.004, 0.014)
JOIN_S = 0.010            # cross-fade into a repeat
ROUGH = 4                 # the place of a repeat is first looked for at 1/4 of the rate
HOLE_S = 0.05             # what is left of a stop, when this short, is concealed


@dataclass
class Late:
    """The recording from start to end (s, corrected source) came late: by late s at its start,
    1/FAST less each second. stop: where the sound before it ended."""
    stop: float
    start: float
    end: float
    late: float

    def at(self, s: float) -> float:
        return max(self.late - (s - self.start) / FAST, 0.0)


class Found(Exception):
    """Raised when a recording has catch-ups: everything starts again from it repaired."""

    def __init__(self, lates: list[Late], k: float, stream):
        super().__init__(f"{len(lates)} stretches came late")
        self.lates, self.k, self.stream = lates, k, stream


def _evidence(ref2, x2, at: float, lo: float, n_lag: int, win_s: float = WIN_S) -> np.ndarray:
    """What the windows of x2 say for each offset from lo on, (windows, offsets): the squared
    whitened correlation with ref2 over its mean. x2[0] belongs at ref second at + offset."""
    w, hop = round(win_s * SR), round(HOP_S * SR)
    n = 2 * (w + n_lag)
    f = np.fft.rfftfreq(n, 1 / SR)
    band = (f > BAND_HZ[0]) & (f < BAND_HZ[1])
    win = np.hanning(w)
    out = np.zeros((max((len(x2) - w) // hop + 1, 0), n_lag))
    for i in range(len(out)):
        a = round((at + lo) * SR) + i * hop
        if a < 0 or a + w + n_lag > len(ref2):
            continue
        g = np.fft.rfft(ref2[a:a + w + n_lag], n) * np.conj(np.fft.rfft(x2[i * hop:i * hop + w] * win, n))
        r = np.fft.irfft(np.where(band, g / (np.abs(g) + 1e-9) ** 0.8, 0), n)[:n_lag] ** 2
        r = np.maximum(np.maximum(r, np.roll(r, 1)), np.roll(r, -1))
        out[i] = r / (r.mean() + 1e-12) - 2.0
    return out


def _lines(ref16, x16, at: float, lo: float, hi: float):
    """The offsets that x16 (from corrected source second at) follows, as the best path through
    those of a catch-up and the steady ones: (catching up, offset at its first sample, from, to
    (s from at), evidence); and the evidence itself, of both kinds."""
    n_lag = round((hi - lo) * SR)
    a = round((at + lo - 1) * ANA_SR)
    ref = ref16[max(a, 0):max(a + round((LOOK_S + 6) * ANA_SR), 0)]
    if a < 0:
        ref = np.concatenate([np.zeros(-a, np.float32), ref])
    ref2 = resample_poly(ref, 1, ANA_SR // SR)
    fast = _evidence(ref2, resample_poly(x16, FAST + 1, FAST * ANA_SR // SR), 1.0, 0.0, n_lag)
    same = _evidence(ref2, resample_poly(x16, 1, ANA_SR // SR), 1.0, 0.0, n_lag)
    n = min(len(fast), len(same))
    out: list[tuple[bool, float, float, float, float]] = []
    if not n:
        return out, fast[:0], same[:0]
    # without a stop, sound can be lost but none comes: a catch-up only steps to a later offset
    e = np.hstack([fast[:n], same[:n]])
    v, back = e[0].copy(), np.zeros(e.shape, np.int32)
    here = np.arange(e.shape[1])
    for i in range(1, n):
        most = np.maximum.accumulate(v[:n_lag])
        top = np.full(len(v), int(v.argmax()))
        top[:n_lag] = np.maximum.accumulate(np.where(v[:n_lag] == most, here[:n_lag], 0))
        stay = v >= v[top] - SWITCH
        back[i] = np.where(stay, here, top)
        v = np.where(stay, v, v[top] - SWITCH) + e[i]
    path = [int(v.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()
    i = 0
    for j in range(1, n + 1):
        if j == n or path[j] != path[i]:
            p = path[i]
            out.append((p < n_lag, lo + p % n_lag / SR, i * HOP_S, (j - 1) * HOP_S + WIN_S,
                        float(e[i:j, p].sum())))
            i = j
    return out, fast[:n], same[:n]


@dataclass
class _Part:
    """The sound between two stops: the lines it follows, and its evidence from offset lo on."""
    stop: float
    start: float
    end: float
    lines: list
    e_fast: np.ndarray
    e_same: np.ndarray
    lo: float

    def expected(self, base: float, a: float, b: float) -> tuple[float, float]:
        """The likeliest lateness from a to b, and the evidence for it over being in time."""
        n = min(int(max((a * FAST - WIN_S) / HOP_S, 0)) + 1, len(self.e_fast))
        i, j = (round((base - t - self.lo) * SR) for t in (b, a))
        i = max(i, 0)
        if not n or i > j:
            return 0.0, 0.0
        v = self.e_fast[:n, i:j + 1].sum(0)
        z = round((base - self.lo) * SR)
        return base - self.lo - (i + int(v.argmax())) / SR, float(
            v.max() - self.e_same[:n, max(z - 10, 0):z + 11].sum(0).max())


def find(ref16, inter16, bases: list[tuple[float, float, float]]) -> list[Late]:
    """The stretches of the corrected source that came late. bases: (from, to, offset) of the
    segments found, in source seconds."""
    dur = len(inter16) / ANA_SR
    stops = _stalls(inter16, 0.0, dur)
    bases = [b for b in bases if b[1] - b[0] >= CORE_S]
    out: list[Late] = []
    i = 0
    while i < len(stops):
        p = stops[i][1]
        near = [b for b in bases if b[0] - LOOK_S < p < b[1] + LOOK_S]
        if not near or not STOP_S[0] <= p - stops[i][0] <= STOP_S[1]:
            i += 1
            continue
        # it returns to the offset where the sound after it is, or else to that of the
        # segment that is there when a catch-up ends
        near.sort(key=lambda b: max(b[0] - p - LOOK_S, p + LOOK_S - b[1], 0))
        best, after = (-1.0, out[:0]), i + 1
        for n, b in enumerate(near):
            if all(abs(b[2] - c[2]) >= SAME_S for c in near[:n]):
                there, lates, last = _follow(ref16, inter16, stops, i, b[2])
                if lates and there > best[0]:
                    best, after = (there, lates), last + 1
        out += best[1]
        i = after
    return out


def _follow(ref16, inter16, stops, i: int, base: float) -> tuple[float, list[Late], int]:
    """The catch-up from stop i on that returns to the offset base: the evidence for the sound
    after it there, its stretches, and the last stop in it."""
    lo, hi = base - LATE_S[1] - 0.1, base + 0.1
    parts: list[_Part] = []
    there = 0.0
    for j in range(i, len(stops)):
        a, p = stops[j]
        far = p + LOOK_S
        q = min(stops[j + 1][0] if j + 1 < len(stops) else len(inter16) / ANA_SR, far)
        got, fast, same = _lines(ref16, inter16[round(p * ANA_SR):round(q * ANA_SR)], p, lo, hi)
        got = [g for g in got if g[4] >= SCORE]
        parts.append(_Part(a, p, q, got, fast, same, lo))
        steady = [g for g in got if not g[0] and abs(g[1] - base) < SAME_S]
        if steady:
            base, there = steady[0][1], sum(g[4] for g in steady)
        if (steady or q == far
                or not any(g[0] for g in got) and any(g[2] < WIN_S for g in got)):
            break
    return there, _chain(parts, base, SURE if there else SCORE), j


def _chain(parts: list[_Part], base: float, need: float) -> list[Late]:
    """The stretches of one catch-up that returns to the offset base; none unless one of them
    has the evidence needed by itself: chance adds up over several."""
    out: list[Late] = []
    sure = 0.0
    for p in parts:
        left = out[-1].at(p.stop) if out else 0.0
        starts = STOP_S[0] <= p.start - p.stop <= STOP_S[1]
        if not left and not starts:
            break
        lines = [(t0, base - o, e) for fast, o, t0, _, e in p.lines if fast
                 and base - o <= LATE_S[1] and base - o - t0 / FAST > LATE_S[0] / 2]
        # the steady line it ends in: sooner than it should when the rest of it was lost
        steady = [t0 + AFTER_S if t0 else 0.0 for fast, _, t0, _, _ in p.lines if not fast]
        if not lines and steady and steady[0] < WIN_S:
            break                         # not catching up
        if lines:
            sure = max(sure, *(e for *_, e in lines))
        else:
            kinds = (FIRST_S if not left else ((left + AGAIN_S[0], left + AGAIN_S[1]),) if starts
                     else ((max(left - 0.06, 0.01), left + 0.02),))
            late, e = max((p.expected(base, a, b) for a, b in kinds), key=lambda x: x[1])
            if not late:                  # too short to tell
                late = sum(kinds[0]) / 2
            elif e <= 0:
                break
            sure = max(sure, e)
            lines = [(0.0, late, e)]
        for m, (t0, late, _) in enumerate(lines):
            start = p.start + (t0 + AFTER_S if m else 0.0)
            late -= (start - p.start) / FAST
            if m and abs(late - out[-1].at(start)) < STEP_S:
                continue
            if m:
                out[-1].end = start
            out.append(Late(start if m else p.stop, start, min(p.end, start + late * FAST), late))
        over = [p.start + t for t in steady if p.start + t > out[-1].start]
        if over and out[-1].at(over[0]) > LOST_S:
            out[-1].end = over[0]
    return out if sure >= need else []


def _mismatch(y, o: int, n: int, sizes, w: int) -> tuple[float, int, int]:
    """Of the n places from o on and the sizes: the least difference, relative to the sound's
    power, between the w samples there and those that many samples before."""
    c = np.r_[0.0, np.cumsum((y ** 2).sum(1))]
    e = c[o + w:o + w + n] - c[o:o + n]
    loud = c[-1] / len(y) * w * 1e-3 + 1e-9       # digital silence is not a better place
    best = (np.inf, o, sizes[0])
    for d in sizes:
        q = np.r_[0.0, np.cumsum(((y[o:o + n + w] - y[o - d:o - d + n + w]) ** 2).sum(1))]
        m = (q[w:w + n] - q[:n]) / (e + c[o - d + w:o - d + w + n] - c[o - d:o - d + n] + loud)
        i = int(m.argmin())
        if m[i] < best[0]:
            best = (float(m[i]), o + i, d)
    return best


def _splice(x, near: range, sizes: range, w: int) -> tuple[int, int]:
    """Where in near, and by how many samples, going back in x shows least over w samples."""
    a, r = near.start - sizes[-1] - 2 * ROUGH, ROUGH
    y = np.asarray(x[a:near.stop + w + 2 * r], np.float64)
    o, n = near.start - a, len(near)
    if len(sizes) > 1:                    # first at a lower rate
        z = y[:len(y) // r * r].reshape(-1, r, y.shape[1]).mean(1)
        _, p, d = _mismatch(z, -(-o // r), max(n // r, 1), range(-(-sizes[0] // r), sizes[-1] // r + 1), w // r)
        lo, hi = max(p * r - r, o), min(p * r + r, o + n - 1)
        o, n = lo, max(hi - lo + 1, 1)
        sizes = range(max(d * r - r, sizes[0]), min(d * r + r, sizes[-1]) + 1)
    _, p, d = _mismatch(y, o, n, sizes, w)
    return a + p, d


def _give_back(x, a: int, b: int, late: float, sr: int, whole: bool) -> tuple[np.ndarray, int]:
    """The samples a to b of x with the time caught up in them given back: late samples at a,
    1/FAST less each. whole: until nothing is left. Returns the sound, and what is left at b."""
    w, lo, hi = round(JOIN_S * sr), round(REPEAT_S[0] * sr), round(REPEAT_S[1] * sr)
    fade = (0.5 - 0.5 * np.cos(np.pi * (np.arange(w) + 0.5) / w))[:, None]
    out, at, left = [], a, round(late)
    while True:
        # at p the sound should be late - (p - a) / FAST late: between half a repeat and a
        # whole one behind that, it is time for the next
        due = a + (late - left) * FAST
        p0, p1 = round(max(due + lo / 2 * FAST, at + w)), round(due + hi / 2 * FAST)
        last = whole and left <= hi
        if last:
            p0, p1 = min(p0, b - 2 * w), min(p1, b - w)
            if left < 1 or p0 <= at:
                break
        elif p1 + w >= b or p0 <= at:
            break
        p, d = _splice(x, range(p0, max(p1, p0 + 1)), range(left, left + 1) if last else range(lo, hi + 1), w)
        out += [x[at:p], x[p:p + w] * (1 - fade) + x[p - d:p - d + w] * fade]
        at = p - d + w
        left -= d
        if left <= 0:
            break
    out.append(x[at:b])
    return np.concatenate(out).astype(np.float32), max(left, 0)


def repair(path: str, lates: list[Late], k: float):
    """Put the stretches found back in their time in a float WAV of the recording, in place."""
    info = read_info(path)
    sr = info.sr
    y = np.memmap(path, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    try:
        todo = []
        for t in lates:
            a, b = (min(round(s / k * sr), info.frames) for s in (t.start, t.end))
            pad = round(0.1 * sr)
            o = max(a - pad, 0)
            whole = t.at(t.end) < 0.002
            sound, left = _give_back(np.array(y[o:b + pad]), a - o, b - o, t.late / k * sr, sr, whole)
            todo.append((round(t.stop / k * sr), a, b, a - round(t.late / k * sr), sound))
        ends = None                       # where the sound of the one before it ends now
        for i, (stop, a, b, to, sound) in enumerate(todo):
            joined = i and lates[i].stop <= lates[i - 1].end + 0.05
            end = ends if joined and ends is not None else stop
            to = max(to, 0)
            y[min(end, to):a] = 0
            n = min(len(sound), info.frames - to)
            y[to:to + n] = sound[:n]
            ends = to + n
            if ends < b:
                y[ends:b] = 0
            if 0 < to - end <= HOLE_S * sr:
                for c in range(info.channels):
                    conceal(y[:, c], end, to, sr)
    finally:
        y.flush()
        del y
