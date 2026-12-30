"""Songs the dub sings again over the reference's backing: titles, end credits. The voices drown
what the two recordings share, so no short chunk of one matches, and a tune repeats itself every
few bars. The onsets of the backing still agree over the whole song: each long hole in the
reference is matched as one piece against the part of the source its neighbours leave unused."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.fft as sfft
from scipy.signal import fftconvolve

from .features import ANA_SR, features
from .segments import FLUX_HOP, FLUX_N_FFT, Segment, flux_slice

FPS = 100                 # the features' frames per second
MIN_S = 40.0              # shortest hole, shared source and song (s): what sets the chance level
CANDIDATES = 8            # lags tried, by each of two rankings: a tune also matches itself some bars away
WIN_S, STEP_S = 4.0, 2.0  # windows that must each prefer the lag ...
AROUND_S = 3.0            # ... to the others this close to it
AGREE = 2.8               # their mean (noise units, each at most 5) over MIN_S. Measured over 19 real
                          # songs and holes and 600 unrelated pairs: same tune 3.2-3.7, else up to 2.5
PART = 0.75 * AGREE       # a window above this belongs to the song: unrelated ones average 0.9
RIVAL = 0.8               # another lag with this much of the best one's evidence: which bar is not
                          # known (the same songs, some bars away: up to 0.77)
FINE_LAG_S = 0.06         # how far the fine offset looks around the lag ...
FINE_TRUST_S = 0.02       # ... how far from it the offset may be ...
FINE_CLEAR = 4.0          # ... and how far above the rest its peak must stand (noise units)
HEARD_S = 0.04            # check(): a song in place is found this close to its place (measured: 40 ms) ...
HEARD_AROUND_S = 1.0      # ... among the lags up to this: past the next beat
HEARD_BARS_S = 20.0       # ... and no other lag up to this rivals it: some bars away
HEARD_WINS = 9            # ... over this many windows (20 s): fewer are too noisy
EDGE_S = 3.0              # a song ending this close to the end of its hole fills it
RUN_S = 15.0              # how far past what agrees a song may run on to where both recordings fall quiet:
QUIET_DB = 25.0           # ... this far under the song's level for half a second ...
BEFORE_DB = 20.0          # ... or this far before its first note, where a scene has just faded ...
QUIET_S = 2.5             # ... this close to each other: the last note of one may ring longer
BESIDE_S = 1.0            # how far outside its hole that quiet may lie: before the first note
TAIL_S = 2.0              # how much of that quiet the end of a song keeps: its last note rings on
JOIN_LOUD_S = 0.2         # sound that may change sides when a hole beside a song is closed


def check(ref16: np.ndarray, out16: np.ndarray, t0: float, t1: float) -> bool:
    """Whether the output plays the onsets of the song at t0-t1 in place, to HEARD_S: over the
    whole song, better than at the lags around and some bars away, and over every 20 s of it."""
    m = int(HEARD_AROUND_S * FPS)
    a, b, pad = round(t0 * ANA_SR), round(t1 * ANA_SR), round((AROUND_S + HEARD_BARS_S) * ANA_SR)
    y = np.pad(out16[max(0, a - pad):b + pad], (max(0, pad - a), 0))
    A, B = (np.maximum(features(x, hp_s=0.15), 0) for x in (ref16[a:b], y))
    if len(A) < (WIN_S + (HEARD_WINS - 1) * STEP_S) * FPS:
        return False
    lags = np.arange(-m, m + 1, 2)
    zero = round(pad / ANA_SR * FPS)
    Z = np.array([_agreement(A, B, zero + int(k)) for k in lags])
    near = np.abs(lags) <= HEARD_S * FPS
    best = int(np.argmax(Z.mean(1)))
    z = np.array([np.convolve(q, np.ones(HEARD_WINS) / HEARD_WINS, "valid") for q in Z[near]]).max(0)
    if not near[best] or Z[best].mean() < PART or z.min() < PART:
        return False
    bars = (_agreement(A, B, k) for k in _lags(A, B, MIN_S / 2) if m < abs(k - zero) <= HEARD_BARS_S * FPS)
    return all(_stretch(q)[0] <= RIVAL * _stretch(Z[best])[0] for q in bars)


def _lags(A: np.ndarray, B: np.ndarray, share: float) -> list[int]:
    """The best lags of A in B (frames: A[i] ~ B[i + lag]) that share that many seconds: the
    CANDIDATES of the whole sides' correlation, and those of what they share at each lag. In the
    first, speech or another song in the rest of a long hole leads by its level alone."""
    n, m = len(A), len(B)
    lags = np.arange(1 - n, m)
    a0, a1 = np.maximum(0, -lags), np.minimum(n, m - lags)
    keep = a1 - a0 >= share * FPS
    lags, a0, a1 = lags[keep], a0[keep], a1[keep]
    if not len(lags):
        return []
    k = sfft.next_fast_len(n + m, real=True)
    over = a1 - a0
    c, inner, va, vb = (np.zeros(len(lags)) for _ in range(4))
    A, B = A - A.mean(0), B - B.mean(0)
    for x, y in zip(A.T, B.T):          # a band at a time: a film's lags take gigabytes at once
        z = sfft.irfft(sfft.rfft(y, k) * np.conj(sfft.rfft(x, k)), k)[lags]
        (sx, vx), (sy, vy) = _moments(x, a0, a1), _moments(y, a0 + lags, a1 + lags)
        c += z
        inner += z - sx * sy / over
        va += vx
        vb += vy
    # over what the two share at each lag; not against silence, where there is nothing to share
    heard = (va > 1e-3 * over * A.var(0).sum()) & (vb > 1e-3 * over * B.var(0).sum())
    shared = np.full(len(lags), -np.inf)
    shared[heard] = (inner[heard] / np.sqrt(va[heard] * vb[heard])) * np.sqrt(over[heard])
    out: list[int] = []
    for score in (c / np.sqrt(over), shared):
        for _ in range(CANDIDATES):
            p = int(np.argmax(score))
            if score[p] == -np.inf:
                break
            if all(abs(int(lags[p]) - x) > 15 for x in out):
                out.append(int(lags[p]))
            score[max(0, p - 15):p + 16] = -np.inf
    return out


def _moments(x: np.ndarray, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sum, sum of squares around the mean) of each x[i:j]."""
    s, q = (np.r_[0.0, np.cumsum(y, dtype=float)] for y in (x, x.astype(float) ** 2))
    d = s[j] - s[i]
    return d, q[j] - q[i] - d ** 2 / (j - i)


def _agreement(A: np.ndarray, B: np.ndarray, lag: int) -> np.ndarray:
    """How far each window of A prefers this lag to the others within AROUND_S, in noise units
    (-1 to 5; 0 without source)."""
    w, r = int(WIN_S * FPS), int(AROUND_S * FPS)
    k = sfft.next_fast_len(2 * w + 2 * r, real=True)
    out = []
    for a in range(0, len(A) - w + 1, int(STEP_S * FPS)):
        s = a + lag
        if s < 0 or s + w > len(B):
            out.append(0.0)
            continue
        lo, hi = max(0, s - r), min(len(B), s + w + r)
        x, y = A[a:a + w], B[lo:hi]
        c = sfft.irfft((sfft.rfft(y - y.mean(0), k, axis=0)
                        * np.conj(sfft.rfft(x - x.mean(0), k, axis=0))).sum(1), k)[:hi - lo - w + 1]
        p = s - lo
        far = np.r_[c[:max(0, p - 15)], c[p + 16:]]
        mid = np.median(far)
        noise = 1.4826 * np.median(np.abs(far - mid))
        out.append(float(np.clip((c[max(0, p - 2):p + 3].max() - mid) / noise, -1, 5)) if noise > 0 else 0.0)
    return np.array(out)


def _stretch(z: np.ndarray) -> tuple[float, float, float]:
    """The stretch of the song that agrees: (evidence: the largest sum above PART, start
    and end in s). Over the whole song, as a tune agrees with itself some bars away for a while."""
    s = np.r_[0.0, np.cumsum(z - PART)]
    rise = s - np.minimum.accumulate(s)
    j = int(np.argmax(rise))
    i = int(np.argmin(s[:j + 1]))
    return float(rise[j]), i * STEP_S, (j - 1) * STEP_S + WIN_S


def match(A: np.ndarray, B: np.ndarray) -> tuple[int, float, float] | None:
    """The song A (features of a hole of the reference) and B (of the unused source) share:
    (lag in frames, its start and end in A in s), or None."""
    if min(len(A), len(B)) < MIN_S * FPS:
        return None
    A, B = np.maximum(A, 0), np.maximum(B, 0)
    n = int((MIN_S - WIN_S) / STEP_S) + 1

    def judge(lags):
        out = []
        for lag in lags:
            z = _agreement(A, B, lag)
            out.append((*_stretch(z), lag, float(np.convolve(z, np.ones(n) / n, "valid").max())))
        return out

    found = [f for f in judge(_lags(A, B, MIN_S)) if f[0] > 0]
    if not found:
        return None
    _, t0, t1, lag, level = max(found)
    if level < AGREE or t1 - t0 < MIN_S:
        return None
    # a song cut short in the source agrees with another verse too, and the rest of the hole may
    # hide the right one: look again for what else the two sides of the stretch match
    a0, a1 = round(t0 * FPS), round(t1 * FPS)
    b0, b1 = max(0, a0 + lag), min(len(B), a1 + lag)
    more = _lags(A[a0:a1], B, MIN_S / 2), _lags(A, B[b0:b1], MIN_S / 2)
    lags = {x - a0 for x in more[0]} | {x + b0 for x in more[1]}
    found += judge(x for x in sorted(lags) if min(abs(x - f[3]) for f in found) > 15)
    found.sort(key=lambda f: -f[0])
    best, t0, t1, lag, level = found[0]
    for ev, u0, u1, other, _ in found[1:]:
        # what shares neither the place nor the source is another song, not another bar of this one
        d = (other - lag) / FPS
        both = max(min(t1, u1) - max(t0, u0), min(t1, u1 + d) - max(t0, u0 + d))
        if ev > RIVAL * best and both > 0.25 * min(t1 - t0, u1 - u0):
            return None
    return (lag, t0, t1) if level >= AGREE and t1 - t0 >= MIN_S else None


def _offset(ref16: np.ndarray, src16: np.ndarray, off: float, t0: float, t1: float) -> tuple[float, float]:
    """(offset, its uncertainty in ms) from the 1 ms onsets of [t0, t1] taken as one window: under
    other voices a few seconds are not enough. Without a clear peak, the lag as it came."""
    sr, m = ANA_SR / FLUX_HOP, round(FINE_LAG_S * ANA_SR / FLUX_HOP)
    d = round(off * sr)
    f0 = max(round(t0 * sr), d + m)
    f1 = min(round(t1 * sr), (len(ref16) - FLUX_N_FFT) // FLUX_HOP,
             (len(src16) - FLUX_N_FFT) // FLUX_HOP + d - m)
    coarse = off, 500.0 / FPS
    if f1 - f0 < MIN_S / 2 * sr:
        return coarse
    X, Y = flux_slice(ref16, f0, f1 - f0), flux_slice(src16, f0 - d - m, f1 - f0 + 2 * m)
    if X is None or Y is None:
        return coarse
    c = fftconvolve(Y, X[:, ::-1], mode="valid", axes=1).sum(0)
    p = int(np.argmax(c))
    far = np.r_[c[:max(0, p - 12)], c[p + 13:]]
    mid = np.median(far)
    noise = 1.4826 * np.median(np.abs(far - mid))
    if abs(p - m) > FINE_TRUST_S * sr or c[p] - mid < FINE_CLEAR * noise:
        return coarse
    return (d + m - p) / sr, 1000 / sr


def _run_on(ref16: np.ndarray, src16: np.ndarray, off: float, t0: float, t1: float, lo: float,
            hi: float) -> tuple[float, float]:
    """The song's ends moved out, within lo-hi, to where the source falls quiet and the
    reference does too: loud voices hide the backing in its last bars, and the source sings on."""
    hop = ANA_SR // 20

    def level(x, a, b):
        i, n = round(a * ANA_SR), int((b - a) * 20 + 1e-6)
        y = x[max(0, i):max(0, i) + n * hop]
        y = y[:len(y) // hop * hop].reshape(-1, hop).astype(float)
        return 10 * np.log10((y ** 2).mean(1) + 1e-12)

    usual = [np.median(level(x, t0 - o, t1 - o)) for x, o in ((ref16, 0.0), (src16, off))]

    def reach(a, b, back):
        quiet, over = [], []
        for x, o, u in ((ref16, 0.0, usual[0]), (src16, off, usual[1])):
            loud = level(x, a - o, b - o)[::-1 if back else 1] >= u - (BEFORE_DB if back else QUIET_DB)
            q = np.flatnonzero(np.convolve(loud, np.ones(10), "valid") == 0) if len(loud) >= 10 else ()
            if not len(q):
                return 0.0
            quiet.append(q[0] / 20)
            again = np.flatnonzero(loud[q[0]:])
            over.append((q[0] + again[0] - 1 if len(again) else len(loud)) / 20)
        if abs(quiet[0] - quiet[1]) > QUIET_S:
            return 0.0
        # the last note rings on into the quiet, until either of the two plays something else
        return quiet[1] if back else max(quiet[1], min(*over, quiet[1] + TAIL_S))

    if t0 > lo:
        t0 = max(lo, t0 - reach(max(0.0, off, lo - BESIDE_S, t0 - RUN_S), t0, True))
    if t1 < hi:
        t1 = min(hi, t1 + reach(t1, min(hi + BESIDE_S, t1 + RUN_S), False))
    return t0, t1


def _join(segs: list[Segment], src16: np.ndarray) -> list[Segment]:
    """A short hole between a song and its neighbour closed in the source's own quiet there: the
    fill would play a blip of the reference's first note. Both sides may use the same quiet."""
    hop = ANA_SR // 100
    out = segs[:1]
    for B in segs[1:]:
        A = out[-1]
        hole, longer = B.ref_start - A.ref_end, B.offset - A.offset
        if "tune" in (A.method, B.method) and 0 < hole <= BESIDE_S and 0 < longer <= BESIDE_S:
            # the source from BESIDE_S before the hole to as far after it, in steps of 10 ms
            u = max(0.0, A.ref_end - A.offset - BESIDE_S)
            y = src16[round(u * ANA_SR):round((B.ref_start - B.offset + BESIDE_S) * ANA_SR)]
            y = y[:len(y) // hop * hop].reshape(-1, hop).astype(float)
            db = 10 * np.log10((y ** 2).mean(1) + 1e-12)
            # at t, A has played the source to t - A.offset and B plays it from t - B.offset
            n = int(np.ceil(longer * 100)) + 1
            if len(db) >= n:
                peak = np.lib.stride_tricks.sliding_window_view(db, n).max(1)
                t = u + np.arange(len(peak)) / 100 + B.offset
                usual = np.percentile(db, 90) - BEFORE_DB
                # what lies between that quiet and the old edges changes sides, so it must be quiet
                # too, but for the bit by which an edge missed it
                loud = np.r_[0, np.cumsum(db >= usual)]
                k = np.arange(len(peak))
                ends = [(e - u) * 100 for e in (A.ref_end - A.offset, B.ref_start - B.offset)]
                k0 = np.clip(np.minimum(k, int(min(ends))), 0, len(db))
                k1 = np.clip(np.maximum(k + n, int(np.ceil(max(ends)))), 0, len(db))
                moved = loud[k1] - loud[k0]
                ok = (peak < usual) & (moved <= JOIN_LOUD_S * 100) & (t > A.ref_start) & (t < B.ref_end)
                if ok.any():
                    # the least of it, then the nearest to the hole
                    far = np.abs(t - (A.ref_end + B.ref_start) / 2)
                    at = float(t[ok][np.lexsort((far[ok], moved[ok]))[0]])
                    out[-1] = replace(A, ref_end=at)
                    B = replace(B, ref_start=at)
        out.append(B)
    return out


def _both(a: float, b: float, off: float, other: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """a-b of the reference, and where the source it plays at off lies at the other offset."""
    return (a, b), (a - off + other, b - off + other)


def _took_most(seg: Segment, off: float, t0: float, t1: float) -> bool:
    """Whether a song at t0-t1 takes most of a coarse segment: its place or its source."""
    return seg.method == "coarse" and any(
        min(b, seg.ref_end) - max(a, seg.ref_start) > 0.5 * (seg.ref_end - seg.ref_start)
        for a, b in _both(t0, t1, off, seg.offset))


def _without(seg: Segment, songs: list[Segment]) -> list[Segment]:
    """What is left of a segment beside the songs: neither their place nor their source. Nothing
    of a coarse one, if they take most of it at another offset: its chunks matched the wrong bars."""
    parts = [(seg.ref_start, seg.ref_end)]
    wrong = False
    for x in songs:
        same = abs(x.offset - seg.offset) < 0.05
        wrong |= not same and _took_most(seg, x.offset, *(x.agreed or (x.ref_start, x.ref_end)))
        for a, b in _both(x.ref_start, x.ref_end, x.offset, seg.offset):
            parts = [p for u, v in parts for p in ((u, min(v, a)), (max(u, b), v)) if p[1] > p[0]]
    if wrong:
        return []
    if parts == [(seg.ref_start, seg.ref_end)]:
        return [seg]
    return [replace(seg, ref_start=u, ref_end=v) for u, v in parts if v - u >= EDGE_S]


def _hole(A: Segment | None, B: Segment | None, ref_dur: float,
          src_dur: float) -> tuple[float, float, float, float]:
    """The place in the reference and the unused source between two segments."""
    return (A.ref_end if A else 0.0, B.ref_start if B else ref_dur,
            max(0.0, A.ref_end - A.offset) if A else 0.0,
            min(src_dur, B.ref_start - B.offset) if B else src_dur)


def _song(R: np.ndarray, S: np.ndarray, hole: tuple[float, float, float, float]):
    """match() in a hole: (offset, start, end) in s of the reference, or None."""
    h0, h1, u0, u1 = hole
    f0, g0 = round(h0 * FPS), round(u0 * FPS)
    m = match(R[f0:max(f0, round(h1 * FPS))], S[g0:max(g0, round(u1 * FPS))])
    return m and ((f0 - g0 - m[0]) / FPS, h0 + m[1], h0 + m[2])


def _off_beat(s: Segment, hole: tuple[float, float, float, float], R: np.ndarray, S: np.ndarray) -> bool:
    """Whether a segment timed by its rhythm alone ("flux") is part of a song some beats away:
    the song takes most of it at another offset, lies mostly outside it, and fits it about as
    well as its own offset. Where it does not, the source was cut: both are right."""
    if s.method != "flux" or hole[1] - hole[0] < max(MIN_S, 1.5 * (s.ref_end - s.ref_start)):
        return False
    m = _song(R, S, hole)
    if m is None or abs(m[0] - s.offset) < 0.05:
        return False
    took = min(m[2], s.ref_end) - max(m[1], s.ref_start)
    if took <= 0.5 * (s.ref_end - s.ref_start) or m[2] - m[1] <= 2 * took:
        return False
    # over all of the segment. Measured: 1.03 and up on the wrong beat, up to 0.71 beside a cut
    A, B = np.maximum(R[round(s.ref_start * FPS):round(s.ref_end * FPS)], 0), np.maximum(S, 0)
    song, own = (_agreement(A, B, round((s.ref_start - off) * FPS)).sum() for off in (m[0], s.offset))
    return bool(song > RIVAL * own)


def find(segs: list[Segment], R: np.ndarray, S: np.ndarray, ref16: np.ndarray, src16: np.ndarray,
         ref_dur: float, log=None) -> list[Segment]:
    """segs with the songs found in their holes added (method "tune"). A segment that nothing
    confirmed (coarse) counts as part of the hole, and gives way to a song; so does one that
    follows the song's rhythm some beats away."""
    src_dur = len(src16) / ANA_SR
    sure = sorted((s for s in segs if s.method != "coarse"), key=lambda s: s.ref_start)
    sure = [s for A, s, B in zip([None, *sure], sure, [*sure[1:], None])
            if not _off_beat(s, _hole(A, B, ref_dur, src_dur), R, S)]
    holes = [_hole(A, B, ref_dur, src_dur) for A, B in zip([None, *sure], [*sure, None])]
    songs: list[Segment] = []
    while holes:
        h0, h1, u0, u1 = hole = holes.pop()
        m = _song(R, S, hole)
        if m is None:
            continue
        off, t0, t1 = m
        off, spread = _offset(ref16, src16, off, t0, t1)
        # running on from a neighbour: the same offset, not a cut of a millisecond
        near = [x.offset for x in segs + songs if x.ref_start < t1 + EDGE_S and t0 - EDGE_S < x.ref_end]
        off = next((o for o in near if abs(o - off) * 1000 <= 1 + spread), off)
        t0 = h0 if t0 - h0 < EDGE_S else t0
        t1 = h1 if h1 - t1 < EDGE_S else t1
        t0, t1 = max(t0, u0 + off), min(t1, u1 + off)
        agreed = t0, t1
        lo, hi = max(h0, u0 + off), min(h1, u1 + off)
        for x in segs:      # a coarse scene that the proven part leaves in place is not run over
            if x.method == "coarse" and abs(x.offset - off) >= 0.05 and not _took_most(x, off, t0, t1):
                for a, b in _both(x.ref_start, x.ref_end, x.offset, off):
                    lo = max(lo, min(b, t0)) if a < t0 else lo
                    hi = min(hi, max(a, t1)) if b > t1 else hi
        t0, t1 = _run_on(ref16, src16, off, t0, t1, lo, hi)
        songs.append(Segment(anchors=[], offset=off, spread_ms=spread, method="tune",
                             ref_start=t0, ref_end=t1, agreed=agreed))
        holes += [(h0, t0, u0, t0 - off), (t1, h1, t1 - off, u1)]
        if log:
            log(f"  {t0:.1f}-{t1:.1f} s is the same song with other voices")
    rest = [x for s in segs for x in ([s] if any(s is x for x in sure) else _without(s, songs))]
    return _join(sorted(rest + songs, key=lambda s: s.ref_start), src16)
