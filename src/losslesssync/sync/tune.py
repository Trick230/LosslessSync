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
CANDIDATES = 8            # lags tried: a tune also matches itself some bars away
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
    """The CANDIDATES best lags of A in B (frames: A[i] ~ B[i + lag]) that share that many seconds."""
    n, m = len(A), len(B)
    k = sfft.next_fast_len(n + m, real=True)
    c = sfft.irfft((sfft.rfft(B - B.mean(0), k, axis=0)
                    * np.conj(sfft.rfft(A - A.mean(0), k, axis=0))).sum(1), k)
    lags = np.arange(1 - n, m)
    over = np.minimum(n, m - lags) - np.maximum(0, -lags)
    keep = over >= share * FPS
    lags = lags[keep]
    c = c[lags] / np.sqrt(over[keep])
    out = []
    for _ in range(CANDIDATES):
        p = int(np.argmax(c))
        if c[p] == -np.inf:
            break
        out.append(int(lags[p]))
        c[max(0, p - 15):p + 16] = -np.inf
    return out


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


def _without(seg: Segment, songs: list[Segment]) -> list[Segment]:
    """What is left of a segment beside the songs: neither their place nor their source. Nothing
    of a coarse one, if they take most of it at another offset: its chunks matched the wrong bars."""
    parts = [(seg.ref_start, seg.ref_end)]
    wrong = False
    for x in songs:
        same = abs(x.offset - seg.offset) < 0.05
        for a, b in ((x.ref_start, x.ref_end),
                     (x.ref_start - x.offset + seg.offset, x.ref_end - x.offset + seg.offset)):
            took = min(b, seg.ref_end) - max(a, seg.ref_start)
            wrong |= seg.method == "coarse" and not same and took > 0.5 * (seg.ref_end - seg.ref_start)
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
        songs.append(Segment(anchors=[], offset=off, spread_ms=spread, method="tune",
                             ref_start=t0, ref_end=t1))
        holes += [(h0, t0, u0, t0 - off), (t1, h1, t1 - off, u1)]
        if log:
            log(f"  {t0:.1f}-{t1:.1f} s is the same song with other voices")
    rest = [x for s in segs for x in ([s] if any(s is x for x in sure) else _without(s, songs))]
    return sorted(rest + songs, key=lambda s: s.ref_start)
