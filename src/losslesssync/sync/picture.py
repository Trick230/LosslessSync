"""Cuts placed by the picture, where the sound shares nothing with the reference."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from ..audio import media
from .cuts import _splice_point
from .features import pmap
from .segments import Segment

FPS = 10                  # frames compared per second of the reference
W, H = 64, 36             # size they are read at ...
CW, CH = 24, 18           # ... and compared at, cropped to what both show
INSET = 0.06              # each edge left out: borders, overscan
CROPS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)   # of what one file shows, the part the other does
PAD_S = 12.0              # of each neighbour, where the offset is known: what a match looks like
LAG_S = 2.0               # a file's picture may be this far from its own sound
MIN_S = 1.0               # unused source worth placing
MAX_S = 90.0
MIN_JUMP = 0.15           # s lost at the cut; less than this is play_through's
MAX_JUMP = 120.0          # more lost than this is another edit, and a lot of picture to read
MIN_LEVEL = 0.45          # a match of the neighbours under this: not the same picture
LAG_DROP = 0.03           # ... and it must fall this much half a second off, or the lag is a guess
OWN = 0.5                 # each side of the cut matches its own offset this well (of that level) ...
OTHER = 0.25              # ... and the other one this much worse
WIN_S = 3.0               # ... in all of its windows, ...
WIN_OWN = 0.3             # ... each at least this well: a strange scene in there stays out
DIP_S = 0.3               # the splice in the sound is looked for this close to the picture's


def _frames(path: str, t0: float, n: int, fps: float) -> np.ndarray:
    """n small grey frames from t0 on."""
    p = media.run([media.tool("ffmpeg"), "-nostdin", "-v", "error", "-threads", "2",
                   "-ss", f"{max(t0, 0.0):.4f}", "-i", path, "-map", "0:V:0", "-an", "-sn",
                   "-vf", f"fps={fps:.6f},scale={W}:{H}:flags=area,format=gray", "-frames:v", str(n),
                   "-f", "rawvideo", "-"])
    x = np.frombuffer(p.stdout, np.uint8)
    return x[:len(x) // (W * H) * W * H].reshape(-1, H, W)


def _view(x: np.ndarray, w: float, h: float) -> np.ndarray:
    """The centre w x h (fractions) of each frame, as unit vectors."""
    def axis(n, f, m):
        c = (n - 1) / 2 + (np.arange(m) - (m - 1) / 2) / m * n * f
        i = np.clip(np.floor(c).astype(int), 0, n - 2)
        return i, (c - i).astype(np.float32)
    i, u = axis(H, h, CH)
    j, v = axis(W, w, CW)
    y = x[:, i] * (1 - u)[None, :, None] + x[:, i + 1] * u[None, :, None]
    y = (y[:, :, j] * (1 - v) + y[:, :, j + 1] * v).reshape(len(x), -1)
    y = y - y.mean(1, keepdims=True)
    return y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-3)


def _fit(S, R, t, lag: int) -> np.ndarray:
    """How well each source frame matches the reference, for sound times as frame numbers t = (source, reference)."""
    i, j = t[0] - lag, t[1]
    ok = (i >= 0) & (i < len(S)) & (j >= 1) & (j < len(R) - 1)
    out = np.zeros(len(i), np.float32)
    i, j = i[ok], j[ok]
    if len(i):
        out[ok] = np.max([(S[i] * R[j + d]).sum(1) for d in (-1, 0, 1)], axis=0)
    return out


@dataclass
class _Hole:
    i: int                    # between segments i and i + 1
    u0: float                 # unused source, speed-corrected time
    u1: float
    pad: tuple[float, float]
    s0: float                 # time of the first frame of S and of R
    r0: float
    S: np.ndarray
    R: np.ndarray

    def at(self, u: np.ndarray, offset: float):
        return (np.round((u - self.s0) * FPS).astype(int),
                np.round((u + offset - self.r0) * FPS).astype(int))


def _views(h: _Hole, crop, S=None, R=None) -> tuple[np.ndarray, np.ndarray]:
    of_ref, w, ht = crop
    full, part = 1 - 2 * INSET, ((1 - 2 * INSET) * w, (1 - 2 * INSET) * ht)
    S, R = h.S if S is None else S, h.R if R is None else R
    return (_view(S, full, full), _view(R, *part)) if of_ref else (_view(S, *part), _view(R, full, full))


def _calibrate(holes: list[_Hole], segs: list[Segment]):
    """(crop, lag in frames, level) the neighbours of the holes match best with, or None."""
    n = int(LAG_S * FPS)
    known = []                            # the frames around each neighbour, and where its times are in them
    for h in holes:
        a, b = segs[h.i], segs[h.i + 1]
        for t0, t1, offset in ((h.u0 - h.pad[0], h.u0 - 0.3, a.offset), (h.u1 + 0.3, h.u1 + h.pad[1], b.offset)):
            i, j = h.at(np.arange(t0, t1, 1 / FPS), offset)
            if len(i):
                i0, j0 = max(i[0] - n - 1, 0), max(j[0] - 1, 0)
                known.append((h, h.S[i0:i[-1] + n + 2], h.R[j0:j[-1] + 2], (i - i0, j - j0)))
    crops = [(r, w, ht) for r in (True, False) for w in CROPS for ht in CROPS
             if max(w, ht) >= 0.9 and (r or min(w, ht) < 1)]

    def level(views, lag):
        return float(np.concatenate([_fit(S, R, q[3], lag) for (S, R), q in zip(views, known)]).mean())

    def best(crop):
        views = [_views(h, crop, S, R) for h, S, R, _ in known]
        lag = max(range(-n, n + 1, 2), key=lambda g: level(views, g))
        lag = max(range(lag - 1, lag + 2), key=lambda g: level(views, g))
        off = max(level(views, lag + d) for d in (-FPS // 2, FPS // 2))
        return level(views, lag), off, crop, lag

    if not known:
        return None
    top, off, crop, lag = max(pmap(best, crops))
    return None if top < MIN_LEVEL or top - off < LAG_DROP else (crop, lag, top)


def _holds(own, other, level: float) -> bool:
    """Whether one side of a cut matches its own offset, all of it, and the other offset does not."""
    n = int(WIN_S * FPS)
    if len(own) < FPS * MIN_S:
        return True                       # too short to tell, and to matter
    parts = [own[i:i + n].mean() for i in range(0, max(len(own) - n // 2, 1), n // 2)]
    return (own.mean() >= OWN * level and own.mean() - other.mean() >= OTHER
            and min(parts) >= WIN_OWN * level)


def _in_sound(found: list[tuple[_Hole, float]], lag: float, src16) -> list[tuple[float, float]]:
    """For each (hole, cut by the picture, in sound time): where the sound is cut, as (from, to).

    Sound that is late against its picture was cut `lag` after it when it was late already, or
    with it when the delay came later. One recording is one or the other: the holes that can
    tell (the sound went on past one of the two places, or dips at one of them) decide for all."""
    def dip(t):
        return _splice_point(src16, t, DIP_S)

    late = with_it = 0
    for h, cut in found:
        if abs(lag) <= DIP_S:
            break
        a, b = (h.u0 - DIP_S <= t <= h.u1 + DIP_S for t in (cut, cut - lag))
        if a and b:
            a, b = dip(cut) is not None, dip(cut - lag) is not None
        late += a and not b
        with_it += b and not a
    out = []
    for h, cut in found:
        t = [cut] if abs(lag) <= DIP_S or late > with_it else [cut - lag] if with_it > late else [cut, cut - lag]
        if len(t) == 1:
            d = dip(t[0])
            t = [t[0] if d is None else d]
        out.append((min(max(min(t), h.u0), h.u1), min(max(max(t), h.u0), h.u1)))
    return out


def close_cuts(segs: list[Segment], ref_path: str, src_path: str, src16, k: float, taken=()):
    """The holes where the source was cut once, filled up to the cut from both sides, and the
    spans this added: [(start, end, change of offset), ...]. Holes that overlap `taken` are left alone.

    Scenes of speech alone share no sound with the reference, so a cut inside them leaves out the
    dub around it too. The picture shows where the cut is: up to it the source matches the
    reference at the offset before the hole, from it on at the offset after."""
    def load(i):
        a, b = segs[i], segs[i + 1]
        u0, u1 = a.ref_end - a.offset, b.ref_start - b.offset
        if (not MIN_JUMP < b.offset - a.offset <= MAX_JUMP or not MIN_S <= u1 - u0 <= MAX_S
                or "coarse" in (a.method, b.method)
                or any(t0 < b.ref_start and t1 > a.ref_end for t0, t1 in taken)):
            return None
        pad = min(PAD_S, a.ref_end - a.ref_start), min(PAD_S, b.ref_end - b.ref_start)
        s0 = max(u0 - pad[0] - LAG_S, 0.0)
        r0 = max(u0 - pad[0] + a.offset - 0.5, 0.0)
        S = _frames(src_path, s0 / k, int((u1 + pad[1] + LAG_S - s0) * FPS), FPS * k)
        R = _frames(ref_path, r0, int((u1 + pad[1] + b.offset + 0.5 - r0) * FPS), FPS)
        return _Hole(i, u0, u1, pad, s0, r0, S, R)

    try:
        with ThreadPoolExecutor(2) as ex:      # each is a video decoder: memory
            holes = [h for h in ex.map(load, range(len(segs) - 1)) if h and len(h.S) and len(h.R)]
    except media.MediaError:                   # no picture in one of them
        return segs, []
    cal = _calibrate(holes, segs) if holes else None
    if cal is None:
        return segs, []
    crop, lag, level = cal
    found = []
    for h in holes:
        a, b = segs[h.i], segs[h.i + 1]
        S, R = _views(h, crop)
        u = np.arange(h.u0 - h.pad[0], h.u1 + h.pad[1], 1 / FPS)
        A, B = (_fit(S, R, h.at(u, s.offset), lag) for s in (a, b))
        gain = np.concatenate([[0.0], np.cumsum(A - B)])
        cut = float(u[0]) + int(np.argmax(2 * gain - gain[-1])) / FPS
        left, right = (u >= h.u0) & (u < cut), (u >= cut) & (u < h.u1)
        if _holds(A[left], B[left], level) and _holds(B[right], A[right], level):
            found.append((h, cut))
    out, added = list(segs), []
    for (h, _), (t0, t1) in zip(found, _in_sound(found, lag / FPS, src16)):
        a, b = out[h.i], out[h.i + 1]
        end, start = t0 + a.offset, t1 + b.offset
        added += [(x, y, b.offset - a.offset) for x, y in ((a.ref_end, end), (start, b.ref_start)) if y - x > 0.01]
        out[h.i], out[h.i + 1] = replace(a, ref_end=end), replace(b, ref_start=start)
    return out, added
