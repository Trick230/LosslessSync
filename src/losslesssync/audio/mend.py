"""Corrupted codec frames in a broadcast recording, replaced by the sound around them.

A frame the receiver got wrong (24 ms in MPEG audio) comes out as a burst of near-white noise,
often in one channel only and above full scale. The recording was encoded again later, so no
decoder reports it. Speech and effects never hold that much treble for that long with so little
on both sides."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .wavio import read_info

HOP_S = 0.002
TREBLE_HZ = (5000, 14000)
HOLD = 8            # hops (16 ms) over which the level is taken
DECAY_DB = 4.0      # a hit loses more than this from its first half to its second
DECAY_HOPS = 4      # or is shorter than this
FRAME = 14          # hops that a frame spreads over, with one more on both sides
SIDE = 14           # hops (28 ms) from the middle of the frame to the sound beside it
OVER_DB = 5.0       # over the recording's own top (its 99.9th percentile)
SIDE_DB = 11.0
ALSO_DB = 8.0       # over its sides, where another channel is corrupted at the same time
FLOOR_DB = -35.0    # a quieter burst is not worth touching
MIN_S = 60.0        # shorter than this, the recording has no top to speak of
CONTEXT_S = 0.010   # sound beside the hole that its replacement has to continue
NEAR_S = 0.016      # the replacement is searched from this far away (and then repeats)
REACH_S = 0.040     # to this much further than its own length
RAMP_S = 0.001
DEAD_DB = 30.0      # one side this far under the other: the signal stopped there


def _db(p):
    return 10 * np.log10(p + 1e-12)


def _treble(x, sr: int) -> np.ndarray:
    """Power above 5 kHz in each hop of one channel."""
    n = round(HOP_S * sr)
    win = np.hanning(n).astype(np.float32)
    f = np.fft.rfftfreq(n, 1 / sr)
    band = (f >= TREBLE_HZ[0]) & (f <= TREBLE_HZ[1])
    out = [np.zeros(0)]
    for i in range(0, len(x) // n, 20000):
        y = np.asarray(x[i * n:(i + 20000) * n], np.float32)
        y = y[:len(y) // n * n].reshape(-1, n) * win
        out.append((np.abs(np.fft.rfft(y, axis=1)[:, band]) ** 2).sum(1))
    return np.concatenate(out) * 2 / (n * float((win ** 2).sum()))


def _levels(x, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Treble level of each hop, and the same held over HOLD hops."""
    p = _treble(x, sr)
    return _db(p), _db(np.convolve(p, np.ones(HOLD) / HOLD, "same"))


def _bursts(hop, lev, at, side_db: float, hits: bool) -> list[tuple[int, int]]:
    """The hops of each burst that peaks at one of the hops at; hits: some may be just that."""
    out: list[tuple[int, int]] = []
    for i in at:
        if i < 2 * SIDE or i + 2 * SIDE >= len(lev) or lev[i] < lev[i - SIDE:i + SIDE + 1].max():
            continue
        beside = max(lev[i - SIDE], lev[i + SIDE])
        if lev[i] - beside < side_db:
            continue
        loud = hop[i - SIDE:i + SIDE + 1] > max(lev[i] - 15, beside + 3)
        a = b = SIDE                      # the run around i, over single quieter hops
        while a > 0 and loud[max(a - 2, 0):a].any():
            a -= 1
        while b < 2 * SIDE and loud[b + 1:b + 3].any():
            b += 1
        v = hop[i - SIDE + a:i - SIDE + b + 1]
        if hits and (len(v) < DECAY_HOPS or np.median(v[:len(v) // 2])
                     - np.median(v[len(v) // 2:]) > DECAY_DB):
            continue
        # one hop more on both sides: the decoder's window spreads the frame
        a, b = i - SIDE + a - 1, i - SIDE + b + 2
        while b - a < FRAME + 2 and hop[b] > lev[i] - 15:       # its end, when it fades
            b += 1
        if not out or a >= out[-1][1]:
            out.append((a, b))
    return out


def find(x, sr: int) -> list[list[tuple[int, int]]]:
    """Corrupted frames of samples (frames, channels): the sample ranges in each channel."""
    chans = range(x.shape[1])
    if len(x) < MIN_S * sr:
        return [[] for _ in chans]
    with ThreadPoolExecutor(2) as pool:
        levels = list(pool.map(lambda c: _levels(x[:, c], sr), chans))
    hits = []
    for hop, lev in levels:
        need = max(np.percentile(hop, 99.9) + OVER_DB, FLOOR_DB)
        hits.append(_bursts(hop, lev, np.flatnonzero(lev > need), SIDE_DB, True))
    n = round(HOP_S * sr)
    out: list[list[tuple[int, int]]] = [[] for _ in chans]
    for a, b in sorted({s for h in hits for s in h}):
        # the same frame in each channel, which may have less of it
        mine = {c: [s for s in hits[c] if s[0] < b and a < s[1]]
                or [s for s in _bursts(hop, lev, range(a, b), ALSO_DB, False)[:1]
                    if min(s[1], b + 1) - max(s[0], a - 1) >= HOLD]
                for c, (hop, lev) in enumerate(levels)}
        p = min(s[0] for v in mine.values() for s in v)
        q = max(s[1] for v in mine.values() for s in v)
        for c in chans:
            if mine[c]:                   # too long for one: another frame in each
                u, v = (p, q) if q - p <= FRAME + 4 else mine[c][0]
                if not out[c] or u * n >= out[c][-1][1]:
                    out[c].append((u * n, v * n))
    return out


def _lag(x, at: int, c: int, n: int, lo: int, hi: int, side: int) -> int:
    """How far away on that side (-1 before, 1 after) the sound goes on like the c samples at,
    with n samples as loud as those (or fewer, to repeat) to fill the hole with."""
    ref = x[at:at + c]
    e = (ref ** 2).sum() + 1e-12
    best, lag = -2.0, lo
    for p in range(lo, hi):
        i = at + side * p
        y = x[i:i + c]
        m = min(n, p)
        f = x[i + c:i + c + m] if side < 0 else x[i - m:i]
        r = np.sqrt(((f ** 2).mean() + 1e-12) / (e / c))
        s = float((ref * y).sum() / np.sqrt(e * ((y ** 2).sum() + 1e-12)) * min(r, 1 / r))
        if s > best:
            best, lag = s, p
    return lag


def conceal(x, a: int, b: int, sr: int):
    """Replace x[a:b] of one channel, in place, with the sound before it running into the sound
    after it. Where the signal stops on one side, only the other side is carried on."""
    c, r, n = round(CONTEXT_S * sr), max(round(RAMP_S * sr), 1), b - a
    near, far = round(NEAR_S * sr), n + r + round(REACH_S * sr)
    o = max(a - far - c, 0)
    w = np.array(x[o:b + far + c + r], np.float64)
    a, b = a - o, b - o
    if a < n + r + c or len(w) < b + n + r + c:
        return
    before, after = _db((w[a - c:a] ** 2).mean()), _db((w[b:b + c] ** 2).mean())
    p = _lag(w, a - c, c, n, near, min(far, a - c), -1)
    q = _lag(w, b, c, n, near, min(far, len(w) - b - c), 1)
    i = np.arange(-r, n + r)              # from the hole's first sample, j back from its last
    j = n - 1 - i
    left = w[a - p + np.where(i < 0, i, i % p)]
    right = w[b + q - 1 - np.where(j < 0, j, j % q)]
    fade = 0.5 - 0.5 * np.cos(np.pi * (np.arange(n + 2 * r) + 0.5) / (n + 2 * r))
    dead_l, dead_r = before < after - DEAD_DB, after < before - DEAD_DB
    y = right if dead_l else left if dead_r else left * (1 - fade) + right * fade
    ramp = (np.arange(r) + 0.5) / r
    keep = np.zeros(n + 2 * r)
    keep[:r], keep[-r:] = 1 - ramp, ramp
    if dead_l:
        keep[:r] = 1
    if dead_r:
        keep[-r:] = 1
    x[o + a - r:o + b + r] = w[a - r:b + r] * keep + y * (1 - keep)


def mend(x, sr: int) -> list[tuple[float, float]]:
    """Conceal the corrupted frames of samples (frames, channels), in place; their times."""
    spans: list[tuple[float, float]] = []
    for c, hits in enumerate(find(x, sr)):
        for a, b in hits:
            conceal(x[:, c], a, b, sr)
            spans.append((a / sr, b / sr))
    out: list[tuple[float, float]] = []
    for t0, t1 in sorted(spans):          # the same frame in two channels
        if out and t0 < out[-1][1]:
            out[-1] = (out[-1][0], max(t1, out[-1][1]))
        else:
            out.append((t0, t1))
    return out


def mend_at(x, sr: int, spans) -> np.ndarray:
    """A mono copy of the same sound, mended at the times found in the original."""
    x = np.array(x)
    for t0, t1 in spans:
        conceal(x, round(t0 * sr), round(t1 * sr), sr)
    return x


def mend_wav_at(path: str, spans):
    """Every channel of a float WAV file, in place, at the times found elsewhere."""
    info = read_info(path)
    x = np.memmap(path, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    try:
        for t0, t1 in spans:
            a, b = round(t0 * info.sr), round(t1 * info.sr)
            if 0 <= a and b <= info.frames:
                for c in range(info.channels):
                    conceal(x[:, c], a, b, info.sr)
    finally:
        x.flush()
        del x


def mend_wav(path: str) -> list[tuple[float, float]]:
    """The same on a float WAV file."""
    info = read_info(path)
    if info.frames < MIN_S * info.sr:
        return []
    x = np.memmap(path, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    try:
        return mend(x, info.sr)
    finally:
        x.flush()
        del x
