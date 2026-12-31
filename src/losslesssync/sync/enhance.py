"""--enhance: bring a synced TV dub closer to the reference's sound without touching its
voices' timbre. Both tracks are separated (vocals / rest); everything is measured on what
they share, so each part shrinks to nothing where the reference does not support it:

  chain EQ   the inverse of the TV chain, per 1/3 octave, measured on the dub's music and
             effects against the reference's (median ratio, weighted by its consistency)
  voice air  above the dub vocals' cut-off, their own top octave patched upwards, as much
             air as the reference's vocals have over the same octave
  rest highs above the dub rest's cut-off, at a level that follows the dub: the reference's
             real highs supply what they have, the dub's patched octave the rest
  dynamics   the dub rest's level follows the reference rest's over time (undoes the TV
             compression), scaled by how well the two levels agree

Two passes over blocks on one STFT grid: measure the whole track (band levels only), then
apply block by block; a block's padding covers every smoothing, so there are no seams."""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, rfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import get_window

from ..audio import media
from ..audio.wavio import WavWriter, read_info
from ..stretch import signalsmith, stems

NFFT, HOP = 4096, 1024
PAD = 16 * HOP                 # block padding: covers the STFT and every smoothing below
BLOCK = 1440 * HOP             # ~30 s at 48 kHz
FLOOR_DB = -70.0               # a band-frame quieter than this is not content
CUTOFF_LACK_DB = 20.0          # the dub lacks this much against the reference: past its cut-off
MAX_EQ_DB = 9.0
MAX_AIR_DB = 24.0              # patched octave: most it is raised
MAX_REF_HIGHS_DB = 6.0         # the reference's highs: most they are raised
MAX_DYN_DB = 6.0
DYN_FRAME_S = 0.05
FULL_BAND_HZ = 16000.0         # a cut-off at or above this: nothing to extend
WORKERS = 3                    # blocks in flight at once (~0.4 GB each); results kept in order


def _bands(sr: int):
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    edges = 40 * 2 ** (np.arange(0, 40) / 3)
    edges = edges[edges < sr / 2]
    idx = np.unique(np.concatenate([[0], np.searchsorted(f, edges)]))
    centers = np.array([f[a:b].mean() if b > a else f[a] for a, b in
                        zip(idx, list(idx[1:]) + [len(f)])])
    return f, idx, np.maximum(centers, 1.0)


_HANN = get_window("hann", NFFT)
_WIN = (_HANN / _HANN.sum()).astype(np.float32)     # analysis, scaling "spectrum"
_SYN = (_HANN * _HANN.sum()).astype(np.float32)     # synthesis, undoes it


def _spec(x: np.ndarray, sr: int) -> np.ndarray:
    """scipy.signal.stft(x.T, sr, nperseg=NFFT, noverlap=NFFT-HOP)[2] (channels x bins x
    frames), multithreaded: the same zero boundary and padding, the window pre-scaled."""
    x = np.asarray(x, np.float32).T
    n = x.shape[-1] + NFFT
    n += (-(n - NFFT) % HOP) % NFFT
    y = np.zeros(x.shape[:-1] + (n,), np.float32)
    y[..., NFFT // 2:NFFT // 2 + x.shape[-1]] = x
    fr = sliding_window_view(y, NFFT, axis=-1)[..., ::HOP, :] * _WIN
    return np.moveaxis(rfft(fr, axis=-1, workers=-1), -1, -2)


def _ola(fr: np.ndarray) -> np.ndarray:
    """Overlap-add of frames (... x frames x NFFT) at HOP, boundary trimmed as in _spec."""
    nseg, r = fr.shape[-2], NFFT // HOP
    x = np.zeros(fr.shape[:-2] + (nseg + r - 1, HOP), fr.dtype)
    fr = fr.reshape(fr.shape[:-1] + (r, HOP))
    for k in range(r):
        x[..., k:k + nseg, :] += fr[..., k, :]
    return x.reshape(x.shape[:-2] + (-1,))[..., NFFT // 2:-(NFFT // 2)]


def _back(Z: np.ndarray, sr: int) -> np.ndarray:
    """scipy.signal.istft(Z, sr, nperseg=NFFT, noverlap=NFFT-HOP)[1].T (samples x
    channels), multithreaded and overlap-added per HOP chunk instead of per frame."""
    fr = irfft(np.moveaxis(Z, -2, -1), n=NFFT, axis=-1, workers=-1) * _SYN
    norm = _ola(np.broadcast_to((_HANN ** 2).astype(np.float32), (Z.shape[-1], NFFT)))
    return (_ola(fr) / np.where(norm > 1e-10, norm, 1.0).astype(np.float32)).T


def _band_pow(Z: np.ndarray, idx) -> np.ndarray:
    """Band power per frame (bands x frames), mean over channels."""
    return np.add.reduceat((Z.real ** 2 + Z.imag ** 2).mean(axis=0), idx, axis=0)


def _db(P: np.ndarray, smooth: int) -> np.ndarray:
    return 10 * np.log10(uniform_filter1d(P, smooth, axis=1) + 1e-14)


def _to_bins(g_band: np.ndarray, f, centers) -> np.ndarray:
    """Band values (bands[, frames]) -> bins, linear in log frequency between band centres."""
    lf, lc = np.log(np.maximum(f, 1.0)), np.log(centers)
    W = np.stack([np.interp(lf, lc, e) for e in np.eye(len(lc))], axis=1)   # bins x bands
    return (W @ g_band).astype(np.float32)


def _ordered(fn, items, workers: int = WORKERS):
    """fn over items in up to `workers` threads (numpy and the FFT release the GIL), the
    results yielded in the items' order, at most workers + 1 of them pending."""
    if workers <= 1:
        yield from map(fn, items)
        return
    with ThreadPoolExecutor(workers) as ex:
        q: deque = deque()
        for it in items:
            q.append(ex.submit(fn, it))
            if len(q) > workers:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


def _blocks(n: int, block: int):
    """(a, b, lo, hi): core samples a..b (a on the frame grid), padded lo..hi."""
    for a in range(0, n, block):
        b = min(n, a + block)
        yield a, b, max(0, a - PAD), min(n, b + PAD)


def _take(x, lo: int, hi: int) -> np.ndarray:
    """x[lo:hi] as float32, zero-padded where x is shorter (the reference may end early)."""
    y = np.asarray(x[lo:hi], np.float32)
    if len(y) < hi - lo:
        y = np.concatenate([y, np.zeros((hi - lo - len(y),) + y.shape[1:], np.float32)])
    return y


def _frames(a: int, b: int, lo: int) -> slice:
    """Block-local STFT frames whose centres fall in a..b (global frame j sits at j*HOP)."""
    return slice((a - lo) // HOP, (a - lo) // HOP + (b - a + HOP - 1) // HOP)


# ---- pass 1: measure ---------------------------------------------------------------------

def measure_part(x, xv, n: int, sr: int, block: int = BLOCK):
    """One side of measure() over n samples: the band powers per frame of the rest (x - xv)
    and of the vocals xv, and the rest's energy per 50 ms."""
    assert block % HOP == 0
    idx = _bands(sr)[1]
    nf = (n + HOP - 1) // HOP
    rest, voc = (np.zeros((len(idx), nf), np.float32) for _ in range(2))
    fr = int(DYN_FRAME_S * sr)
    nd = (n + fr - 1) // fr
    lvl = np.zeros(nd)

    def one(blk):
        a, b, lo, hi = blk
        v = _take(xv, lo, hi)
        y = _take(x, lo, hi) - v
        sl, g = _frames(a, b, lo), slice(a // HOP, a // HOP + (b - a + HOP - 1) // HOP)
        e = (y[a - lo:b - lo].astype(np.float64) ** 2).mean(axis=1)
        return (g, _band_pow(_spec(y, sr), idx)[:, sl], _band_pow(_spec(v, sr), idx)[:, sl],
                np.bincount(np.arange(a, b) // fr, e, minlength=nd)[:nd])

    for g, pr, pv, lv in _ordered(one, list(_blocks(n, block))):
        rest[:, g], voc[:, g] = pr, pv
        lvl += lv
    return rest, voc, lvl


def measure(d, r, dv, rv, sr: int, exclude=(), block: int = BLOCK, dub=None) -> SimpleNamespace:
    """Band powers per frame of the dub's and the reference's parts, and 50 ms levels of
    the rests; frames inside exclude (sample ranges: the gaps the fill shows through) do not
    count. dub: measure_part of the dub's side, when it was measured before."""
    n = len(d)
    f, idx, centers = _bands(sr)
    nf = (n + HOP - 1) // HOP
    fr = int(DYN_FRAME_S * sr)
    nd = (n + fr - 1) // fr
    P, lvl = {}, {}
    P["a"], P["dv"], lvl["a"] = dub or measure_part(d, dv, n, sr, block)
    P["ri"], P["rv"], lvl["ri"] = measure_part(r, rv, n, sr, block)
    keep = np.ones(nf, bool)
    keep_d = np.ones(nd, bool)
    for a, b in exclude:
        keep[max(0, a // HOP):(b + HOP - 1) // HOP] = False
        keep_d[max(0, a // fr):(b + fr - 1) // fr] = False
    cnt = np.full(nd, fr)
    cnt[-1] = n - (nd - 1) * fr
    la, lr = (10 * np.log10(lvl[k] / np.maximum(cnt, 1) + 1e-12) for k in ("a", "ri"))
    return SimpleNamespace(f=f, idx=idx, centers=centers, n=n, sr=sr, P=P, keep=keep,
                           la=la, lr=lr, keep_d=keep_d, fr=fr)


def chain_eq(m) -> tuple[np.ndarray, dict]:
    """Per band gain (dB) of the inverse TV chain; loudness of the shared content kept."""
    Ea, Er = _db(m.P["a"], 9)[:, m.keep], _db(m.P["ri"], 9)[:, m.keep]
    nb = len(m.idx)
    g, w = np.zeros(nb), np.zeros(nb)
    if Ea.shape[1]:
        top_a, top_r = Ea.max(axis=0), Er.max(axis=0)
        for b in range(nb):
            act = (Er[b] > FLOOR_DB) & (Ea[b] > FLOOR_DB) & (Er[b] > top_r - 45) \
                & (Ea[b] > top_a - 45)
            if act.sum() < 200:
                continue
            x = Er[b][act] - Ea[b][act]
            med, iqr = float(np.median(x)), float(np.subtract(*np.percentile(x, [75, 25])))
            conf = float(np.clip(1 - (iqr - 3) / 9, 0, 1)) * min(1.0, act.sum() / 1000)
            if med > CUTOFF_LACK_DB:            # nothing there to lift: the TV's cut-off
                conf = 0.0
            g[b], w[b] = med, conf
        pw = np.mean(10 ** (Ea / 10), axis=1)
        ok = w > 0
        if ok.any():
            g -= np.sum((pw * g)[ok]) / np.sum(pw[ok])
    corr = np.clip(g * w, -MAX_EQ_DB, MAX_EQ_DB)
    corr = np.convolve(np.pad(corr, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return corr, {"eq_db": {f"{c:.0f}": round(float(x), 2) for c, x in zip(m.centers, corr)
                            if 40 <= c <= 20000}}


def air(m, part: str, ref: str, by_ref: bool) -> SimpleNamespace | None:
    """Bandwidth extension plan for one dub part: cut-off, source octave, air per band
    (dB against the source octave, from the reference part) and the per-frame target band
    levels. None when the part is not band-limited or the reference has no air to copy."""
    f, idx, centers = m.f, m.idx, m.centers
    Ed, Ev = _db(m.P[part], 3), _db(m.P[ref], 3)
    sd = 10 * np.log10(np.mean(10 ** (Ed[:, m.keep] / 10), axis=1) + 1e-14)
    mids = sd[(centers > 2000) & (centers < 5000)].mean()
    top = [b for b in range(len(idx)) if centers[b] > 4000 and sd[b] > mids - 30]
    if not top:
        return None
    bc = max(top) + 1
    if by_ref:
        # music/effects keep some content past the TV's cut-off (within 30 dB of their
        # mids): the first band from 6 kHz up where they lack enough against the reference
        k = m.keep
        act = Ev[:, k] > FLOOR_DB
        lack = [float(np.median((Ev[b, k] - Ed[b, k])[act[b]])) if act[b].sum() > 200 else 0.0
                for b in range(len(idx))]
        cand = [b for b in range(len(idx)) if centers[b] >= 6000 and lack[b] > CUTOFF_LACK_DB]
        if not cand:
            return None
        bc = min(bc, cand[0])
    if bc >= len(idx):
        return None
    kc = int(idx[bc])
    fc = float(f[kc])
    if fc >= FULL_BAND_HZ:
        return None
    src = (centers >= fc / 2) & (centers < fc)

    def src_db(E):
        return 10 * np.log10(np.sum(10 ** (E[src] / 10), axis=0) + 1e-14)

    s_d, s_v = src_db(Ed), src_db(Ev)
    voiced = m.keep & (s_v > np.percentile(s_v[m.keep], 60)) & (s_v > FLOOR_DB)
    if voiced.sum() < 200:
        return None
    R = np.array([np.median(Ev[b][voiced] - s_v[voiced]) for b in range(len(idx))])
    R[:bc] = -200.0
    return SimpleNamespace(bc=bc, kc=kc, fc=fc, R=R, tgt=s_d[None, :] + R[:, None])


def dynamics(m) -> tuple[np.ndarray | None, dict]:
    """Gain (dB per 50 ms frame) that makes the dub rest's level follow the reference rest's,
    scaled by how well the two agree (correlation of the levels: 0.3 -> none, 0.6 -> all)."""
    la = uniform_filter1d(m.la, 8)
    lr = uniform_filter1d(m.lr, 8)
    act = (la > -60) & (lr > -60) & m.keep_d
    if act.sum() < 100:
        return None, {}
    c = float(np.corrcoef(la[act], lr[act])[0, 1])
    if not np.isfinite(c):                # flat levels: nothing to follow
        c = 0.0
    conf = float(np.clip((c - 0.3) / 0.3, 0, 1))
    d = lr - la
    g = np.where(act, np.clip(d - np.median(d[act]), -MAX_DYN_DB, MAX_DYN_DB), 0.0) * conf
    g = uniform_filter1d(g, 20)                                   # 1 s
    info = {"dyn_corr": round(c, 3), "dyn_conf": round(conf, 2),
            "dyn_sd_db": round(float(g[act].std()), 2)}
    return (g if conf > 0 else None), info


# ---- pass 2: apply -----------------------------------------------------------------------

def _patch(Z: np.ndarray, kc: int) -> np.ndarray:
    """Z's top octave below bin kc copied upwards over the bins from kc on (zero below)."""
    k = np.arange(Z.shape[1])
    half = kc // 2
    srcbin = np.where(k >= kc, half + (k - kc) % max(1, kc - half), k)
    G = Z[:, srcbin, :]
    G[:, :kc, :] = 0
    return G


def _edge(gb: np.ndarray, f, fc: float) -> np.ndarray:
    gb[f < fc] = 0
    ramp = (f >= fc) & (f < fc * 1.12)              # soft edge into the extension
    gb[ramp] *= ((f[ramp] - fc) / (fc * 0.12))[:, None]
    return gb


def plan(m) -> tuple[SimpleNamespace, dict]:
    eq, rep = chain_eq(m)
    va = air(m, "dv", "rv", by_ref=False)
    ra = air(m, "a", "ri", by_ref=True)
    dyn, drep = dynamics(m)
    rep.update(drep)
    if va:
        rep["voice_cutoff_hz"] = round(va.fc)
        rep["voice_air_db"] = {f"{m.centers[b]:.0f}": round(float(va.R[b]), 1)
                               for b in range(va.bc, len(m.idx)) if va.R[b] > -60}
    if ra:
        rep["rest_cutoff_hz"] = round(ra.fc)
        rep["rest_air_db"] = {f"{m.centers[b]:.0f}": round(float(ra.R[b]), 1)
                              for b in range(ra.bc, len(m.idx)) if ra.R[b] > -60}
    gt = None
    if dyn is not None:            # 50 ms frames -> STFT frame centres, linear
        nf = m.P["a"].shape[1]
        t = (np.arange(len(dyn)) + 0.5) * m.fr
        gt = (10 ** (np.interp(np.arange(nf) * HOP, t, dyn) / 20)).astype(np.float32)
    eqb = _to_bins(10 ** (eq / 20), m.f, m.centers)
    # how much of each frame is the dub's own: in the gaps the fill (the reference itself)
    # shows through, so nothing is applied there; ramps over ~0.3 s at their edges
    w = uniform_filter1d(m.keep.astype(np.float32), 15)
    return SimpleNamespace(eq=eqb, va=va, ra=ra, gt=gt, w=w, Er=_db(m.P["ri"], 3)), rep


def apply_block(p, m, xd, xr, xdv, xrv, f0: int, stats: dict) -> np.ndarray:
    """The enhanced dub over one padded block whose first STFT frame is global frame f0."""
    sr, f, idx, centers = m.sr, m.f, m.idx, m.centers
    Zdv = _spec(xdv, sr)
    Za = _spec(xd, sr) - Zdv
    nfr = Za.shape[2]
    fs = slice(f0, f0 + nfr)

    def above_n(a):
        return np.arange(len(idx))[:, None] >= a.bc

    w = _fit(p.w[None, fs], nfr)[0]
    gt = 1 + (_fit(p.gt[None, fs], nfr)[0] - 1) * w if p.gt is not None else None
    out = Zdv + (Za * gt[None, None, :] if gt is not None else Za)
    out *= (1 + (p.eq[:, None] - 1) * w[None, :])[None]
    if p.va:                                    # voice air from the dub vocals' own octave
        G = _patch(Zdv, p.va.kc)
        Eg = _db(_band_pow(G, idx), 3)
        tgt = _fit(p.va.tgt[:, fs], nfr)
        gain = np.where(above_n(p.va), 10 ** ((tgt - Eg) / 20), 0.0)
        gain = uniform_filter1d(np.minimum(gain, 10 ** (MAX_AIR_DB / 20)), 3, axis=1) * w[None]
        out += G * _edge(_to_bins(gain, f, centers), f, p.va.fc)[None]
    if p.ra:                                    # rest highs: reference first, patch fills
        Zri = _spec(np.asarray(xr, np.float32) - xrv, sr)
        G = _patch(Za, p.ra.kc)
        Eg = _db(_band_pow(G, idx), 3)
        Er = _fit(p.Er[:, fs], nfr)
        tgt = _fit(p.ra.tgt[:, fs], nfr)
        above = above_n(p.ra)
        t_lin = 10 ** (tgt / 10)
        a_r = np.minimum(10 ** (MAX_REF_HIGHS_DB / 20), np.sqrt(t_lin / 10 ** (Er / 10)))
        rem = np.maximum(t_lin - a_r ** 2 * 10 ** (Er / 10), 0)
        a_g = np.minimum(np.sqrt(rem / 10 ** (Eg / 10)), 10 ** (MAX_AIR_DB / 20))
        a_r = uniform_filter1d(np.where(above, a_r, 0.0), 9, axis=1)
        a_g = uniform_filter1d(np.where(above, a_g, 0.0), 9, axis=1)
        k = w if gt is None else w * gt         # the highs follow the rest's dynamics too
        a_r, a_g = a_r * k[None], a_g * k[None]
        stats["ref"] += float((a_r ** 2 * 10 ** (Er / 10))[p.ra.bc:].sum())
        stats["own"] += float((a_g ** 2 * 10 ** (Eg / 10))[p.ra.bc:].sum())
        out += Zri * _edge(_to_bins(a_r, f, centers), f, p.ra.fc)[None]
        out += G * _edge(_to_bins(a_g, f, centers), f, p.ra.fc)[None]
    return _back(out, sr)


def _fit(A: np.ndarray, nfr: int) -> np.ndarray:
    """Global per-frame array sliced to a block: the block's STFT may hold a frame or two
    past the track's end."""
    if A.shape[1] >= nfr:
        return A[:, :nfr]
    return np.pad(A, ((0, 0), (0, nfr - A.shape[1])), mode="edge")


def process(d, r, dv, rv, sr: int, out_wav: str, mask: int = 0, exclude=(),
            block: int = BLOCK, log=print, ceiling_db: float | None = -0.1, dub=None) -> dict:
    """Writes the enhanced dub d (frames x channels) to out_wav (float WAV); r is the
    reference at the dub's pitch on the same timeline (may be shorter), dv/rv their vocals.
    Returns what was measured and done (for the report; 'peak' is the output's sample peak).
    With ceiling_db the output is scaled down if it peaks above it (see finish).
    dub: see measure."""
    assert block % HOP == 0
    n, ch = len(d), d.shape[1]
    m = measure(d, r, dv, rv, sr, exclude, block, dub)
    p, rep = plan(m)
    stats = {"ref": 0.0, "own": 0.0}
    peak_in = peak = 0.0
    w = WavWriter(out_wav, n, ch, sr, mask)
    try:
        def one(blk):
            a, b, lo, hi = blk
            xd, xr, xdv, xrv = (_take(x, lo, hi) for x in (d, r, dv, rv))
            st = {"ref": 0.0, "own": 0.0}
            return blk, xd, apply_block(p, m, xd, xr, xdv, xrv, lo // HOP, st), st

        for (a, b, lo, _hi), xd, y, st in _ordered(one, list(_blocks(n, block))):
            for k in stats:
                stats[k] += st[k]
            core = np.zeros((b - a, ch), np.float32)
            got = y[a - lo:b - lo]
            core[:len(got)] = got
            peak_in = max(peak_in, float(np.abs(xd[a - lo:b - lo]).max(initial=0)))
            peak = max(peak, float(np.abs(core).max(initial=0)))
            w.write(core)
    finally:
        w.close()
    rep["peak"], rep["peak_in"] = peak, peak_in
    if p.ra:
        rep["rest_highs_from_ref_pct"] = round(100 * stats["ref"] / max(stats["ref"] + stats["own"], 1e-30), 1)
    eq = " ".join(f"{k}:{v:+.1f}" for k, v in rep["eq_db"].items() if abs(v) >= 0.5)
    log(f"  enhance: chain EQ {eq or 'flat'} (dB)")
    voice = f"above {rep['voice_cutoff_hz']} Hz" if p.va else "none (full band or no air to copy)"
    highs = (f"above {rep['rest_cutoff_hz']} Hz ({rep['rest_highs_from_ref_pct']:.0f}% from the "
             f"reference)" if p.ra else "none")
    agree = f"levels agree r={rep['dyn_corr']:.2f}" if "dyn_corr" in rep else "too little shared"
    dyn = (f"follow the reference ({agree}, x{rep['dyn_conf']:.1f}, sd {rep['dyn_sd_db']:.1f} dB)"
           if p.gt is not None else f"unchanged ({agree})")
    log(f"  enhance: voice air {voice}; rest highs {highs}; dynamics {dyn}")
    if ceiling_db is not None:
        rep["gain_db"] = finish(out_wav, rep, 0.0, ceiling_db)
    return rep


def finish(path: str, rep: dict, gain_db: float, ceiling_db: float) -> float:
    """Scales the enhanced WAV by gain_db, less if that would take its peak above the
    ceiling (or above the track's own peak before enhancing, if that was higher already).
    Returns the gain applied (dB)."""
    s = 10 ** (gain_db / 20)
    limit = max(10 ** (ceiling_db / 20), rep["peak_in"])
    if rep["peak"] * s > limit:
        s = limit / rep["peak"]
    if abs(s - 1) > 1e-6:
        info = read_info(path)
        x = np.memmap(path, dtype="<f4", mode="r+", offset=info.offset,
                      shape=(info.frames, info.channels))
        for a in range(0, info.frames, BLOCK):
            x[a:a + BLOCK] *= s
        x.flush()
        del x
    return round(float(20 * np.log10(s)), 2)


def _spans(n: int, sr: int, exclude) -> list[tuple[float, float]]:
    """Seconds of the track outside the excluded sample ranges."""
    out, t = [], 0
    for a, b in sorted(exclude):
        if a > t:
            out.append((t / sr, a / sr))
        t = max(t, b)
    if t < n:
        out.append((t / sr, n / sr))
    return out


def run(out_wav: str, ref_path: str, ref_st, pitch: float, exclude, tmp: str, opt, log,
        ceiling_db: float = -0.1, vocals_wav: str | None = None,
        ref=None) -> dict | None:
    """--enhance on the rendered track out_wav (in place): the reference decoded on the same
    timeline and shifted to the track's pitch, each separated in its own job (the helper
    holds one track at a time). The track keeps its loudness (measured outside the gaps,
    before and after) and its peak stays under ceiling_db. None (track untouched) when it
    cannot run; out_wav is only replaced by a finished file.
    vocals_wav: the track's vocals (same layout and length as out_wav), ref: the reference
    already at the track's pitch and layout and its vocals: separated before, so reused
    (one that does not match the track's layout is ignored). ref can be a function that waits
    for that pair (or None): the dub's side is measured before it is called."""
    info = read_info(out_wav)
    if info.channels > 2:
        log("  --enhance: more than 2 channels (cannot separate): skipped")
        return None
    ref_wav = os.path.join(tmp, "enh_ref.wav")
    enh_wav = os.path.join(tmp, "enh.wav")
    spans = _spans(info.frames, info.sr, exclude)
    d = r = vd = vr = dub = None
    own_ref = False
    try:
        before = media.loudness(out_wav, media.audio_streams(out_wav)[0], spans)
        n = info.frames
        d = info.memmap()
        if vocals_wav:
            vi = read_info(vocals_wav)
            if (vi.channels, vi.sr, vi.frames) == (info.channels, info.sr, n):
                vd = vi.memmap()
        if callable(ref):
            if vd is not None:
                dub = measure_part(d, vd, n, info.sr)
            ref = ref()
        if ref:
            ri, rvi = read_info(ref[0]), read_info(ref[1])
            if (ri.channels, ri.sr) == (info.channels, info.sr) == (rvi.channels, rvi.sr):
                r, vr = ri.memmap()[:n], rvi.memmap()[:n]
        if r is None:
            own_ref = True
            media.decode_to_wav(ref_path, ref_st, ref_wav, info.channels, info.sr)
            if pitch != 1.0:
                shifted = os.path.join(tmp, "enh_ref_p.wav")
                signalsmith.pitch_shift(ref_wav, shifted, pitch)
                os.replace(shifted, ref_wav)
            r = read_info(ref_wav).memmap()[:n]
        todo = [w for w, v in (("the track's", vd), ("the reference's", vr)) if v is None]
        if todo:
            log(f"enhancing: separating {' and '.join(todo)} vocals "
                f"({len(todo) * n / info.sr / 60:.0f} min)...")
        else:
            log("enhancing (the separated stems reused)...")

        def go(vd, vr):
            return process(d, r, vd, vr, info.sr, enh_wav, info.mask, exclude, log=log,
                           ceiling_db=None, dub=dub)

        try:
            if vd is None and vr is None:
                rep = stems.separate_spans(
                    [d], info.sr, info.mask, tmp, opt, "enh_d",
                    then=lambda vd: stems.separate_spans(
                        [r], info.sr, info.mask, tmp, opt, "enh_r",
                        then=lambda vr: go(vd[0], vr[0])))
            elif vd is None:
                rep = stems.separate_spans([d], info.sr, info.mask, tmp, opt, "enh_d",
                                           then=lambda v: go(v[0], vr))
            elif vr is None:
                rep = stems.separate_spans([r], info.sr, info.mask, tmp, opt, "enh_r",
                                           then=lambda v: go(vd, v[0]))
            else:
                rep = go(vd, vr)
        finally:
            d = r = vd = vr = None      # unmapped: the files can be replaced (Windows)
        after = media.loudness(enh_wav, media.audio_streams(enh_wav)[0], spans)
        want = before[0] - after[0] if before and after else 0.0
        got = finish(enh_wav, rep, want, ceiling_db)
        rep["gain_db"] = got
        log(f"  enhance: level {got:+.2f} dB to keep the track's loudness"
            + (f" ({want - got:.1f} dB quieter than before: peaks)" if want - got > 0.05 else ""))
        os.replace(enh_wav, out_wav)
    finally:
        if not opt.keep_temp:
            for x in ((ref_wav, enh_wav) if own_ref else (enh_wav,)):
                try:
                    os.remove(x)
                except OSError:
                    pass
    for k in ("peak", "peak_in"):
        rep.pop(k, None)
    return rep
