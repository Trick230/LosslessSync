"""Prototype (not part of the pipeline yet): make a synced TV dub sound closer to the
reference without changing its voices' timbre, over an excerpt, for listening.

usage: lls py tools/enhance_proto.py REF SYNCED OUT_DIR [START_S] [DUR_S] [PITCH]
SYNCED is the dub already synced to REF (same timeline, e.g. --keep-engine stems);
PITCH is the ref -> dub pitch ratio (e.g. 42719/40969 for a PAL dub with its pitch kept).
Both excerpts are separated (vocals / rest). Writes to OUT_DIR:
  stems.flac        the synced dub as is
  matched.flac      dub EQ'd by the inverse of the TV chain, measured on the shared content
                    (dub rest vs reference rest), weighted by how consistent it is
  matched_hf.flac   + the reference's music/effects above the dub's cut-off (to refine)
  matched_air.flac, matched_hf_air.flac   + the dub vocals' own top octave patched above
                    their cut-off, as much air as the reference vocals have (user: best)
  matched_bwe_air   + the same extension on the dub's music/effects (highs from the dub only)
  matched_hfmix_air + highs at a level that follows the dub: the reference's real highs
                    supply what they have, the dub's patched octave the rest
  matched_air_exps, matched_air_expt (and matched_hfmix_air_*)   + the TV compression
                    undone on the dub's music/effects: static slope / following the reference
  remix*.flac       dub vocals over the reference's music (rejected as a global solution)
  ref_inst.flac, dub_vocals.flac   the parts
Also logs the TV compression (400 ms level slope, dub rest vs reference rest).
"""
import os
import subprocess
import sys
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import istft, stft

from losslesssync.audio import media
from losslesssync.audio.wavio import WavWriter, read_info
from losslesssync.stretch import stems
from losslesssync.sync.pipeline import Options

FF = media.tool("ffmpeg")
SR = 48000


NFFT, HOP = 4096, 1024


def _spec(x):
    return stft(x.T, SR, nperseg=NFFT, noverlap=NFFT - HOP)[2]      # (ch, bins, frames)


def _back(Z, n):
    return istft(Z, SR, nperseg=NFFT, noverlap=NFFT - HOP)[1].T[:n].astype(np.float32)


def _bands():
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    edges = 40 * 2 ** (np.arange(0, 40) / 3)
    edges = edges[edges < SR / 2]
    idx = np.searchsorted(f, edges)
    idx = np.unique(np.concatenate([[0], idx]))
    centers = np.array([f[a:b].mean() if b > a else f[a] for a, b in
                        zip(idx, list(idx[1:]) + [len(f)])])
    return f, idx, np.maximum(centers, 1.0)


def _band_db(Z, idx, smooth=5):
    e = (np.abs(Z) ** 2).mean(axis=0)                                  # (bins, frames)
    b = np.add.reduceat(e, idx, axis=0)
    b = uniform_filter1d(b, smooth, axis=1)
    return 10 * np.log10(b + 1e-14)


def _to_bins(g_band, f, centers):
    lf, lc = np.log(np.maximum(f, 1.0)), np.log(centers)
    return np.stack([np.interp(lf, lc, g_band[:, t]) for t in range(g_band.shape[1])], axis=1)


def fill_holes(ref_inst, rv, amb, max_boost_db=6.0):
    """Boost the reference music only where its English vocals were and the music sits
    below its usual level against the dub's music (the guide); the rest of the deficit is
    filled with the dub's music there. Never cuts."""
    n = len(ref_inst)
    f, idx, centers = _bands()
    Zr, Zv, Za = _spec(ref_inst), _spec(rv), _spec(amb)
    Er, Ev, Ea = _band_db(Zr, idx), _band_db(Zv, idx), _band_db(Za, idx)
    ok = (Er > -75) & (Ea > -75)
    L = np.array([np.median((Er - Ea)[b][ok[b]]) if ok[b].sum() > 50 else 0.0
                  for b in range(len(idx))])
    deficit = (L[:, None] - (Er - Ea)) * ok
    hole = Ev > Er - 10                     # English vocals were there, comparable or louder
    deficit = np.where(hole, np.clip(deficit, 0, 24), 0.0)
    deficit = uniform_filter1d(deficit, 9, axis=1)
    boost = np.minimum(deficit, max_boost_db)
    rest = deficit - boost                  # still missing after the boost (dB)
    # amb amplitude so that boosted ref + amb reaches the expected level (uncorrelated sum)
    exp_lin = 10 ** ((Er + deficit) / 10)
    got_lin = 10 ** ((Er + boost) / 10)
    a = np.sqrt(np.maximum(exp_lin - got_lin, 0) / 10 ** (Ea / 10)) * (rest > 0.5)
    a = np.minimum(a, 10 ** (-6 / 20))      # never more than -6 dB of the dub's music
    gb = _to_bins(10 ** (boost / 20), f, centers)
    ga = _to_bins(a, f, centers)
    out = _back(Zr * gb[None] + Za * ga[None], n)
    print(f"holes: {hole.mean() * 100:.0f}% of band-frames; boosted {(boost > 0.5).mean() * 100:.1f}%"
          f" (mean {boost[boost > 0.5].mean() if (boost > 0.5).any() else 0:.1f} dB);"
          f" dub music added {(a > 0.01).mean() * 100:.1f}%")
    return out


def match_chain(d, amb, ref_inst, max_db=9.0):
    """EQ the whole dub by the inverse of the TV chain, measured on the shared content
    (the dub's music/effects vs the reference's): per 1/3 octave, the median level ratio
    over frames where both are active, weighted by how consistent it is (IQR) and left
    alone where the dub has no content (below the TV's cut-off)."""
    n = len(d)
    f, idx, centers = _bands()
    Za, Zr = _spec(amb), _spec(ref_inst)
    Ea, Er = _band_db(Za, idx, 9), _band_db(Zr, idx, 9)
    del Za, Zr
    g = np.zeros(len(idx))
    w = np.zeros(len(idx))
    top_a = Ea.max(axis=0)
    for b in range(len(idx)):
        act = (Er[b] > -70) & (Ea[b] > -70) & (Er[b] > Er.max(axis=0) - 45) \
            & (Ea[b] > top_a - 45)
        if act.sum() < 200:
            continue
        r = Er[b][act] - Ea[b][act]                 # dB the dub lacks against the reference
        med, iqr = float(np.median(r)), float(np.subtract(*np.percentile(r, [75, 25])))
        conf = float(np.clip(1 - (iqr - 3) / 9, 0, 1)) * min(1.0, act.sum() / 1000)
        if med > 20:                                # nothing there to lift: the TV's cut-off
            conf = 0.0
        g[b], w[b] = med, conf
    # loudness stays: power-weighted mean over the shared content's spectrum = 0 dB
    pw = np.mean(10 ** (Ea / 10), axis=1)
    ok = w > 0
    g -= np.sum((pw * g)[ok]) / np.sum(pw[ok]) if ok.any() else 0.0
    corr = np.clip(g * w, -max_db, max_db)
    corr = np.convolve(np.pad(corr, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    print("chain match (dB, confidence): " + " ".join(
        f"{c:.0f}:{x:+.1f}/{q:.1f}" for c, x, q in zip(centers, corr, w) if 40 <= c <= 20000))
    gb = np.interp(np.log(np.maximum(f, 1.0)), np.log(centers), 10 ** (corr / 20))
    return _back(_spec(d) * gb[None, :, None], n)


def complete_highs(m, d, ref_inst):
    """Above the dub's cut-off (first 1/3 octave band from 6 kHz up where the dub lacks
    more than 20 dB against the reference's music/effects), add the reference's
    music/effects only as far as the dub is missing it there (band-frame energy)."""
    n = len(m)
    f, idx, centers = _bands()
    Zm, Zr = _spec(m), _spec(ref_inst)
    Ed, Er = _band_db(Zm, idx, 5), _band_db(Zr, idx, 5)
    act = Er > -70
    lack = np.array([np.median((Er - Ed)[b][act[b]]) if act[b].sum() > 200 else 0.0
                     for b in range(len(idx))])
    cand = [b for b in range(len(idx)) if centers[b] >= 6000 and lack[b] > 20]
    if not cand:
        print("highs: no cut-off found")
        return m
    b0 = cand[0]
    fc = centers[b0 - 1]
    print(f"highs: dub cut-off ~{fc:.0f} Hz; lack per band above: " + " ".join(
        f"{centers[b]:.0f}:{lack[b]:.0f}" for b in range(b0 - 2, len(idx))))
    a = np.sqrt(np.maximum(0, 1 - 10 ** ((Ed - Er) / 10)))        # (bands, frames)
    a[:b0 - 1] = 0
    a[b0 - 1] *= 0.5                                                # half in the edge band
    a = uniform_filter1d(a, 5, axis=1)
    ga = _to_bins(a, f, centers)
    ga[f < centers[b0 - 2]] = 0
    out = _back(Zm + Zr * ga[None], n)
    print(f"highs: added in {(a[b0:] > 0.5).mean() * 100:.0f}% of band-frames above the cut-off")
    return out


def measure_dynamics(amb, ref_inst, label="dynamics"):
    """TV compression: 400 ms levels of the dub's music/effects against the reference's."""
    fr = int(0.4 * SR)
    ea, er = db_frames(amb, fr), db_frames(ref_inst, fr)
    ok = (ea > -60) & (er > -60)
    x, y = er[ok], ea[ok]
    slope, icpt = np.polyfit(x, y, 1)
    def rng(v):
        return float(np.percentile(v, 95) - np.percentile(v, 10))
    print(f"{label}: {ok.sum()} frames; level range (p95-p10) ref {rng(x):.1f} dB, dub {rng(y):.1f}"
          f" dB; slope dub/ref {slope:.2f} (1 = same dynamics, <1 = TV compressed);"
          f" residual sd {np.std(y - (slope * x + icpt)):.1f} dB")
    return float(slope)


def _bwe_parts(dv, rv, by_ref=False):
    """Shared by the bandwidth extensions: the dub part's spectrum patched upwards from
    its own top octave (G, band levels Eg) and the band levels it should reach (tgt =
    its source octave + how much air the reference part has over the same octave)."""
    f, idx, centers = _bands()
    Zd, Zv = _spec(dv), _spec(rv)
    Ed, Ev = _band_db(Zd, idx, 3), _band_db(Zv, idx, 3)
    sd = 10 * np.log10(np.mean(10 ** (Ed / 10), axis=1) + 1e-14)
    ref_lvl = sd[(centers > 2000) & (centers < 5000)].mean()
    top = [b for b in range(len(idx)) if centers[b] > 4000 and sd[b] > ref_lvl - 30]
    bc = max(top) + 1                                  # first band past the cut-off
    if by_ref:
        # music/effects keep some content past the TV's cut-off (within 30 dB of their
        # mids): take the first band from 6 kHz up where they lack > 20 dB vs the reference
        act = Ev > -70
        lack = [np.median((Ev - Ed)[b][act[b]]) if act[b].sum() > 200 else 0.0
                for b in range(len(idx))]
        cand = [b for b in range(len(idx)) if centers[b] >= 6000 and lack[b] > 20]
        if cand:
            bc = min(bc, cand[0])
    kc = idx[bc] if bc < len(idx) else len(f)
    fc = f[kc] if kc < len(f) else SR / 2
    src = (centers >= fc / 2) & (centers < fc)        # source octave (bands)
    def src_db(E):
        return 10 * np.log10(np.sum(10 ** (E[src] / 10), axis=0) + 1e-14)
    s_d, s_v = src_db(Ed), src_db(Ev)
    voiced = s_v > np.percentile(s_v, 60)
    R = np.array([np.median(Ev[b][voiced] - s_v[voiced]) for b in range(len(idx))])
    # generated spectrum: target bin k takes source bin in [kc/2, kc), patched upwards
    half = kc // 2
    k = np.arange(len(f))
    srcbin = np.where(k >= kc, half + (k - kc) % max(1, kc - half), k)
    G = Zd[:, srcbin, :].copy()
    G[:, :kc, :] = 0
    Eg = _band_db(G, idx, 3)
    tgt = s_d[None, :] + R[:, None]                    # band level the air should have
    return SimpleNamespace(f=f, idx=idx, centers=centers, G=G, Eg=Eg, tgt=tgt, R=R,
                           bc=bc, kc=kc, fc=fc)


def _bwe_bins(p, gain):
    """Band gains (bands, frames) -> bin gains above the cut-off, soft edge into it."""
    gb = _to_bins(gain, p.f, p.centers)
    gb[:p.kc] = 0
    ramp = (p.f >= p.fc) & (p.f < p.fc * 1.12)
    gb[ramp] *= ((p.f[ramp] - p.fc) / (p.fc * 0.12))[:, None]
    return gb


def voice_bwe(dv, rv, label="voice", by_ref=False):
    """Bandwidth extension of a dub part: above its cut-off, copy-up patches of its own
    top octave below it, scaled per band and frame by how much air the reference's part
    has above that frequency against the same source octave."""
    p = _bwe_parts(dv, rv, by_ref)
    above = np.arange(len(p.idx))[:, None] >= p.bc
    gain = np.where(above, 10 ** ((p.tgt - p.Eg) / 20), 0.0)
    gain = np.minimum(gain, 10 ** (24 / 20))
    gain = uniform_filter1d(gain, 3, axis=1)
    print(f"{label} BWE: cut-off ~{p.fc:.0f} Hz; air from the reference (dB vs "
          f"{p.fc / 2:.0f}-{p.fc:.0f} Hz): " + " ".join(f"{p.centers[b]:.0f}:{p.R[b]:+.0f}"
                                                      for b in range(p.bc, len(p.idx))))
    return _back(p.G * _bwe_bins(p, gain)[None], len(dv))


def rest_highs_blend(amb, ref_inst, max_boost_db=6.0, smooth=9):
    """Highs of the dub's music/effects above its cut-off at a level that follows the
    dub itself (its own top octave + the reference's air): the reference's real highs
    take as much of that level as they have (boosted up to max_boost_db), the dub's own
    patched-up octave fills the rest. Steady: the level never depends on whether the
    reference has content there, only who supplies it."""
    p = _bwe_parts(amb, ref_inst, by_ref=True)
    Zr = _spec(ref_inst)
    Er = _band_db(Zr, p.idx, 3)
    above = np.arange(len(p.idx))[:, None] >= p.bc
    t_lin = 10 ** (p.tgt / 10)
    a_r = np.minimum(10 ** (max_boost_db / 20), np.sqrt(t_lin / 10 ** (Er / 10)))
    rem = np.maximum(t_lin - a_r ** 2 * 10 ** (Er / 10), 0)
    a_g = np.minimum(np.sqrt(rem / 10 ** (p.Eg / 10)), 10 ** (24 / 20))
    a_r = uniform_filter1d(np.where(above, a_r, 0.0), smooth, axis=1)
    a_g = uniform_filter1d(np.where(above, a_g, 0.0), smooth, axis=1)
    sh_r = (a_r ** 2 * 10 ** (Er / 10))[p.bc:].sum()
    sh_g = (a_g ** 2 * 10 ** (p.Eg / 10))[p.bc:].sum()
    print(f"rest highs: cut-off ~{p.fc:.0f} Hz; air (dB vs source octave): " + " ".join(
        f"{p.centers[b]:.0f}:{p.R[b]:+.0f}" for b in range(p.bc, len(p.idx)))
        + f"; energy from the reference {sh_r / (sh_r + sh_g + 1e-30) * 100:.0f}%,"
        f" from the dub's own octave {sh_g / (sh_r + sh_g + 1e-30) * 100:.0f}%")
    return _back(Zr * _bwe_bins(p, a_r)[None] + p.G * _bwe_bins(p, a_g)[None], len(amb))


def _level_gain(g_db_frames, fr, n):
    """Per-frame gain (dB, frame centres) -> per-sample linear gain."""
    t = (np.arange(len(g_db_frames)) + 0.5) * fr
    return (10 ** (np.interp(np.arange(n), t, g_db_frames) / 20)).astype(np.float32)[:, None]


def expand_static(amb, slope, max_cut_db=8.0):
    """Undo the TV compression on the dub's music/effects with the measured slope: the
    level under its loud parts (p90) drops by (1/slope - 1) dB per dB, peaks untouched."""
    fr = SR // 20
    la = uniform_filter1d(db_frames(amb, fr), 8)                  # 400 ms level
    act = la > -60
    pivot = float(np.percentile(la[act], 90))
    g = np.clip((1 / slope - 1) * (la - pivot), -max_cut_db, 0.0)
    g = uniform_filter1d(g, 10)                                   # 500 ms, no pumping
    print(f"expand static: slope {slope:.2f} -> x{1 / slope:.2f} under p90 {pivot:.1f} dB;"
          f" gain mean {g[act].mean():+.1f} dB, p5 {np.percentile(g[act], 5):+.1f} dB")
    return amb * _level_gain(g, fr, len(amb))


def expand_track(amb, ref_inst, max_db=6.0):
    """Follow the reference's music/effects level over time: the dub's rest gets the
    smoothed level difference to the reference's rest (minus its median), +-max_db,
    only where both are active."""
    fr = SR // 20
    la = uniform_filter1d(db_frames(amb, fr), 8)
    lr = uniform_filter1d(db_frames(ref_inst, fr), 8)
    act = (la > -60) & (lr > -60)
    d = lr - la
    g = np.where(act, np.clip(d - np.median(d[act]), -max_db, max_db), 0.0)
    g = uniform_filter1d(g, 20)                                   # 1 s
    print(f"expand track: gain sd {g[act].std():.1f} dB, p5 {np.percentile(g[act], 5):+.1f},"
          f" p95 {np.percentile(g[act], 95):+.1f} dB")
    return amb * _level_gain(g, fr, len(amb))


def match_eq(dv, rv, max_db=6.0):
    """Static EQ: the dub vocals' long-term spectrum towards the English vocals' (voiced
    frames, 1/3 octave, 80 Hz - 16 kHz, +-max_db)."""
    n = len(dv)
    f, idx, centers = _bands()
    Zd, Zv = _spec(dv), _spec(rv)
    Ed, Ev = _band_db(Zd, idx, 1), _band_db(Zv, idx, 1)
    td, tv = Ed.max(axis=0), Ev.max(axis=0)
    vd = td > np.percentile(td, 50)
    vv = tv > np.percentile(tv, 50)
    sd = 10 * np.log10(np.mean(10 ** (Ed[:, vd] / 10), axis=1))
    sv = 10 * np.log10(np.mean(10 ** (Ev[:, vv] / 10), axis=1))
    g = (sv - sv.mean()) - (sd - sd.mean())
    g = np.where((centers >= 80) & (centers <= 16000), np.clip(g, -max_db, max_db), 0.0)
    g = np.convolve(np.pad(g, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    # keep the voice's loudness: power-weighted mean gain over its own spectrum = 0 dB
    pw = 10 ** (sd / 10)
    g -= 10 * np.log10(np.sum(pw * 10 ** (g / 10)) / np.sum(pw))
    print("vocal EQ (dB): " + " ".join(f"{c:.0f}:{x:+.1f}" for c, x in zip(centers, g)
                                       if 60 <= c <= 17000))
    gb = np.interp(np.log(np.maximum(f, 1.0)), np.log(centers), 10 ** (g / 20))
    return _back(Zd * gb[None, :, None], n)


def extract(src, start, dur, out):
    subprocess.run([FF, "-v", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", src,
                    "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", out], check=True)
    return np.array(read_info(out).memmap())


def save(x, path):
    wav = path[:-5] + ".wav"
    w = WavWriter(wav, len(x), 2, SR, 3)
    w.write(x)
    w.close()
    subprocess.run([FF, "-v", "error", "-y", "-i", wav, "-c:a", "flac",
                    "-sample_fmt", "s16", path], check=True)
    os.remove(wav)


def db_frames(x, n):
    m = len(x) // n
    e = (x[:m * n].astype(np.float64) ** 2).mean(axis=1).reshape(m, n).mean(axis=1)
    return 10 * np.log10(e + 1e-12)


def main():
    ref, synced, out = sys.argv[1:4]
    start = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    dur = float(sys.argv[5]) if len(sys.argv) > 5 else 180.0
    pitch = float(Fraction(sys.argv[6])) if len(sys.argv) > 6 else 1.0   # ref -> dub pitch ratio
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    r = extract(ref, start, dur, os.path.join(tmp, "ref.wav"))
    if pitch != 1.0:
        media.pitch_shift_wav(os.path.join(tmp, "ref.wav"), os.path.join(tmp, "ref_p.wav"), pitch)
        r = np.array(read_info(os.path.join(tmp, "ref_p.wav")).memmap())[:len(r)]
        print(f"reference pitch x{pitch:.6f}")
    d = extract(synced, start, dur, os.path.join(tmp, "dub.wav"))
    n = min(len(r), len(d))
    r, d = r[:n], d[:n]
    o = Options()
    opt = SimpleNamespace(ext_python=os.environ.get("LOSSLESSSYNC_EXT_PYTHON") or sys.executable,
                          sep_model=o.sep_model, sep_model_dir=o.sep_model_dir, keep_temp=False)
    rv, dv = stems.separate_spans([r, d], SR, 3, tmp, opt, "remix")
    ref_inst = r - rv
    # level: median dB difference of the vocals over 100 ms frames where both speak
    fr = SR // 10
    er, ed = db_frames(rv, fr), db_frames(dv, fr)
    both = (er > max(-50, np.percentile(er, 50))) & (ed > max(-50, np.percentile(ed, 50)))
    diff = er[both] - ed[both]
    g_db = float(np.clip(np.median(diff), -6, 6)) if both.sum() > 20 else 0.0
    print(f"vocals level ref vs dub: median {np.median(diff):+.1f} dB over {both.sum()} frames"
          f" (IQR {np.percentile(diff, 75) - np.percentile(diff, 25):.1f} dB); gain {g_db:+.1f} dB")
    blk = 200   # 20 s blocks
    for i in range(0, len(er), blk):
        b = both[i:i + blk]
        if b.sum() > 10:
            print(f"  {start + i / 10:6.0f}-{start + (i + blk) / 10:.0f} s: "
                  f"{np.median(er[i:i + blk][b] - ed[i:i + blk][b]):+.1f} dB")
    g = 10 ** (g_db / 20)
    amb = d - dv          # the dub's own music/effects/room
    filled = fill_holes(ref_inst, rv, amb)
    dv_eq = match_eq(dv, rv)
    for name, inst, voc in (("remix", ref_inst, dv), ("remix_fill", filled, dv),
                            ("remix_eq", ref_inst, dv_eq), ("remix_fill_eq", filled, dv_eq)):
        mix = inst + g * voc
        peak = float(np.abs(mix).max())
        if peak > 0.999:
            mix *= 0.999 / peak
            print(f"{name}: peak {peak:.3f}, scaled down")
        save(mix, os.path.join(out, name + ".flac"))
    m = match_chain(d, amb, ref_inst)
    peak = float(np.abs(m).max())
    if peak > 0.999:
        m *= 0.999 / peak
        print(f"matched: peak {peak:.3f}, scaled down")
    save(m, os.path.join(out, "matched.flac"))
    hf = complete_highs(m, d, ref_inst)
    peak = float(np.abs(hf).max())
    if peak > 0.999:
        hf *= 0.999 / peak
        print(f"matched_hf: peak {peak:.3f}, scaled down")
    save(hf, os.path.join(out, "matched_hf.flac"))
    air = voice_bwe(dv, rv)
    for name, base in (("matched_air", m), ("matched_hf_air", hf)):
        x = base + air
        peak = float(np.abs(x).max())
        if peak > 0.999:
            x *= 0.999 / peak
            print(f"{name}: peak {peak:.3f}, scaled down")
        save(x, os.path.join(out, name + ".flac"))

    def save_peak(x, name):
        peak = float(np.abs(x).max())
        if peak > 0.999:
            x = x * (0.999 / peak)
            print(f"{name}: peak {peak:.3f}, scaled down")
        save(x, os.path.join(out, name + ".flac"))

    # refined highs: level follows the dub, the reference only supplies what it has
    save_peak(m + voice_bwe(amb, ref_inst, "rest", by_ref=True) + air, "matched_bwe_air")
    hfmix = rest_highs_blend(amb, ref_inst)
    save_peak(m + hfmix + air, "matched_hfmix_air")
    # TV compression undone on the dub's music/effects (voices untouched)
    slope = measure_dynamics(amb, ref_inst)
    for name, amb_x in (("exps", expand_static(amb, slope)),
                        ("expt", expand_track(amb, ref_inst))):
        measure_dynamics(amb_x, ref_inst, f"after {name}")
        m_x = match_chain(dv + amb_x, amb, ref_inst)
        save_peak(m_x + air, f"matched_air_{name}")
        save_peak(m_x + hfmix + air, f"matched_hfmix_air_{name}")
    save(d, os.path.join(out, "stems.flac"))
    save(ref_inst, os.path.join(out, "ref_inst.flac"))
    save(dv, os.path.join(out, "dub_vocals.flac"))
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    print("written:", out)


if __name__ == "__main__":
    main()
