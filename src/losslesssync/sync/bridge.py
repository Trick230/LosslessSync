"""A dub line cut by an edit: the TV version shortened a scene, so a line that starts before
the cut runs on into the next matched piece. Without help the part of the line between the
two pieces is dropped (and its tail stays over the start of the next piece). Here the whole
line is kept: placed uncut after the first piece, over the fill, and its tail removed from
the start of the second."""
from __future__ import annotations

import numpy as np

from ..audio.render import _fade
from ..audio.wavio import read_info

MIN_UNUSED_S = 0.3          # dub between the pieces worth saving
MAX_UNUSED_S = 5.0          # more is an insertion, not a shortened scene
MAX_TAIL_S = 3.0            # the line may run this far into the second piece
LEAD_S = 1.0                # separated before the first piece's end
FRAME_S = 0.02
FLOOR_DB = -45.0            # voiced: above this and above (span peak - REL_DB)
REL_DB = 30.0
REF_REL_DB = 20.0           # the reference's voice counts above (the dub line's peak - this)
PAUSE_S = 0.25              # shorter pauses do not split a run
TAIL_SILENCE_S = 0.3        # the line ends at this much silence
END_FADE_S = 0.1
EDGE_S = 0.03               # the line's edges at the voiced mask
Q_FADE_MS = 100.0           # the second piece fades in over this much (fill into dub)


def candidates(pieces: list[dict], n_out: int, sr: int, fade_ms: float) -> list[dict]:
    """Gaps between consecutive pieces where the source has 0.3 to 5 s the pieces do not use
    and less than the gap (the scene was shortened). Frames: out, and inter (= out - offset)."""
    ps = sorted(pieces, key=lambda p: p["start"])
    fade = 2 * fade_ms * 1e-3
    out = []
    for p, q in zip(ps, ps[1:]):
        if "src" in p or "src" in q or "fade_out_ms" in p or "fade_in_ms" in q:
            continue
        gap = q["start"] - p["end"]
        unused = (q["start"] - q["offset"]) - (p["end"] - p["offset"])
        if gap <= 0 or not MIN_UNUSED_S <= unused <= MAX_UNUSED_S or unused >= gap - fade:
            continue
        pe, qs = int(round(p["end"] * sr)), int(round(q["start"] * sr))
        if qs > n_out:
            continue
        out.append({"ref_s": p["end"], "unused_s": unused,
                    "p_end_out": pe, "q_start_out": qs,
                    "q_len": int(round(q["end"] * sr)) - qs,
                    "p_end_inter": pe - int(round(p["offset"] * sr)),
                    "q_start_inter": qs - int(round(q["offset"] * sr))})
    return out


def rms_db(x: np.ndarray, sr: int) -> np.ndarray:
    """20 ms RMS (dBFS) of the mono mix of x (frames, channels)."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    h = max(1, int(round(FRAME_S * sr)))
    n = len(mono) // h
    e = np.sqrt((mono[:n * h].astype(np.float64).reshape(n, h) ** 2).mean(axis=1))
    return 20 * np.log10(np.maximum(e, 1e-9))


def voiced_runs(x: np.ndarray, sr: int, thr_db: float | None = None) -> list[tuple[float, float]]:
    """(start, end) s of the voiced stretches of x (frames, channels): 20 ms RMS of the mono
    mix above thr_db (default max(-45 dBFS, peak - 30 dB)), pauses under 250 ms bridged."""
    db = rms_db(x, sr)
    if not len(db):
        return []
    h = max(1, int(round(FRAME_S * sr)))
    idx = np.flatnonzero(db > (max(FLOOR_DB, db.max() - REL_DB) if thr_db is None else thr_db))
    runs: list[tuple[float, float]] = []
    if not len(idx):
        return runs
    a = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if (i - prev - 1) * FRAME_S >= PAUSE_S:
            runs.append((a * h / sr, (prev + 1) * h / sr))
            a = i
        prev = i
    runs.append((a * h / sr, (prev + 1) * h / sr))
    return runs


def decide(c: dict, dub: np.ndarray, ref: np.ndarray, sr: int, fade_ms: float,
           gain: float = 1.0) -> tuple[dict | None, str, bool]:
    """(accepted {'tail' frames, 'tail_s'} | None, reason when skipped, had voice in the unused
    span). dub: the dub's separated vocals from inter frame c['dub_a0'] (MAX_TAIL_S + the
    silence to confirm past the second piece's start); ref: the reference's separated vocals
    from the second piece's start. gain: the loudness gain the line is played with."""
    runs = voiced_runs(dub, sr)
    u0 = (c["p_end_inter"] - c["dub_a0"]) / sr
    u1 = (c["q_start_inter"] - c["dub_a0"]) / sr
    voiced = sum(max(0.0, min(b, u1) - max(a, u0)) for a, b in runs)
    if voiced < MIN_UNUSED_S:
        return None, "", False
    # one line from the first piece's end through the cut: every voiced run over the unused
    # span chains to the next, and the chain starts by u0 (a line starting inside the cut,
    # even after another one's tail, belongs to the next part: a J-cut)
    over = [r for r in runs if r[1] > u0 and r[0] < u1]
    if over[0][0] > u0 + PAUSE_S or any(b[0] - a[1] >= TAIL_SILENCE_S
                                        for a, b in zip(over, over[1:])):
        return None, "the voice starts inside the cut (it belongs to the next part)", True
    tail_s = 0.0
    cur = next((r for r in runs if r[0] <= u1 < r[1]), None)
    if cur is not None:
        end = cur[1]
        for a, b in runs:
            if a > cur[0] and a - end < TAIL_SILENCE_S:
                end = max(end, b)
        tail_s = end - u1
        if tail_s > MAX_TAIL_S or end + TAIL_SILENCE_S > len(dub) / sr:
            return None, f"the voice runs on for more than {MAX_TAIL_S:.0f} s past the cut", True
    tail = int(np.ceil(tail_s * sr))
    F = max(1, int(round(fade_ms * 1e-3 * sr)))
    room = c["q_start_out"] - F - c["p_end_out"]
    need = c["q_start_inter"] + tail - c["p_end_inter"]
    if need > room:
        return None, f"the line ({need / sr:.1f} s) does not fit the gap ({room / sr:.1f} s)", True
    if c["q_len"] < tail + int(round(END_FADE_S * sr)) + F:
        return None, "the next part is too short to clean the line's tail", True
    if c["p_end_inter"] - F < c["dub_a0"]:
        return None, "too close to the start of the file", True
    if tail:
        # the ref's voice is compared with the dub's line (levels match after loudness matching)
        lo = min(a for a, b in runs if b > u0 and a < u1 + tail_s)
        db = rms_db(dub, sr)
        peak = float(db[int(lo / FRAME_S):int((u1 + tail_s) / FRAME_S) + 1].max())
        peak += 20 * float(np.log10(gain))
        win = ref[:int((tail_s + TAIL_SILENCE_S) * sr)]
        if voiced_runs(win, sr, max(FLOOR_DB, peak - REF_REL_DB)):
            return None, "the reference has speech where the line's tail would be removed", True
    return {"tail": tail, "tail_s": tail_s}, "", True


def spans(pieces, n_out, info, fill_wav, opt):
    """The candidates and the chunks to separate (silence, dub, silence, the reference's tail,
    per candidate; copies: take them before
    the fill's own vocals are removed). Nothing unless --fill me, mono or stereo."""
    cands = candidates(pieces, n_out, info.sr, opt.fade_ms)
    if not cands or opt.fill != "me" or info.channels > 2:
        return [], []
    sr = info.sr
    inter = info.memmap()
    fill = read_info(fill_wav).memmap()
    chunks = []
    for c in cands:
        c["dub_a0"] = max(0, c["p_end_inter"] - int(LEAD_S * sr))
        b = min(info.frames, c["q_start_inter"] + int((MAX_TAIL_S + TAIL_SILENCE_S) * sr))
        r1 = min(n_out, c["q_start_out"] + int((MAX_TAIL_S + TAIL_SILENCE_S) * sr))
        pad = np.zeros((sr, info.channels), np.float32)       # no context bleeds across chunks
        chunks += [pad, np.array(inter[c["dub_a0"]:b]), pad, np.array(fill[c["q_start_out"]:r1])]
    return cands, chunks


def prepare(cands, vocs, info, inter_wav, opt, gain: float = 1.0,
            vocals_wav: str | None = None):
    """Decides on each candidate from the separated chunks (vocs, as spans gave them) and
    removes the accepted tails from inter_wav (in place). gain: the loudness gain. Returns
    (plan for add_lines, [(ref_s, reason)] skipped). vocals_wav: the dub's vocals alone on the
    same timeline, which get the same tails removed."""
    sr = info.sr
    plan: list[dict] = []
    skips: list[tuple] = []
    F = max(1, int(round(opt.fade_ms * 1e-3 * sr)))
    R = max(1, int(round(END_FADE_S * sr)))
    for i, c in enumerate(cands):
        dub, ref = vocs[4 * i + 1], vocs[4 * i + 3]
        got, why, had = decide(c, dub, ref, sr, opt.fade_ms, gain)
        if got:
            c = {**c, **got, "dub_voc": dub}
            line = (c["p_end_inter"] - F, c["q_start_inter"] + c["tail"])
            clean = ((c["q_start_inter"] - F, c["q_start_inter"] + c["tail"] + R) if c["tail"]
                     else (0, 0))
            if any(line[0] < o["clean"][1] and o["clean"][0] < line[1]
                   or o["line"][0] < clean[1] and clean[0] < o["line"][1] for o in plan):
                skips.append((c["ref_s"], "its source overlaps another kept line's"))
                continue
            plan.append({**c, "line": line, "clean": clean})
        elif had:
            skips.append((c["ref_s"], why))
    if plan:
        xs = [np.memmap(inter_wav, dtype="<f4", mode="r+", offset=info.offset,
                        shape=(info.frames, info.channels))]
        if vocals_wav:
            vi = read_info(vocals_wav)
            xs.append(np.memmap(vocals_wav, dtype="<f4", mode="r+", offset=vi.offset,
                                shape=(vi.frames, vi.channels)))
        for c in plan:
            if not c["tail"]:
                continue
            lo = max(c["dub_a0"], c["p_end_inter"], c["q_start_inter"] - F)
            hi = min(c["q_start_inter"] + c["tail"] + R, c["dub_a0"] + len(c["dub_voc"]),
                     info.frames)
            env = np.ones((hi - lo, 1), np.float32)
            m = min(R, hi - lo)
            env[-m:] = _fade(m, False)
            for x in xs:
                h = min(hi, len(x))
                x[lo:h] -= (c["dub_voc"][lo - c["dub_a0"]:hi - c["dub_a0"]] * env)[:h - lo]
        for x in xs:
            x.flush()
        del x, xs
    return plan, skips


def soften(pieces: list[dict], plan: list[dict], sr: int) -> list[dict]:
    """pieces with each bridged second piece fading in faster: the fill and the dub carry the
    same music there, so a long cross-fade would sound doubled."""
    starts = {c["q_start_out"] for c in plan}
    return [{**p, "fade_in_ms": Q_FADE_MS} if "src" not in p
            and int(round(p["start"] * sr)) in starts else p for p in pieces]


def line_envelope(voc: np.ndarray, sr: int, s: int, e: int, fade: int) -> np.ndarray:
    """(e - s, 1) gain for the line voc[s:e]: 1 where the vocals are voiced (the stem also
    leaks some of the music, which would play twice), 0 elsewhere, 30 ms raised-cosine edges;
    rising over fade frames at the start and over END_FADE_S at the end."""
    n = e - s
    env = np.zeros((n, 1), np.float32)
    edge = max(1, int(round(EDGE_S * sr)))
    for a, b in voiced_runs(voc, sr):
        a, b = max(int(a * sr) - s, 0), min(int(b * sr) - s, n)
        if b <= a:
            continue
        w = np.ones((b - a, 1), np.float32)
        k = min(edge, (b - a) // 2)
        if k:
            w[:k] = _fade(k, True)
            w[-k:] = _fade(k, False)
        env[a:b] = np.maximum(env[a:b], w)
    k = min(fade, n)
    env[:k] *= _fade(k, True)
    m = min(max(1, int(round(END_FADE_S * sr))), n)
    env[-m:] *= _fade(m, False)
    return env


def add_lines(out_wav: str, plan: list[dict], gain: float, sr: int, fade_ms: float):
    """Adds each accepted line's dub vocals into the rendered track after its first piece,
    rising over the piece's fade-out (the voice keeps its level across the seam)."""
    if not plan:
        return
    info = read_info(out_wav)
    x = np.memmap(out_wav, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    F = max(1, int(round(fade_ms * 1e-3 * sr)))
    for c in plan:
        s, e = c["p_end_inter"] - F - c["dub_a0"], c["q_start_inter"] + c["tail"] - c["dub_a0"]
        seg = c["dub_voc"][s:e] * np.float32(gain)
        n = len(seg)
        env = line_envelope(c["dub_voc"], sr, s, e, F)
        o = c["p_end_out"] - F
        x[o:o + n] += seg * env
    x.flush()
    del x
