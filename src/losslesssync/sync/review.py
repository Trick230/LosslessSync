"""What to listen to in a synced episode: runs of windows out of place, stretches that could not
be measured (searched again over seconds, not verify's +-0.1 s) and missing source audio."""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft

from .segments import ANA_SR, fine_measure, pmap
from .speed import _hann32, _out_of_band, gcc_phat

OFF_MS = 15.0          # a window beyond this is out of place. Dubs themselves wander: stretches of real
#                        ones play up to 12 ms away from the rest, and the ones cut badly 17 ms or more.
#                        Nobody hears it before ~45 ms (ITU-R BT.1359):
HEARD_MS = 45.0        # up to this it is only told, not listed to listen to
AGREE_MS = 10.0        # two windows this close say the same; one alone this far out is mostly chance
BRIEF_S = 0.25         # a cut, or sound missing or foreign, shorter than this is not noticed (unless many)
EDGE_S = 10.0          # a cut this short at the end, or at the start with no recording before it: a TV
EDGE_SRC_S = 1.0       # recording opens and closes its own way
MANY = 4               # from this many of one fault on, they share a line
THROUGH_S = 15.0       # a hole closed by the dub's own sound (gaps.play_through) is worth telling
THROUGH_STEP_S = 3.0   # from this long, or from this when its two sides are out of step
DROPOUT_S = 0.1        # a dropout this long is worth a listen ...
DROPOUTS_S = 0.5       # ... and so are shorter ones that add up to this
NEAR_MS = 3.0          # how close to its place the searches count a peak as in place
WIDE_LAG_S = 10.0      # how far the second search looks
WIDE_AGREE_S = 0.005   # its measurements must agree this closely
WIDE_PHAT = 9.0        # its peak-to-noise: many more lags than verify, higher chance peaks
UNMEASURED_S = 30.0    # an unmeasured stretch from here on is worth telling ...
BRACKETED_S = 60.0     # ... or from here on, when its segment is in place on both sides of it
COVERAGE_PCT = 95.0
RUN_ON_S = 3.0            # a song running on this long past what its backing proves is worth telling
GAP_S = 5.0            # gaps listed when the coverage is low
SHORT_WIN_S, SHORT_STEP_S = 4.0, 1.0   # the search for short faults: two of its windows must agree
SHORT_PHAT = 14.0      # its peak-to-noise ...
SHORT_HERE = 6.0       # ... where nothing plays in place, nor is the reference like itself there
SHORT_COHERENT = 0.4   # part of the windows found in place, for the search to mean anything
HALF_WIN_S = 3.0       # verify's windows are 6 s: half of one
STOP_S = 1.5           # a hole this short between pieces of one offset: a stop of the signal, cut out
SPLICE_S = 0.05        # touching pieces this close in offset are one, with a slip of the dub spliced in


UNCHECKED, LITTLE, ALONE, EDGE, BRIEF = (
    "not checked", "too little to hear", "one measurement alone", "start or end unlike the reference",
    "too short to hear")
DIFFERS = {"missing": "sound of the dub is missing", "foreign": "sound that is not the dub's"}


def joined(pieces: list[dict]) -> list[dict]:
    """The pieces with the splices of slips undone: checked across them, as a slip is shorter than
    a window and would hide its own error. Likewise a piece with the stops of the signal cut out of it."""
    out: list[dict] = []
    last = None
    for p in pieces:
        if (last is not None and "speed" not in p and "speed" not in last
                and (abs(p["start"] - last["end"]) < 1e-3 and abs(p["offset"] - last["offset"]) <= SPLICE_S
                     or 0 < p["start"] - last["end"] <= STOP_S and abs(p["offset"] - last["offset"]) < 1e-4)):
            out[-1]["end"] = p["end"]
        else:
            out.append(dict(p))
        last = p
    return out


def wide_window(ref16: np.ndarray, out16: np.ndarray, t: float, win: float = 6.0,
                sub: float = 4.0) -> float | None:
    """How late (s, negative: early) out16 plays the reference's [t, t + win], within
    +-WIDE_LAG_S: what three of four measurements agree on, else None."""
    def one(u: float, length: float) -> float | None:
        a0, n, m = round(u * ANA_SR), round(length * ANA_SR), round(WIDE_LAG_S * ANA_SR)
        a = ref16[a0:a0 + n]
        lo, hi = max(0, a0 - m), min(len(out16), a0 + n + m)
        b = out16[lo:hi]
        if len(a) < n or np.sqrt(np.mean(a * a)) < 1e-4 or np.sqrt(np.mean(b * b)) < 1e-4:
            return None
        # both on b's time base: the window sits in silence at its own place
        pad = np.zeros(len(b), a.dtype)
        pad[a0 - lo:a0 - lo + len(a)] = a[:len(b) - (a0 - lo)]
        d, conf = gcc_phat(pad, b, ANA_SR, WIDE_LAG_S)
        if conf >= WIDE_PHAT:
            return -d
        r = fine_measure(ref16, out16, u, 0.0, length, max_lag=WIDE_LAG_S, phat_thr=np.inf)
        return None if r is None else -r[0]
    got = [one(t, win), *(one(u, sub) for u in np.linspace(t, t + win - sub, 3))]
    v = [x for x in got if x is not None]
    best = max(([x for x in v if abs(x - c) <= WIDE_AGREE_S] for c in v), key=len, default=[])
    return float(np.median(best)) if len(best) >= 3 else None


def confirmed(ref16: np.ndarray, out16: np.ndarray, c: float, late: float, sub: float = 4.0) -> bool:
    """Two separate stretches around c play this late: one sound that comes again seconds later
    (a word, an effect) deceives the overlapping measurements of wide_window, not these. Nor does
    a stretch count that the reference itself plays again so much later (a tune)."""
    def there(x: np.ndarray, u: float) -> bool:
        r = fine_measure(ref16, x, u, -late, sub, max_lag=0.05)
        return r is not None and abs(r[0] + late) <= WIDE_AGREE_S
    ok = []
    for u in np.arange(c - 8.0, c + 4.0 + 1e-9, 1.0):
        # (next to its own place the reference is always like itself)
        if there(out16, u) and (abs(late) <= 0.05 or not there(ref16, u)):
            ok.append(u)
    return bool(ok) and bool(ok[-1] - ok[0] >= sub)


def search_unmeasured(ref16: np.ndarray, out16: np.ndarray, points: list) -> list:
    """[window centre (s), how late it plays (ms)] of verify's unmeasured windows that the wide
    search finds elsewhere or, with more lags to tell a peak from noise, in place."""
    def one(c: float) -> float | None:
        r = wide_window(ref16, out16, c - HALF_WIN_S)
        if r is not None and abs(r) * 1000 > NEAR_MS and not confirmed(ref16, out16, c, r):
            return None
        return r
    cs = [c for c, e in points if e is None]
    res = pmap(one, cs)
    return [[c, round(r * 1000, 3)] for c, r in zip(cs, res) if r is not None]


def _phat(x: np.ndarray, y: np.ndarray, lag: int) -> np.ndarray:
    """GCC-PHAT of y against x (as long, x in its middle), in noise units, for lags +-lag."""
    n = sfft.next_fast_len(len(x) + len(y), real=True)
    g = sfft.rfft(x, n) * np.conj(sfft.rfft(y, n))
    mag = np.abs(g)
    g /= mag + 1e-9 * (mag.max() + 1e-30)
    g[_out_of_band(n, ANA_SR, 150.0, 7000.0)] = 0
    c = sfft.irfft(g, n)
    c = np.concatenate([c[-lag:], c[:lag + 1]])
    return c / (np.sqrt(np.mean(c * c)) + 1e-12)


def search_short(ref16: np.ndarray, out16: np.ndarray, pieces: list[dict]) -> list:
    """[centre (s), how late it plays (ms)] of short windows, 1 s apart, that play elsewhere: faults
    that verify's windows (6 s) step over. Only a strong peak counts, where nothing plays in place
    and the reference does not repeat itself, and the next window or the one after must say the same.
    Nothing where the audio does not follow the reference's phase (a dub stretched in time)."""
    n = round(SHORT_WIN_S * ANA_SR)
    hann = _hann32(n)

    def cut(x: np.ndarray, i: int, m: int) -> np.ndarray:
        lo, hi = max(0, i - m), min(len(x), i + n + m)
        return np.pad(x[lo:hi], (lo - (i - m), i + n + m - hi))

    def loud(x: np.ndarray) -> bool:
        return bool(np.sqrt(np.mean(x * x)) >= 1e-4)

    def in_place(t: float) -> bool | None:
        i = round(t * ANA_SR)
        a, b = ref16[i:i + n], out16[i:i + n]
        if len(a) < n or len(b) < n or not loud(a) or not loud(b):
            return None
        m = ANA_SR // 10
        near = round(NEAR_MS * ANA_SR / 1000)
        return bool(_phat(a * hann, b * hann, m)[m - near:m + near + 1].max() >= SHORT_PHAT)

    def elsewhere(t: float) -> float | None:
        i, m = round(t * ANA_SR), round(WIDE_LAG_S * ANA_SR)
        a = np.pad(ref16[i:i + n] * hann, m)
        c = _phat(a, cut(out16, i, m), m)
        k = int(np.argmax(c))
        near = round(NEAR_MS * ANA_SR / 1000)
        if abs(k - m) <= near or c[k] < SHORT_PHAT or c[m - near:m + near + 1].max() >= SHORT_HERE:
            return None
        own = _phat(a, cut(ref16, i, m), m)
        own[m - near:m + near + 1] = 0
        own /= np.sqrt(np.mean(own * own)) + 1e-12
        w = round(WIDE_AGREE_S * ANA_SR)
        return None if own[max(0, k - w):k + w + 1].max() >= SHORT_HERE else (m - k) / ANA_SR

    ts = [float(t) for p in joined(pieces)
          for t in np.arange(p["start"] + 0.3, p["end"] - SHORT_WIN_S - 0.3, SHORT_STEP_S)]
    here = pmap(in_place, ts)
    heard = [h for h in here if h is not None]
    if not heard or np.mean(heard) < SHORT_COHERENT:
        return []
    ts = [t for t, h in zip(ts, here) if h is False]
    found = [(t, r) for t, r in zip(ts, pmap(elsewhere, ts)) if r is not None]
    return [[round(t + SHORT_WIN_S / 2, 3), round(r * 1000, 3)] for t, r in found
            if any(0 < abs(t - u) <= 2 * SHORT_STEP_S + 1e-6 and abs(r - q) <= WIDE_AGREE_S for u, q in found)]


def silent(ref16: np.ndarray, out16: np.ndarray, points: list) -> list[float]:
    """Centres of the unmeasured windows where neither track has any sound."""
    def quiet(x, c):
        w = x[round((c - HALF_WIN_S) * ANA_SR):round((c + HALF_WIN_S) * ANA_SR)]
        return not len(w) or np.sqrt(np.mean(w * w)) < 1e-4
    return [c for c, e in points if e is None and quiet(ref16, c) and quiet(out16, c)]


def _runs(items: list[tuple[float, float]], bad) -> list[list[tuple[float, float]]]:
    """The items with bad(error), grouped: neighbours in the list, errors on the same side."""
    out: list = []
    last = None
    for c, e in items:
        side = (e >= 0) if bad(e) else None
        if side is not None:
            if side == last:
                out[-1].append((c, e))
            else:
                out.append([(c, e)])
        last = side
    return out


def _plays(ms: float) -> str:
    size = f"{abs(ms) / 1000:.2f} s" if abs(ms) >= 1000 else f"{abs(ms):.0f} ms"
    return f"plays {size} {'late' if ms > 0 else 'early'}"


def review(report: dict) -> list[dict]:
    """What the checks say of an episode, in order: {start, end, kind, text, quiet}; kind is
    off (out of place), shift (the same, but too little to hear), unmeasured, cut, missing, foreign
    or gap; quiet is why it is no fault one would hear ("": it is, and is worth a listen).
    From the report alone (one from before the wide search has no "searched": its unmeasured
    stretches count as such)."""
    v = report.get("verify") or {}
    points = v.get("points") or []
    out = []

    def put(a, b, kind, text, quiet=""):
        out.append({"start": a, "end": b, "kind": kind, "text": text, "quiet": quiet})

    def add(run, kind, text, quiet=""):
        put(max(0.0, run[0][0] - HALF_WIN_S), run[-1][0] + HALF_WIN_S, kind, text, quiet)

    def add_off(run):
        ms = max((e for _, e in run), key=abs)
        if abs(ms) <= HEARD_MS:
            return add(run, "shift", _plays(ms), LITTLE)
        said = [e for _, e in run]
        more = [e for c, e in v.get("short") or [] if run[0][0] - HALF_WIN_S < c < run[-1][0] + HALF_WIN_S]
        # (the wide search already wants several that agree)
        agree = (len(run) > 2 or any(c in wide and abs(e) > HEARD_MS for c, e in run)
                 or any(abs(e - o) <= AGREE_MS for i, e in enumerate(said) for o in said[i + 1:] + more))
        add(run, "off", _plays(ms), "" if agree else ALONE)

    # points: + is early (ref time - out time); searched: + is late
    late = {c: -e for c, e in points if e is not None}
    wide = dict(v.get("searched") or [])
    late.update(wide)
    # (neighbours among the measured windows: one hidden by dialogue does not break a run)
    for run in _runs(sorted(late.items()), lambda e: abs(e) > OFF_MS):
        add_off(run)
    # short faults that those did not show
    short: list = []
    for c, e in v.get("short") or []:
        if abs(e) <= OFF_MS or any(x["start"] < c + SHORT_WIN_S / 2 and x["end"] > c - SHORT_WIN_S / 2
                                    for x in out if not x["quiet"]):
            continue
        if short and c - short[-1][-1][0] <= 2 * SHORT_STEP_S + 1e-6:
            short[-1].append((c, e))
        else:
            short.append([(c, e)])
    for run in short:
        add_off(run)
    known = set(late) | set(v.get("silent") or [])
    # (the voices of a song sung again hide its phase, not its rhythm)
    known |= {c for c, _ in points if any(a <= c <= b for a, b in v.get("songs") or [])}
    good = [c for c, e in late.items() if abs(e) <= OFF_MS]
    segs = [(p["start"], p["end"]) for p in joined([
        {**s, "start": s["ref_start"], "end": s["ref_end"], "offset": s.get("offset_s", np.inf)}
        for s in report.get("segments") or []])]
    for run in _runs([(c, float(c in known)) for c, _ in points], lambda e: not e):
        a, b = run[0][0], run[-1][0]
        # an edit missed in there would leave the rest of the segment out of place
        held = any(s <= a and b <= e and any(s <= c < a for c in good) and any(b < c <= e for c in good)
                   for s, e in segs)
        if b - a + 2 * HALF_WIN_S >= (BRACKETED_S if held else UNMEASURED_S):
            add(run, "unmeasured", "no shared sound to check it by", UNCHECKED)
    for a, b in v.get("run_on") or []:
        inside = [c in good for c, _ in points if a <= c <= b]
        if b - a >= RUN_ON_S and not (inside and all(inside)) and not any(
                x["start"] <= a + 1 and b - 1 <= x["end"] for x in out if x["kind"] != "shift"):
            put(a, b, "unmeasured", "part of a song placed only by the quiet next to it", UNCHECKED)
    for a, b, jump in report.get("played_through") or []:
        if b - a >= (THROUGH_STEP_S if abs(jump) * 1000 > HEARD_MS else THROUGH_S) and not any(
                x["start"] <= a + 1 and b - 1 <= x["end"] for x in out if x["kind"] == "unmeasured"):
            put(a, b, "unmeasured", "the dub plays on with no shared sound to place it by", UNCHECKED)
    # the track against the dub itself (heard.py)
    lost = dropouts(report)
    end = report.get("reference_duration") or np.inf
    cuts = [(a, b) for a, b in v.get("cuts") or []
            if not any(d["start"] < b + 0.05 and d["end"] > a - 0.05 for d in lost)]
    pieces = report.get("segments") or []
    before = pieces[0].get("src_start", 0.0) if pieces else 0.0

    def skipped(a, b):
        """Seconds of the reference, or of the dub, that the cut leaves out."""
        jump = [q["src_start"] - p["src_end"] for p, q in zip(pieces, pieces[1:])
                if "src_end" in p and "src_start" in q and abs(p["ref_end"] - a) < 0.05]
        return max(b - a, jump[0] if jump else np.inf if b - a < DROPOUT_S else 0.0)

    for a, b in cuts:
        edge = b - a < EDGE_S and (a < 1 and before < EDGE_SRC_S or b > end - 1)
        put(a, b, "cut", "no dub" if b - a >= GAP_S else "the dub is cut in the middle of a sound",
            EDGE if edge else BRIEF if skipped(a, b) < BRIEF_S else "")
    differs = v.get("differs") or []
    for what in DIFFERS:
        few = sum(b - a for a, b, w in differs if w == what and b - a < BRIEF_S) < DROPOUTS_S
        for a, b, w in differs:
            if w == what:
                put(a, b, what, DIFFERS[what], BRIEF if few and b - a < BRIEF_S else "")
    cov = report.get("coverage_pct")
    if cov is not None and cov < COVERAGE_PCT:
        for g in report.get("gaps") or []:
            if g["end"] - g["start"] >= GAP_S and not any(a < g["end"] and b > g["start"] for a, b in cuts):
                put(g["start"], g["end"], "gap", "no dub")
    return sorted(out, key=lambda x: x["start"])


def faults(report: dict) -> list[dict]:
    """The stretches of review that one would hear."""
    return [x for x in review(report) if not x["quiet"]]


def dropouts(report: dict) -> list[dict]:
    """The report's dropouts that are worth a listen (not those filled from the reference)."""
    ds = [d for d in report.get("dropouts") or [] if d.get("kind") != "filled"]
    many = sum(s for d in ds if (s := d["end"] - d["start"]) < DROPOUT_S) >= DROPOUTS_S
    return [d for d in ds if many or d["end"] - d["start"] >= DROPOUT_S]


def clock(t: float) -> str:
    h, s = divmod(round(t), 3600)
    return (f"{h}:{s // 60:02d}" if h else f"{s // 60}") + f":{s % 60:02d}"


def describe(x: dict) -> str:
    return f"{clock(x['start'])}-{clock(x['end'])} {x['text']}"


def to_listen(report: dict) -> list[str]:
    """Everything of an episode worth a listen, as text: a line each, or one for many of a kind."""
    found = [(x["text"] if x["kind"] != "off" else "out of place", x["start"], x["end"], describe(x))
             for x in faults(report)]
    found += [("dropout", d["start"], d["end"], f"{clock(d['start'])} dropout") for d in dropouts(report)]
    out = []
    for kind in dict.fromkeys(f[0] for f in found):
        same = [f for f in found if f[0] == kind]
        if len(same) < MANY:
            out += [f[3] for f in same]
        else:
            out.append(f"{kind}, {len(same)} times, {sum(b - a for _, a, b, _ in same):.1f} s in all: "
                       f"{_places([a for _, a, _, _ in same])}")
    return out


def _places(starts: list[float]) -> str:
    at = list(dict.fromkeys(clock(t) for t in starts))
    return ", ".join(at[:MANY]) + (f" and {len(at) - MANY} more" if len(at) > MANY else "")


def notes(report: dict) -> str:
    """The rest of what the checks say, in one line: to know, nothing to do about it."""
    said: dict = {}
    for x in review(report):
        said.setdefault(x["quiet"], []).append(x["start"])
    return "; ".join(f"{k}: {_places(said[k])}" for k in (UNCHECKED, ALONE, EDGE, BRIEF, LITTLE)
                     if said.get(k))
