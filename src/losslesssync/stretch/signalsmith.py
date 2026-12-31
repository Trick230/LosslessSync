"""Signalsmith Stretch of the whole mix, through lls-dsp stretch (built with --features
signalsmith). A frequency-domain stretcher: no splices, so none of WSOLA's doubled attacks or
phasing on dense material, and the least added roughness of the engines scored by
tools/ground_truth.py. lls-dsp compensates the stretcher's latency; the caller still
measures what is left.
"""
from __future__ import annotations

import contextlib
import os
import subprocess

from .. import CMD
from ..audio import media
from ..audio.wavio import read_info
from . import native

BLOCK_MS, INTERVAL_MS = 120.0, 30.0     # lls-dsp stretch's default preset


def available() -> bool:
    return native.has("stretch", "usage: lls-dsp stretch")


def stretch(in_wav: str, out_wav: str, k: float, chunk: int = 1 << 16,
            started=None) -> dict:
    """Write in_wav (float WAV) stretched in time by k (k > 1 lengthens) to out_wav.
    started(p), if given, gets the process, so another thread can kill it."""
    exe = native.dsp()
    if not exe or not available():
        raise RuntimeError(f"this lls-dsp has no Signalsmith stretch ({CMD} setup)")
    info = read_info(in_wav)
    x = info.memmap()
    p = subprocess.Popen([exe, "stretch", out_wav, str(info.channels), str(info.sr), repr(k)],
                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE)
    assert p.stdin is not None and p.stderr is not None
    if started is not None:
        started(p)
    try:
        for a in range(0, info.frames, chunk):
            p.stdin.write(x[a:a + chunk].tobytes())
        p.stdin.close()
    except OSError:                    # it died: its exit code and stderr say why
        pass
    finally:
        del x                          # Windows cannot remove a mapped file
    err = p.stderr.read()
    if p.wait() != 0:
        raise RuntimeError(f"lls-dsp stretch failed ({p.returncode}): "
                           f"{err.decode(errors='replace')[-2000:]}")
    return {"engine": "signalsmith", "native": True, "block_ms": BLOCK_MS,
            "interval_ms": INTERVAL_MS}


def pitch_shift(in_wav: str, out_wav: str, ratio: float, started=None, stretcher=None):
    """in_wav (float WAV) with its pitch shifted by ratio, same length and timing: resampled
    (pitch and speed together), then stretched back to its length. Several dB closer to the
    plain resampling than Rubber Band's shift, which sounded distorted on music; that one only
    when lls-dsp has no Signalsmith. stretcher(in, out, k): instead of stretch."""
    if not available():
        media.pitch_shift_wav(in_wav, out_wav, ratio, started=started)
        return
    info = read_info(in_wav)
    fast = out_wav + ".fast.wav"
    try:
        media.resample_speed(in_wav, fast, 1.0 / ratio, info.sr, started=started)
        # by the lengths, not ratio: lls-dsp writes exactly info.frames
        k = info.frames / read_info(fast).frames
        if stretcher:
            stretcher(fast, out_wav, k)
        else:
            stretch(fast, out_wav, k, started=started)
    finally:
        with contextlib.suppress(OSError):
            os.remove(fast)
