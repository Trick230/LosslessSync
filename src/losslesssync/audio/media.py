"""ffmpeg/ffprobe wrappers: probing, decoding and encoding."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


class MediaError(RuntimeError):
    pass


def tool(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise MediaError(f"'{name}' not found in PATH")
    return path


_live: set[subprocess.Popen] = set()   # run()'s processes still running (kill_all)
_live_lock = threading.Lock()


def kill_all():
    """Kills every process run() is waiting on (a GUI closing mid-sync)."""
    with _live_lock:
        procs = list(_live)
    for p in procs:
        p.kill()


def run(cmd: list[str], capture: bool = True, started=None) -> subprocess.CompletedProcess:
    """started(p), if given, gets the process, so another thread can kill it."""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                          stderr=subprocess.PIPE, stdin=subprocess.DEVNULL) as p:
        try:
            with _live_lock:
                _live.add(p)
            if started is not None:
                started(p)
            o, e = p.communicate()
        except BaseException:
            p.kill()
            raise
        finally:
            with _live_lock:
                _live.discard(p)
    r = subprocess.CompletedProcess(cmd, p.returncode, o, e)
    if r.returncode != 0:
        err = r.stderr.decode(errors="replace")[-3000:]
        raise MediaError(f"command failed ({r.returncode}): {' '.join(cmd)}\n{err}")
    return r


def _parse_duration(s) -> float | None:
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    try:  # mkv tag form HH:MM:SS.nnnnnnnnn
        h, m, sec = s.split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except Exception:
        return None


@dataclass
class AudioStream:
    index: int          # absolute stream index in the container
    aidx: int           # audio-relative index (for -map 0:a:N)
    codec: str
    channels: int
    sample_rate: int
    layout: str
    language: str
    title: str
    duration: float | None
    start_time: float   # relative to the container start (seconds)

    def describe(self) -> str:
        d = f"{self.duration / 60:.1f} min" if self.duration else "?"
        t = f" '{self.title}'" if self.title else ""
        return (f"a:{self.aidx} (#{self.index}) {self.codec} {self.channels}ch "
                f"{self.sample_rate} Hz lang={self.language or '-'}{t} dur={d}")


def probe(path: str) -> dict:
    r = run([tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", path])
    return json.loads(r.stdout)


def audio_streams(path: str) -> list[AudioStream]:
    info = probe(path)
    fmt = info.get("format", {})
    fmt_start = float(fmt.get("start_time", 0) or 0)
    fmt_dur = _parse_duration(fmt.get("duration"))
    out: list = []
    for s in info.get("streams", []):
        if s.get("codec_type") != "audio":
            continue
        tags = {k.lower(): v for k, v in (s.get("tags") or {}).items()}
        dur = _parse_duration(s.get("duration")) or _parse_duration(tags.get("duration")) or fmt_dur
        st = float(s.get("start_time", fmt_start) or fmt_start)
        out.append(AudioStream(
            index=int(s["index"]), aidx=len(out), codec=s.get("codec_name", "?"),
            channels=int(s.get("channels", 2)), sample_rate=int(s.get("sample_rate", 48000)),
            layout=s.get("channel_layout", ""), language=tags.get("language", ""),
            title=tags.get("title", ""), duration=dur, start_time=st - fmt_start))
    if not out:
        raise MediaError(f"no audio streams in {path}")
    return out


def pick_stream(streams: list[AudioStream], explicit: int | None = None,
                prefer: tuple[str, ...] = (), avoid: tuple[str, ...] = ()) -> AudioStream:
    if explicit is not None:
        for s in streams:
            if s.aidx == explicit:
                return s
        raise MediaError(f"audio track a:{explicit} does not exist ({len(streams)} audio tracks)")
    for lang in prefer:
        for s in streams:
            if s.language.lower().startswith(lang):
                return s
    for s in streams:
        if s.language.lower() not in avoid:
            return s
    return streams[0]


def _decoder_opts(stream: AudioStream) -> list[str]:
    # Never let the decoder apply dynamic range compression to the material we deliver.
    if stream.codec in ("ac3", "eac3"):
        return ["-drc_scale", "0"]
    return []


def decode_mono(path: str, stream: AudioStream, sr: int = 16000) -> np.ndarray:
    cmd = [tool("ffmpeg"), "-nostdin", "-v", "error", *_decoder_opts(stream), "-i", path,
           "-map", f"0:a:{stream.aidx}", "-vn", "-sn", "-dn",
           "-af", f"aresample={sr}:resampler=soxr", "-ac", "1", "-f", "f32le", "-"]
    r = run(cmd)
    return np.frombuffer(r.stdout, dtype=np.float32)


RB_ENGINE_FINER = 0x20000000


def speed_filter(k: float, sr: int, mode: str) -> str:
    """Filter that stretches the source timeline by k (k > 1 slows down / lengthens).

    mode 'resample': plain resampling (pitch changes with speed, i.e. undoes a PAL speed-up).
    mode 'tempo': time stretch keeping pitch (source whose pitch was already corrected).
    mode 'keep': time stretch keeping pitch with Rubber Band R3 (finer engine), formants
    preserved and channels linked; used to keep the PAL pitch on the film timing.
    """
    if abs(k - 1.0) < 1e-12:
        return "anull"
    if mode == "keep":
        # ffmpeg ORs its option fields into the RubberBandOptions word; it has no engine
        # field, so the R3 bit (RubberBandOptionEngineFiner) rides on 'transients'
        return (f"rubberband=tempo={1.0 / k:.12f}:transients={RB_ENGINE_FINER}"
                f":formant=preserved:channels=together")
    if mode == "tempo":
        return f"rubberband=tempo={1.0 / k:.12f}:pitchq=quality:transients=mixed"
    frac = Fraction(k).limit_denominator(40000)
    # Relabel to sr*den, resample to sr*num, relabel back: N samples become N*num/den exactly.
    a, b = sr * frac.denominator, sr * frac.numerator
    while a > 2**31 - 1 or b > 2**31 - 1:
        frac = Fraction(k).limit_denominator(frac.denominator // 2)
        a, b = sr * frac.denominator, sr * frac.numerator
    return (f"asetrate={a},aresample={b}:resampler=soxr:precision=28:cheby=1,"
            f"asetrate={sr}")


def make_intermediate(path: str, stream: AudioStream, k: float, mode: str,
                      out_wav: str, ana_sr: int = 16000) -> np.ndarray:
    """Decode the source with speed correction to a float WAV; return mono analysis copy."""
    sr = stream.sample_rate
    fc = (f"[0:a:{stream.aidx}]{speed_filter(k, sr, mode)},asplit=2[full][ana];"
          f"[ana]aresample={ana_sr}:resampler=soxr,aformat=channel_layouts=mono[m]")
    cmd = [tool("ffmpeg"), "-nostdin", "-v", "error", "-y", *_decoder_opts(stream), "-i", path,
           "-filter_complex", fc,
           "-map", "[full]", "-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav", out_wav,
           "-map", "[m]", "-f", "f32le", "-"]
    r = run(cmd)
    return np.frombuffer(r.stdout, dtype=np.float32)


def make_piece(path: str, stream: AudioStream, n0: int, n1: int, k: float, c: float,
               mode: str, out_wav: str):
    """Source samples n0..n1 (counted from the first decoded sample) as a float WAV: a piece
    that plays c times faster than the rest (see sync/respeed.py). It gets the main speed
    correction k in mode, then plain resampling by c (its speed-up shifted the pitch)."""
    sr = stream.sample_rate
    sp = (speed_filter(k * c, sr, "resample") if mode == "resample"
          else f"{speed_filter(k, sr, mode)},{speed_filter(c, sr, 'resample')}")
    af = f"asetpts=N/SR/TB,atrim=start_sample={n0}:end_sample={n1},asetpts=PTS-STARTPTS,{sp}"
    cmd = [tool("ffmpeg"), "-nostdin", "-v", "error", "-y", *_decoder_opts(stream), "-i", path,
           "-map", f"0:a:{stream.aidx}", "-af", af, "-c:a", "pcm_f32le", "-rf64", "auto",
           "-f", "wav", out_wav]
    run(cmd, capture=False)


def decode_to_wav(path: str, stream: AudioStream, out_wav: str, channels: int, sr: int,
                  started=None):
    cmd = [tool("ffmpeg"), "-nostdin", "-v", "error", "-y", *_decoder_opts(stream), "-i", path,
           "-map", f"0:a:{stream.aidx}", "-ac", str(channels),
           "-af", f"aresample={sr}:resampler=soxr", "-c:a", "pcm_f32le", "-rf64", "auto",
           "-f", "wav", out_wav]
    run(cmd, capture=False, started=started)


def resample_speed(in_wav: str, out_wav: str, k: float, sr: int, started=None):
    """Float WAV resampled to last k times as long (its pitch moves with it)."""
    run([tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", in_wav,
         "-af", speed_filter(k, sr, "resample"),
         "-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav", out_wav], capture=False, started=started)


def pitch_shift_wav(in_wav: str, out_wav: str, ratio: float, started=None):
    """Float WAV with its pitch shifted by ratio, same length and timing (Rubber Band, L/R
    together for the stereo image; measured ~2 ms envelope lag, inaudible in a fill)."""
    run([tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", in_wav,
         "-af", f"rubberband=pitch={ratio:.12f}:pitchq=quality:channels=together",
         "-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav", out_wav], capture=False, started=started)


CODECS = {
    "flac": ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
             "-compression_level", "8"],
    "wav": ["-c:a", "pcm_s24le", "-rf64", "auto"],
    "ac3": ["-c:a", "ac3"],
    "eac3": ["-c:a", "eac3"],
    "aac": ["-c:a", "aac"],
    "opus": ["-c:a", "libopus"],
}
EXT_CODEC = {".flac": "flac", ".wav": "wav", ".w64": "wav", ".ac3": "ac3", ".eac3": "eac3",
             ".ec3": "eac3", ".m4a": "aac", ".aac": "aac", ".opus": "opus", ".mka": "flac"}


def loudness(path: str, stream: AudioStream, intervals: list[tuple[float, float]]
             ) -> tuple[float, float] | None:
    """Integrated loudness (EBU R128 / BS.1770, LUFS) and sample peak (dBFS) of a track,
    measured only over the given (start, end) seconds. None if nothing is loud enough."""
    sel = "+".join(f"between(t,{a:.6f},{b:.6f})" for a, b in intervals if b > a)
    if not sel:
        return None
    # BS.1770 counts a mono track once; played on two speakers it is dual mono
    dual = ":dual_mono=1" if stream.channels == 1 else ""
    # the filter goes in a file: one between() per piece can outgrow the command line
    fd, script = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w") as f:
        f.write(f"asetpts=PTS-STARTPTS,aselect='{sel}',"
                f"ebur128=peak=sample:framelog=quiet{dual}")
    cmd = [tool("ffmpeg"), "-nostdin", "-hide_banner", "-nostats", *_decoder_opts(stream),
           "-i", path, "-map", f"0:a:{stream.aidx}", "-vn", "-sn", "-dn",
           "-/af", script, "-f", "null", "-"]
    try:
        err = run(cmd).stderr.decode(errors="replace")
    finally:
        os.remove(script)
    summary = err[err.rfind("Integrated loudness:"):]
    i = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", summary)
    p = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
    if not i or not p or "inf" in i.group(1) or float(i.group(1)) <= -69.9:
        return None
    return float(i.group(1)), float(p.group(1)) if "inf" not in p.group(1) else -200.0


def encode_args(codec: str, bit_depth: str | None = None, sample_rate: int | None = None
                ) -> tuple[list[str], list[str]]:
    """(encoder arguments, ffmpeg -af filter) for a codec at a bit depth ("16", "24", "32f";
    None: the codec's default) and sample rate (None: the input's). Only FLAC and WAV have a
    bit depth; 16 bit gets triangular dither. Raises MediaError for what a codec cannot hold."""
    if bit_depth not in (None, "16", "24", "32f"):
        raise MediaError(f"bit depth must be 16, 24 or 32f, not {bit_depth!r}")
    if bit_depth == "32f" and codec == "flac":
        raise MediaError("32-bit float needs WAV: FLAC holds 16 or 24 bit")
    if sample_rate is not None and sample_rate <= 0:
        raise MediaError(f"sample rate must be positive, not {sample_rate!r}")
    args = list(CODECS[codec])
    flt = []
    if sample_rate:
        flt.append(f"aresample={int(sample_rate)}:resampler=soxr:precision=28")
    if codec in ("flac", "wav") and bit_depth == "16":
        args = (["-c:a", "flac", "-sample_fmt", "s16", "-compression_level", "8"] if codec == "flac"
                else ["-c:a", "pcm_s16le", "-rf64", "auto"])
        flt.append("aresample=osf=s16:dither_method=triangular")
    elif codec == "wav" and bit_depth == "32f":
        args = ["-c:a", "pcm_f32le", "-rf64", "auto"]
    return args, ["-af", ",".join(flt)] if flt else []


def encode(in_wav: str, out_path: str, codec: str, bitrate: str | None, language: str = "por",
           bit_depth: str | None = None, sample_rate: int | None = None):
    args, flt = encode_args(codec, bit_depth, sample_rate)
    cmd = [tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", in_wav, *flt, *args]
    if bitrate and codec not in ("flac", "wav"):
        cmd += ["-b:a", bitrate]
    if not out_path.lower().endswith((".wav", ".w64", ".ac3", ".eac3", ".ec3", ".aac")):
        cmd += ["-metadata:s:a:0", f"language={language}"]
    cmd.append(out_path)
    _run_out(cmd, out_path)


def _run_out(cmd: list[str], out_path: str):
    """run() for an ffmpeg writing OUT_PATH: a file cut short by an error or a kill is
    removed, so it cannot pass for a finished one. A file ffmpeg did not touch stays (it
    refuses an output named like an input before opening it)."""
    def stamp():
        try:
            st = os.stat(out_path)
            return st.st_size, st.st_mtime_ns
        except OSError:
            return None
    before = stamp()
    try:
        run(cmd, capture=False)
    except BaseException:
        after = stamp()
        if after is not None and after != before:
            with contextlib.suppress(OSError):
                os.remove(out_path)
        raise


def mux(ref_path: str, audio_path: str, out_path: str, delay_s: float, n_ref_audio: int,
        language: str = "por", title: str = "Português", default: bool = False):
    cmd = [tool("ffmpeg"), "-nostdin", "-v", "error", "-y", "-i", ref_path]
    if abs(delay_s) > 1e-9:
        cmd += ["-itsoffset", f"{delay_s:.6f}"]
    cmd += ["-i", audio_path, "-map", "0", "-map", "1:a:0", "-c", "copy",
            f"-metadata:s:a:{n_ref_audio}", f"language={language}",
            f"-metadata:s:a:{n_ref_audio}", f"title={title}"]
    if default:
        cmd += ["-disposition:a", "0", f"-disposition:a:{n_ref_audio}", "default"]
    cmd.append(out_path)
    _run_out(cmd, out_path)
