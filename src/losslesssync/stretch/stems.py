"""Pitch-keeping stretch on separated stems, each with the stretcher that suits it.

A single splice cannot fit voice and music at once (their periods differ), and a phase
vocoder makes voices sound robotic and smears attacks. So the source is split into a vocals
stem (a RoFormer model through audio-separator, run in the helper Python, see ext.py) and the
residual (source - vocals, so they always sum back to the source exactly). The vocals go
through PSOLA (whole pitch periods, psola.py) or WSOLA; the residual is split again by
lls-dsp into its tonal part, stretched with Signalsmith Stretch, and its attacks (effects,
percussion), stretched with short-frame WSOLA. The stems are summed after aligning their
latencies.
"""
from __future__ import annotations

import contextlib
import json
import os
import queue
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import LLS
from ..audio import media, mend
from ..audio.wavio import WavWriter, read_info
from . import psola, signalsmith, wsola

BLOCK = 1 << 20


def _cmd(opt, *args):
    return [opt.ext_python, "-m", "losslesssync.stretch.ext", *args]


def _env(opt):
    """The helper's environment. The stem cache (ext.py) is switched here only: an inherited
    LLS_STEM_CACHE_* never turns it on, and a cloud environment has none."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, PYTHONPATH=root)
    gb = getattr(opt, "stem_cache_gb", 0)
    if gb and gb > 0 and env.get("LLS_ENV") != "cloud":
        env["LLS_STEM_CACHE_GB"] = repr(float(gb))
        env["LLS_STEM_CACHE_DIR"] = os.path.join(LLS, "stem-cache")
    else:
        env.pop("LLS_STEM_CACHE_GB", None)
        env.pop("LLS_STEM_CACHE_DIR", None)
    return env


class Helper:
    """A helper-Python job running in the background (stderr kept in a file; stdin and
    stdout are pipes for a line protocol)."""

    def __init__(self, opt, tmp, name, *args):
        self.cmd = _cmd(opt, *args)
        self.on_gpu_free = None           # called once the separation is done
        self.cached = False               # the stem came from the stem cache
        self.err_path = os.path.join(tmp, name + ".err")
        self.err = open(self.err_path, "wb")   # noqa: SIM115 - the worker's stderr, closed with it
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, env=_env(opt), text=True)

    def send(self, line: str):
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except OSError as e:              # it already exited: say why
            with contextlib.suppress(OSError):
                self.p.stdin.close()
            self.wait()
            raise media.MediaError(f"helper exited early ({e}): {' '.join(self.cmd)}") from e

    def expect(self, line: str):
        """Waits for the helper to print this line (raises if it exits first)."""
        got = self.p.stdout.readline().strip()
        if got == "cached" and line == "vocals":
            self.cached = True
            got = self.p.stdout.readline().strip()
        if got != line:
            self.wait()
            raise media.MediaError(f"helper said {got!r}, expected {line!r}: {' '.join(self.cmd)}")

    def wait(self):
        rc = self.p.wait()
        self.err.close()
        if rc != 0:
            with open(self.err_path, "rb") as f:
                msg = f.read()[-3000:].decode(errors="replace")
            if msg.startswith("separating the voice needs"):
                raise media.MediaError(msg.strip())
            raise media.MediaError(f"helper failed ({rc}): {' '.join(self.cmd)}\n{msg}")

    def kill(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self.err.close()


def _tail(path: str) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 3000))
            return f.read().decode(errors="replace")
    except OSError:
        return ""


class Server:
    """One helper Python for many separations (ext.py serve): the model is loaded and
    compiled once instead of per job (~12 s each on an RTX 4060). Its jobs (ServerJob)
    behave like Helpers. The model's weights stay in VRAM for the whole batch, also while
    lls-gpu.lock is free; the jobs share one stderr file (serve.err)."""

    def __init__(self, opt, tmp):
        self.ext_python = opt.ext_python
        self.cmd = _cmd(opt, "serve")
        self.err_path = os.path.join(tmp, "serve.err")
        self.err = open(self.err_path, "wb")   # noqa: SIM115 - the server's stderr, closed with it
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, env=_env(opt), text=True)
        self.lock = threading.Lock()
        self.jobs: dict[str, ServerJob] = {}
        self.n = 0
        self.gone: str | None = None      # why the server is no longer there
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.p.stdout:
                try:
                    word, jid, *msg = line.rstrip("\n").split(" ", 2)
                except ValueError:        # not a protocol line
                    continue
                with self.lock:
                    job = self.jobs.get(jid)
                if job:
                    job.got(word, msg[0] if msg else "")
        except (OSError, ValueError):
            pass
        finally:
            rc = self.p.wait()
            with self.lock:
                self.gone = f"helper server exited ({rc}): {' '.join(self.cmd)}\n{_tail(self.err_path)}"
                jobs = list(self.jobs.values())
            for job in jobs:
                job.got("gone", "")

    def alive(self) -> bool:
        return self.gone is None and self.p.poll() is None

    def send(self, line: str):
        with self.lock:
            if self.gone:
                raise media.MediaError(self.gone)
            try:
                self.p.stdin.write(line + "\n")
                self.p.stdin.flush()
            except OSError as e:
                raise media.MediaError(f"helper server gone ({e}): {' '.join(self.cmd)}") from e

    def job(self, *args) -> ServerJob:
        """A job for ext.py's command line ARGS ("separate", then its arguments)."""
        if not args or args[0] != "separate":
            raise ValueError(f"the helper server runs separate jobs only: {args!r}")
        with self.lock:
            self.n += 1
            jid = str(self.n)
            job = ServerJob(self, jid, [str(a) for a in args[1:]])
            self.jobs[jid] = job
        try:
            self.send(f"job {jid} {json.dumps(job.args)}")
        except BaseException:
            self.forget(jid)
            raise
        return job

    def forget(self, jid: str):
        with self.lock:
            self.jobs.pop(jid, None)

    def close(self, now: bool = False):
        """Ends the server: jobs still running are cancelled (now: killed at once, and so is
        one that only loads the model, which cannot be cancelled)."""
        with self.lock:
            jobs = list(self.jobs.values())
        now = now or bool(jobs) and all(j.args[0] == "--warm" for j in jobs)
        if now:
            self.p.kill()
        with self.lock:
            if self.p.stdin and not self.p.stdin.closed:
                try:
                    self.p.stdin.close()
                except OSError:
                    pass
        try:
            self.p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        finally:
            self.err.close()


class ServerJob:
    """A separation run by a Server, with Helper's interface (send, expect, wait, kill).
    Its end ("done", "fail", "gone") is a state every reader sees, not a queued message."""

    KILL_WAIT_S = 60.0     # kill() waits this long for the job to stop, then lets it go

    def __init__(self, server: Server, jid: str, args: list[str]):
        self.server, self.jid, self.args = server, jid, args
        self.cmd = [*server.cmd, *args]
        self.on_gpu_free = None
        self.cached = False               # the stem came from the stem cache
        self.q: queue.Queue = queue.Queue()   # the job's words before its end
        self.ended = threading.Event()
        self.end: tuple[str, str] = ("", "")

    def got(self, word: str, msg: str):
        """From the server's reader thread."""
        if word in ("done", "fail", "gone"):
            if not self.ended.is_set():
                self.end = (word, msg)
                self.ended.set()
                self.server.forget(self.jid)
        else:
            self.q.put(word)

    def _raise_end(self, expected: str | None = None):
        word, msg = self.end
        if word == "fail":
            raise media.MediaError(f"helper failed: {json.loads(msg)}: {' '.join(self.cmd)}\n"
                                   f"{_tail(self.server.err_path)}")
        if word == "gone":
            raise media.MediaError(self.server.gone or "helper server gone")
        if expected:
            raise media.MediaError(f"helper said {word!r}, expected {expected!r}: {' '.join(self.cmd)}")

    @property
    def finished(self) -> bool:
        return self.ended.is_set()

    def send(self, line: str):
        self.server.send(f"k {self.jid} {line}")

    def expect(self, line: str):
        while True:
            try:
                got = self.q.get(timeout=0.25)
            except queue.Empty:
                if self.ended.is_set() and self.q.empty():
                    self._raise_end(line)
                continue
            if got == "cached" and line == "vocals":
                self.cached = True
                continue
            if got != line:
                raise media.MediaError(f"helper said {got!r}, expected {line!r}: {' '.join(self.cmd)}")
            return

    def wait(self):
        while not self.ended.wait(0.25):
            pass
        self._raise_end()

    def kill(self):
        if self.ended.is_set():
            return
        with contextlib.suppress(media.MediaError):
            self.server.send(f"cancel {self.jid}")
        if not self.ended.wait(self.KILL_WAIT_S):
            self.server.forget(self.jid)   # still running (a cloud job, a hung server): let it go


_server: Server | None = None


@contextlib.contextmanager
def persistent(opt, tmp):
    """Within it, separations run in one helper Python kept for all of them (a batch)."""
    global _server
    if _server is not None:
        yield
        return
    _server = Server(opt, tmp)
    try:
        yield
    except (KeyboardInterrupt, SystemExit):
        s, _server = _server, None
        s.close(now=True)
        raise
    finally:
        if _server is not None:
            s, _server = _server, None
            s.close()


@contextlib.contextmanager
def persistent_or_none(opt, tmp):
    """persistent(), but a server that cannot start leaves the jobs to their own helpers."""
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(persistent(opt, tmp))
        except OSError:
            pass
        yield


def tell_download(opt, log):
    """Says so when the first separation will have to download its model (it looks stuck)."""
    if os.environ.get("LLS_ENV") != "cloud" and not os.path.isfile(
            os.path.join(opt.sep_model_dir, opt.sep_model)):
        log(f"the separation model {opt.sep_model} is not here yet: the first separation "
            "downloads it (about 1 GB, only once)")


def _job(opt, tmp, name, *args) -> Helper | ServerJob:
    """A separation job: in the persistent server when one runs (and is alive), else a
    helper process of its own."""
    s = _server
    if s is not None and s.ext_python == opt.ext_python and s.alive():
        try:
            return s.job(*args)
        except media.MediaError:          # it just went away
            pass
    return Helper(opt, tmp, name, *args)


def warm(opt, tmp):
    """Has the persistent server load the model now, for the separations to come. Only a
    head start: when it fails, the first separation loads the model and says why."""
    # (not a model still to be downloaded: the server may be killed while it only loads one)
    if _server is not None and os.path.isfile(os.path.join(opt.sep_model_dir, opt.sep_model)):
        with contextlib.suppress(media.MediaError):
            _server.job("separate", "--warm", opt.sep_model, opt.sep_model_dir, tmp)


def start_split(src_path, src_st, tmp, opt, log) -> tuple[Helper | ServerJob, str, str, str]:
    """Decode the source and start separating it in the background: it runs on the GPU
    while the alignment runs on the CPU; the same job then stretches the rest (stems.stretch
    sends it the ratio). Returns (job, raw, vocals, stretched rest) WAV paths."""
    if src_st.channels > 2:
        raise media.MediaError("--keep-engine stems needs a mono or stereo source")
    raw = os.path.join(tmp, "raw.wav")
    voc, rest_k = os.path.join(tmp, "vocals.wav"), os.path.join(tmp, "rest_k.wav")
    media.decode_to_wav(src_path, src_st, raw, src_st.channels, src_st.sample_rate)
    mend.mend_wav(raw)
    log(f"separating vocals in the background ({opt.sep_model})...")
    # lls-dsp stretch options for the rest
    opts = []
    if opt.rest_block_ms > 0:
        opts += ["--block", str(opt.rest_block_ms)]
    if opt.rest_interval_ms > 0:
        opts += ["--interval", str(opt.rest_interval_ms)]
    if opt.hpss:
        opts += ["--perc", os.path.join(tmp, "perc_k.wav")]
    job = _job(opt, tmp, "separate", "separate", raw, voc, rest_k, opt.sep_model,
                 opt.sep_model_dir, *opts)
    return job, raw, voc, rest_k


def separate_vocals(path, st, tmp, opt, name: str, started=None) -> tuple[str, str]:
    """Separate the vocals of a track (mono, 44.1 kHz: for analysis only) and wait for it.
    started(job) is called once the helper runs. Returns (mix, vocals) WAV paths."""
    raw, voc = os.path.join(tmp, name + "_raw.wav"), os.path.join(tmp, name + "_vocals.wav")
    media.decode_to_wav(path, st, raw, 1, 44100)
    job = _job(opt, tmp, name, "separate", raw, voc, "-", opt.sep_model, opt.sep_model_dir)
    try:
        if started:
            started(job)
        job.expect("vocals")
        job.wait()
    except BaseException:
        job.kill()
        raise
    return raw, voc


def remove_vocals(fill_wav: str, regions: list[tuple[int, int]], tmp: str, opt, log,
                  extra: list[np.ndarray] | None = None, extra_out: list | None = None,
                  vocals: np.ndarray | None = None) -> bool:
    """--fill me: subtracts the vocals from fill_wav (in place) over regions, frame ranges
    that hold every gap and the fades into it. Only those stretches are separated: one
    short job, however long the track. False (fill_wav untouched) when the layout cannot be
    separated. extra: more chunks (same layout) for the same job; their vocals are appended
    to extra_out. vocals: the vocals of the whole fill_wav (same layout, already separated):
    subtracted instead of separating the regions; only extra goes to a job."""
    info = read_info(fill_wav)
    if info.channels > 2 or not regions:
        return False
    total = sum(b - a for a, b in regions)
    x = np.memmap(fill_wav, dtype="<f4", mode="r+", offset=info.offset,
                  shape=(info.frames, info.channels))
    if vocals is not None:
        log(f"the reference's vocals around the gaps ({total / info.sr:.0f} s) come from the "
            f"enhance separation")
        for a, b in regions:
            v = vocals[a:b]
            x[a:a + len(v)] -= v
        x.flush()
        if extra:
            def keep(vs):
                if extra_out is not None:
                    extra_out.extend(np.array(v) for v in vs)
            separate_spans(list(extra), info.sr, info.mask, tmp, opt, "fill", then=keep)
        return True
    log(f"separating the reference's vocals around the gaps ({total / info.sr:.0f} s)...")

    def subtract(vs):
        for (a, b), v in zip(regions, vs):
            x[a:b] -= v
        x.flush()
        if extra_out is not None:
            extra_out.extend(np.array(v) for v in vs[len(regions):len(regions) + len(extra or [])])

    separate_spans([x[a:b] for a, b in regions] + list(extra or []), info.sr, info.mask, tmp,
                   opt, "fill", then=subtract)
    return True


MIN_JOB_S = 11.0       # the model streams (does not normalise) inputs of about 10 s and more


def separate_spans(chunks: list[np.ndarray], sr: int, mask: int, tmp: str, opt, name: str,
                   then=None):
    """Separates the vocals of chunks (frames x channels arrays, written back to back to one
    WAV: one job). Returns the vocals of each chunk as arrays, or then(views) when given (the
    views are memory-mapped from the temp file, gone after it returns). A short input is
    padded with silence (not returned): under about 10 s the model takes another path, which
    normalises the stem."""
    raw, voc = os.path.join(tmp, name + "_raw.wav"), os.path.join(tmp, name + "_vocals.wav")
    total = sum(len(c) for c in chunks)
    pad = max(0, int(MIN_JOB_S * sr) - total)
    try:
        w = WavWriter(raw, total + pad, chunks[0].shape[1], sr, mask)
        for c in chunks:
            w.write(c)
        w.write_silence(pad)
        w.close()
        job = _job(opt, tmp, name + "_sep", "separate", raw, voc, "-", opt.sep_model,
                   opt.sep_model_dir)
        try:
            job.expect("vocals")
            job.wait()
        except BaseException:
            job.kill()
            raise
        v = read_info(voc).memmap()
        views, pos = [], 0
        for c in chunks:
            views.append(v[pos:pos + len(c)])
            pos += len(c)
        try:
            return then(views) if then else [np.array(s) for s in views]
        finally:
            del v, views
    finally:
        if not opt.keep_temp:
            for f in (raw, voc):
                try:              # still mapped while an error unwinds (Windows): keep it,
                    os.remove(f)  # the error itself is what the log must show
                except OSError:
                    pass


class RefSeparation:
    """--verify-deep: the reference's vocals, separated as soon as the source's separation
    frees the GPU (while the source is stretched on the CPU), so only one separation uses
    the GPU at a time; whatever waited for the GPU (in a batch, the next episode's
    separation) starts after it."""

    def __init__(self, path, st, tmp, opt, job: Helper | ServerJob):
        self.args = (path, st, tmp, opt, "ref_sep")
        self.after, job.on_gpu_free = job.on_gpu_free, self._start
        self.thread = self.job = self.out = self.err = None
        self.closed = False
        self.lock = threading.Lock()

    def _start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.out = separate_vocals(*self.args, started=self._started)
        except BaseException as e:
            self.err = e
        finally:
            if self.after:
                self.after()

    def _started(self, job):
        with self.lock:
            self.job = job
            if self.closed:
                job.kill()

    def result(self) -> tuple[str, str] | None:
        """(mix, vocals) WAV paths; None if it never started (the source was not stretched)."""
        if self.thread is None:
            return None
        self.thread.join()
        if self.err:
            raise self.err
        return self.out

    def close(self):
        with self.lock:
            self.closed = True
            if self.job:
                self.job.kill()
        if self.thread:
            self.thread.join()


class EnhanceRef:
    """--enhance: the reference decoded to the track's layout, shifted to its pitch and
    separated, started as soon as its pitch is known (decode and shift on the CPU, during
    the analysis) and run on the GPU as soon as the source's separation frees it, so it
    overlaps the source's stretch. Chains on the split job's on_gpu_free like RefSeparation
    (each hook calls the previous one when its work ends). The fill, enhance and
    --verify-deep reuse it."""

    def __init__(self, ref_path, ref_st, channels: int, sr: int, pitch: float, tmp: str, opt,
                 job: Helper | ServerJob | None = None):
        self.args = (ref_path, ref_st, channels, sr, pitch, tmp, opt)
        self.free = threading.Event()
        self.fired = self.done = self.chained = False
        self.resolved = None           # the pipeline's checked outcome, (value,)
        self.after = None
        if job is not None:
            self.after, job.on_gpu_free = job.on_gpu_free, self._free
        self.job = self.out = self.err = self.proc = None
        self.closed = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _proc(self, p):
        """Keeps the running program so close() can kill it."""
        with self.lock:
            self.proc = p
            if self.closed:
                p.kill()

    def _chain(self):
        """Calls the previous hook once the GPU was freed and this work has ended."""
        with self.lock:
            go = self.fired and self.done and not self.chained and self.after
            self.chained = self.chained or bool(go)
        if go:
            self.after()

    def _free(self):
        self.fired = True
        self.free.set()
        self._chain()

    def gpu_free(self):
        """Without a split job (made with job None): the GPU is free from now on."""
        self._free()

    def _run(self):
        ref_path, ref_st, channels, sr, pitch, tmp, opt = self.args
        try:
            # names apart from enhance.run's own fallback (enh_ref.wav)
            ref_wav = os.path.join(tmp, "enh_early.wav")
            voc_wav = os.path.join(tmp, "enh_early_vocals.wav")
            media.decode_to_wav(ref_path, ref_st, ref_wav, channels, sr,
                                 started=self._proc)
            if self.closed:
                return
            if pitch != 1.0:
                shifted = os.path.join(tmp, "enh_early_p.wav")
                signalsmith.pitch_shift(ref_wav, shifted, pitch, started=self._proc)
                os.replace(shifted, ref_wav)
            if self.closed:
                return
            self.free.wait()
            with self.lock:
                if self.closed:
                    return
                job = self.job = _job(opt, tmp, "enh_early", "separate", ref_wav, voc_wav, "-",
                                      opt.sep_model, opt.sep_model_dir)
            try:
                job.expect("vocals")
                job.wait()
            except BaseException:
                job.kill()
                raise
            self.out = (ref_wav, voc_wav)
        except BaseException as e:
            self.err = e
        finally:
            self.done = True
            self._chain()

    def result(self) -> tuple[str, str] | None:
        """(ref, vocals) WAV paths; None if the GPU never freed up (the source was not
        stretched: the split job may still be running)."""
        if not self.fired:
            return None
        self.thread.join()
        if self.err:
            raise self.err
        return self.out

    def close(self):
        with self.lock:
            self.closed = True
            if self.proc is not None and self.proc.poll() is None:
                with contextlib.suppress(OSError):
                    self.proc.kill()
            if self.job:
                self.job.kill()
        self.free.set()
        self.thread.join()


class EnhanceDub:
    """--enhance: the vocals of the speed-corrected source wav, separated in the persistent
    server beside the analysis instead of from the finished track; the pipeline then places
    them like the source itself."""

    def __init__(self, wav: str, tmp: str, opt):
        self.voc = os.path.join(tmp, "enh_dub_vocals.wav")
        self.job = _job(opt, tmp, "enh_dub", "separate", wav, self.voc, "-", opt.sep_model,
                        opt.sep_model_dir)

    @staticmethod
    def possible() -> bool:
        """One server queues the jobs on the GPU. Not where a busy GPU means a cloud job."""
        return (_server is not None and os.environ.get("LLS_ENV") != "cloud"
                and os.environ.get("LLS_GPU_FALLBACK") != "cloud")

    def result(self) -> str:
        self.job.expect("vocals")
        self.job.wait()
        return self.voc

    def close(self):
        self.job.kill()


# the attacks' WSOLA in lls-dsp stretch --perc (crates/lls-dsp/src/main.rs), for the report
PERC_FRAME_MS, PERC_TOL_MS, PERC_MAX_MS = 12.0, 3.0, 5.0


def stretch(split, tmp: str, k: float, opt, log, measure):
    """Waits for the separation, then stretches the vocals (here) while the helper stretches
    the rest (Signalsmith, after splitting off its attacks when opt.hpss). measure(wav,
    step_s) gives a stretch latency. Returns [(wav, latency)] with the vocals first, and the
    engine report (its "order" names the stems)."""
    job, raw, voc, rest_k = split
    # the helper's lls-dsp writes it next to rest_k (opt.hpss); in a batch the split ran
    # in the prefetch's own dir, not in tmp
    perc_k: str | None = os.path.join(os.path.dirname(rest_k), "perc_k.wav")
    job.send(repr(k))
    log("  waiting for the vocals separation...")
    job.expect("vocals")
    if job.cached:
        log("  the vocals come from the stem cache")
    if job.on_gpu_free:
        job.on_gpu_free()
    voc_k = os.path.join(tmp, "vocals_k.wav")
    use_psola = opt.vocal_engine == "psola" and psola.available()
    rest_eng = "Signalsmith" + (" (tonal) + WSOLA (attacks)" if opt.hpss else "")
    if use_psola:
        log(f"  vocals: PSOLA (within {opt.wsola_max_ms:g} ms); rest: {rest_eng}...")
        eng = psola.stretch(voc, voc_k, k, min(2.0, opt.wsola_max_ms / 2), opt.wsola_max_ms)
        log(f"  vocals: {eng['voiced_pct']:.0f}% voiced, {eng['periods']} periods "
            f"({eng['forced']} forced), timing error median {eng['err_median_ms']:.2f} ms, "
            f"max {eng['err_max_ms']:.2f} ms")
    else:
        log(f"  vocals: WSOLA +-{opt.wsola_tol_ms:g} ms up to +-{opt.wsola_max_ms:g} ms; "
            f"rest: {rest_eng}...")
        eng = wsola.stretch(voc, voc_k, k, opt.wsola_tol_ms, opt.wsola_max_ms)
    lat_v = measure(voc_k, 5.0)           # while the rest is still stretching
    job.wait()
    if not opt.keep_temp:
        os.remove(raw)
        os.remove(voc)
    report = {"engine": "stems", "sep_model": opt.sep_model, "vocals": eng,
              "rest": {"engine": "signalsmith", "block_ms": opt.rest_block_ms or 120.0,
                       "interval_ms": opt.rest_interval_ms or (opt.rest_block_ms or 120.0) / 4}}
    order = ["vocals", "rest"]
    if not opt.hpss:
        perc_k = None
    elif perc_k and not os.path.exists(perc_k):
        log("  (this lls-dsp cannot split the attacks off; rest stretched whole)")
        perc_k = None
    with ThreadPoolExecutor(1) as ex:
        # these latencies hardly vary: a window every 15 s is plenty
        def measure_p():
            try:
                return measure(perc_k, 15.0)
            except media.MediaError:
                return None
        lat_p = ex.submit(measure_p) if perc_k else None
        lat_r = measure(rest_k, 15.0)
        lat_p = lat_p.result() if lat_p else None
    parts = [(voc_k, lat_v), (rest_k, lat_r)]
    if perc_k:
        report["attacks"] = {"engine": "wsola", "native": True, "frame_ms": PERC_FRAME_MS,
                             "tol_ms": PERC_TOL_MS, "tol_max_ms": PERC_MAX_MS}
        # sparse attacks can lock the measurement onto the tonal part; WSOLA's own latency
        # is a few ms at most, so anything further off is a bad measurement
        if lat_p is None or abs(lat_p - lat_r) > 0.005:
            log("  attacks: latency not measurable, taken as the rest's")
            lat_p = lat_r
        parts.append((perc_k, lat_p))
        order.append("attacks")
    report["order"] = order
    return parts, report


def mix(voc_k: str, others: list[tuple[str, int]], out_wav: str, n_out: int):
    """out = vocals + each other stem delayed by its shift in samples (negative advances it)."""
    vi = read_info(voc_k)
    v = vi.memmap()
    rs = [(read_info(p).memmap(), s) for p, s in others]
    w = WavWriter(out_wav, n_out, vi.channels, vi.sr, vi.mask)
    for a in range(0, n_out, BLOCK):
        b = min(a + BLOCK, n_out)
        y = np.zeros((b - a, vi.channels), np.float32)
        hi = min(b, len(v))
        if hi > a:
            y[:hi - a] += v[a:hi]
        for r, sh in rs:
            lo2, hi2 = max(a - sh, 0), min(b - sh, len(r))
            if hi2 > lo2:
                y[lo2 + sh - a:hi2 + sh - a] += r[lo2:hi2]
        w.write(y)
    w.close()
