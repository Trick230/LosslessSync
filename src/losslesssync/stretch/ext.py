"""Helpers that run in a separate Python with the heavy optional packages.

    python -m losslesssync.stretch.ext stretch IN OUT K     Signalsmith Stretch (python-stretch)
    python -m losslesssync.stretch.ext separate IN VOCALS REST_K MODEL MODEL_DIR [STRETCH_OPTS...]
                                                    vocals stem (audio-separator's RoFormer,
                                                    GPU); reads K from stdin and stretches
                                                    the residual IN - VOCALS with
                                                    Signalsmith into REST_K, streamed
                                                    through lls-dsp when it is built (with
                                                    its stretch options, e.g. --perc)
    ... separate --vocals FILE IN ...               the same with a vocals stem computed
                                                    elsewhere (no torch needed)
    python -m losslesssync.stretch.ext serve         many separate jobs in one process (a
                                                    batch): the model is loaded and compiled
                                                    once; see serve()

One separation uses the local GPU at a time (lls-gpu.lock in the system temp folder,
across worktrees). With
LLS_ENV=cloud, or with LLS_GPU_FALLBACK=cloud while the lock is held, the vocals come from
elsewhere: LLS_SEPARATE_AT or LLS_SEPARATE_CMD (see _cloud_vocals).

Only numpy and soundfile from the main package's dependencies are needed here, so the
helper Python can be a venv with torch (see README). Outputs are float WAV.
"""
from __future__ import annotations

import os
import sys
import threading


class Cancel(threading.Event):
    """A job's cancel flag (ext serve): set() also runs the hooks the job registered."""

    def __init__(self):
        super().__init__()
        self.hooks: list = []

    def set(self):
        super().set()
        for h in list(self.hooks):
            h()


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise RuntimeError("cancelled")


# one separation on the GPU at a time inside this process (ext serve runs jobs in threads;
# lls-gpu.lock is the same between processes)
_GPU = threading.Lock()
# (model, model dir) -> Separator, kept by ext serve: the next job skips the import, the
# load (~5 s) and the torch.compile warm-up of the first chunk (~5 s)
_MODELS: dict = {}
# ext serve's vocals-only jobs, one at a time from the reading of their track: one waiting for
# the GPU would hold a whole track in memory
_TURN = threading.Lock()
_CPU_THREADS: int | None = None   # torch's default thread count, before separate sets 1


def _signalsmith(x, sr: int, k: float):
    """(frames, channels) float32 -> stretched (channels, frames)."""
    import numpy as np
    import python_stretch as ps
    st = ps.Signalsmith.Stretch()
    st.preset(x.shape[1], sr)
    st.setTimeFactor(1.0 / k)
    return st.process(np.ascontiguousarray(x.T))


def stretch(src: str, dst: str, k: float):
    import soundfile as sf
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    y = _signalsmith(x, sr, k)
    del x
    sf.write(dst, y.T, sr, subtype="FLOAT", format="RF64")


def _stretcher(dst: str, channels: int, sr: int):
    """Returns (start, framed) for the residual's Signalsmith stretch, streamed through lls-dsp
    when it has the subcommand, else python-stretch at the end. start(k, opts) -> (feed(block),
    set_k(k), close(), abort()); when framed, k may be None and given later with set_k, so the
    input flows (and lls-dsp splits it) before the ratio is known."""
    import struct
    import subprocess

    import numpy as np
    try:
        from .native import dsp
        exe = dsp()
    except ImportError:
        exe = None
    if exe:
        r = subprocess.run([exe, "stretch"], stdin=subprocess.DEVNULL, capture_output=True, check=False)
        if b"usage: lls-dsp stretch" not in r.stderr:
            exe = None                   # an older build, WSOLA only
    # a build that takes K on stdin, and the options
    framed = bool(exe) and b"K|-" in r.stderr

    def start(k: float | None, opts=()):
        """opts: lls-dsp stretch options (block, interval, --perc); dropped when the build
        or the fallback cannot take them (the caller sees no attacks file then)."""
        if exe:
            p = subprocess.Popen([exe, "stretch", dst, str(channels), str(sr),
                                  "-" if framed else repr(k), *(opts if framed else ())],
                                 stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)

            def feed(b):
                b = np.ascontiguousarray(b, np.float32)
                if framed:
                    p.stdin.write(struct.pack("<I", len(b)))
                p.stdin.write(b.tobytes())

            def set_k(kk: float):
                p.stdin.write(struct.pack("<Id", 0xFFFFFFFF, kk))  # type: ignore[union-attr]

            def close():
                if framed:                   # end of input (a bare EOF is an error)
                    p.stdin.write(struct.pack("<I", 0xFFFFFFFE))
                p.stdin.close()
                if p.wait():
                    raise RuntimeError(f"lls-dsp stretch failed ({p.returncode})")

            def abort():
                if p.poll() is None:
                    p.kill()
                p.wait()
            if framed and k is not None:
                set_k(k)
            return feed, set_k, close, abort
        blocks: list = []

        def close_ps():
            import soundfile as sf
            x = np.concatenate(blocks) if blocks else np.zeros((0, channels), np.float32)
            blocks.clear()
            y = _signalsmith(x, sr, k)
            del x
            sf.write(dst, y.T, sr, subtype="FLOAT", format="RF64")
        return blocks.append, None, close_ps, blocks.clear
    return start, framed


def _gpu_lock(block: bool, cancel=None):
    """Takes lls-gpu.lock in the temp folder, one per machine (released when the file closes
    or the process ends). Returns the open file, or None when another process holds it and
    block is False. Raises when cancel is set while waiting."""
    import tempfile
    import time
    path = os.path.join(tempfile.gettempdir(), "lls-gpu.lock")
    f = open(path, "a+b")   # noqa: SIM115 - held (and the lock with it) until the process exits
    told = False
    while True:
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if not block:
                f.close()
                return None
            if not told:
                print(f"waiting for the GPU ({path} is held)", file=sys.stderr, flush=True)
                told = True
            if cancel is not None and cancel.wait(1):
                f.close()
                raise RuntimeError("cancelled") from None
            if cancel is None:
                time.sleep(1)


def _gpu_unlock(f):
    if f is None:
        return
    if os.name == "nt":
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_UN)     # a forked child may still hold the descriptor
    f.close()


def write24(path: str, x, sr: int) -> None:
    """24-bit FLAC for the cloud transfers; overs (a float source past 0 dBFS) are scaled
    down rather than clipped, the gain kept in the file's comment (read back by gain24)."""
    import numpy as np
    import soundfile as sf
    peak = float(np.abs(x).max()) if x.size else 0.0
    g = peak if peak > 1.0 else 1.0
    with sf.SoundFile(path, "w", sr, x.shape[1], subtype="PCM_24", format="FLAC") as f:
        f.comment = f"lls_gain={g!r}"
        f.write(x / g if g != 1.0 else x)


def gain24(path: str) -> float:
    import soundfile as sf
    with sf.SoundFile(path) as f:
        c = f.comment or ""
    return float(c.split("=", 1)[1]) if c.startswith("lls_gain=") else 1.0


def _cloud_vocals(x, sr: int, model: str, work: str) -> str:
    """The vocals stem from another machine: LLS_SEPARATE_AT, the shared folder a worker looks at
    (app/worker.py), or LLS_SEPARATE_CMD, a command whose {in}, {out} and {model} are the source,
    the stem to write (both 24-bit FLAC) and the model's name. Either in the environment or in
    .env. Returns its path."""
    import shlex
    import shutil
    import subprocess
    import tempfile
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, root)
    from losslesssync import CMD, dotenv
    queue, own = (os.environ.get(k) or dotenv().get(k) for k in ("LLS_SEPARATE_AT", "LLS_SEPARATE_CMD"))
    if not own and not queue:
        raise RuntimeError("separating elsewhere needs --separate-at or LLS_SEPARATE_CMD (docs/GUIDE.md); "
                           f"`{CMD} setup --pc --stems` separates on this machine")
    d = tempfile.mkdtemp(dir=os.path.dirname(work))
    src, out = os.path.join(d, "src.flac"), work + ".cloud_vocals.flac"
    write24(src, x, sr)
    got = os.path.join(d, "vocals.flac")
    print(f"separating elsewhere ({queue or 'LLS_SEPARATE_CMD'})", file=sys.stderr, flush=True)
    if queue:
        cmd = [sys.executable, "-m", "losslesssync.app.worker", "ask", queue, src, got, model]
    else:     # Windows paths keep their backslashes
        cmd = [w.strip('"') if os.name == "nt" else w for w in shlex.split(str(own), posix=os.name != "nt")]
        for word, value in (("{in}", src), ("{out}", got), ("{model}", model)):
            cmd = [w.replace(word, value) for w in cmd]
    # stdin stays the caller's K line: the command must not read it
    try:
        r = subprocess.run(cmd, cwd=os.path.dirname(root), stdin=subprocess.DEVNULL, stdout=sys.stderr, check=False)
        rc = r.returncode
    except OSError as e:
        print(f"{cmd[0]}: {e}", file=sys.stderr, flush=True)
        rc = 127
    if rc == 0 and os.path.isfile(got):
        shutil.move(got, out)
    shutil.rmtree(d, ignore_errors=True)
    if rc != 0 or not os.path.isfile(out):
        raise RuntimeError(f"the separation elsewhere failed ({rc})")
    return out


def _stem_cache():
    """stem_cache: from the package when it is importable, else the copy shipped next to
    this file (the cloud job's flat folder, as separate.py's _ext)."""
    try:
        from losslesssync.stretch import stem_cache
        return stem_cache
    except ImportError:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "lls_stem_cache", os.path.join(os.path.dirname(os.path.abspath(__file__)), "stem_cache.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _stdin_line() -> str:
    # polled, not a pending readline: that would hold the job's first imports (Windows)
    return next(_stdin_lines(), "").strip()


def _say(word: str) -> None:
    _PROTO.write(word + "\n")
    _PROTO.flush()


def _kernel_cache(model_dir: str):
    # torch.compile's kernels, kept with the models instead of the system temp folder:
    # a cold compile takes ~15 s, a cached one ~5 s
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",
                          os.path.join(os.path.dirname(os.path.abspath(model_dir)), "inductor"))


def separate(src: str, voc_out: str, rest_k_out: str, model: str, model_dir: str, *opts,
             vocals: str | None = None, read_k=_stdin_line, say=_say, cancel: Cancel | None = None,
             keep_model: bool = False):
    """Vocals stem at the source rate and channel count; says "vocals" (on stdout) once it is
    written and the GPU is free again ("cached" before it when the stem came from the stem
    cache, see stem_cache.py). K comes from read_k (a stdin line), sent once the
    sync knows it, usually during the separation:
    the residual src - vocals is then stretched by K into REST_K as the stem comes out of
    the GPU, so little of the stretch is left when the vocals are done. lls-dsp gets the
    residual as it comes even before K (it splits off the attacks meanwhile); opts are its
    stretch options. REST_K "-": the vocals only. vocals: the stem already computed (same rate, channels
    and length as src), used instead of the model. cancel: stops the job (ext serve);
    keep_model: the loaded model stays for the next job of this process."""
    import contextlib
    import queue

    _kernel_cache(model_dir)
    import soundfile as sf
    x, sr = sf.read(src, dtype="float32", always_2d=True)
    n, ch = x.shape

    if rest_k_out == "-":
        # vocals only (verify's copy of the reference): no residual, no ratio on stdin
        class _Drop:
            @staticmethod
            def put(_):
                pass
        rest, writer, abort_mark = _Drop(), None, object()
        err: list = []
    else:
        # the residual's blocks, then None (or abort_mark); the ratio line comes in among them
        rest = queue.Queue()  # type: ignore[assignment]
        threading.Thread(target=lambda: rest.put(read_k()), daemon=True).start()
        err = []
        start, framed = _stretcher(rest_k_out, ch, sr)

        def rest_writer():
            ended = False
            abort = None
            try:
                feed = set_k = None
                if framed:
                    feed, set_k, close, abort = start(None, opts)
                backlog = []
                k = None
                while not (ended and k is not None):
                    blk = rest.get()
                    if blk is abort_mark:
                        ended = True
                        raise RuntimeError("separation failed")
                    if blk is None:
                        ended = True
                    elif isinstance(blk, str):
                        if not blk:
                            raise RuntimeError("no ratio: the caller went away")
                        k = float(blk)
                        if feed is None:
                            feed, set_k, close, abort = start(k, opts)
                            for b in backlog:
                                feed(b)
                            backlog.clear()
                        else:
                            set_k(k)
                    elif feed is None:
                        backlog.append(blk)
                    else:
                        feed(blk)
                close()
            except BaseException as e:       # reported by the main thread
                err.append(e)
                if abort:
                    with contextlib.suppress(Exception):
                        abort()
                while not ended:
                    blk = rest.get()
                    ended = blk is None or blk is abort_mark
        abort_mark = object()
        writer = threading.Thread(target=rest_writer, daemon=True)
        writer.start()
        if cancel is not None:   # stops lls-dsp while it still takes the residual
            cancel.hooks.append(lambda: rest.put(abort_mark))

    held: list = []                      # the GPU locks this job holds

    def release():
        while held:
            lk = held.pop()
            if lk is _GPU:
                lk.release()
            else:
                _gpu_unlock(lk)

    box = [x]                            # _separate drops the source once it is done with it
    del x
    try:
        _separate(box, sr, n, ch, src, voc_out, model, model_dir, vocals, rest, writer,
                  abort_mark, err, say, cancel, keep_model, held, release)
    except BaseException:
        rest.put(abort_mark)             # stops lls-dsp instead of letting it finish
        if writer:
            writer.join()
        raise
    finally:
        release()
    if writer:
        writer.join()
    if err:
        raise err[0]


def _separate(box, sr, n, ch, src, voc_out, model, model_dir, vocals, rest, writer, abort_mark,
              err, say, cancel, keep_model, held, release):
    """separate()'s body once the residual's writer runs: the stem block by block into
    voc_out and src - stem (box holds src's samples) into rest, then "vocals" (after
    release(): the GPU is free)."""
    import contextlib
    import gc
    import shutil
    import tempfile

    import numpy as np
    import soundfile as sf

    stem_cache = _stem_cache()
    x = box.pop()
    tmp_vocals = None
    k = mid = None                       # the stem cache's key and model id (None: off)
    # the stem is rounded to a 24-bit grid whatever the cache does (stem_cache.quantise)
    qg = stem_cache.grid(x) if vocals is None else 2.0
    cacheable = True
    if vocals is None and stem_cache.config():
        mid = stem_cache.model_id(model, model_dir)
        if mid is not None:
            k = stem_cache.key(x, sr, mid)
            if stem_cache.load(k, voc_out, sr, n, ch, lambda: _check(cancel)):
                done = 0                 # the stem is in voc_out: the residual from it
                for v in sf.blocks(voc_out, blocksize=1 << 18, dtype="float32", always_2d=True):
                    _check(cancel)
                    rest.put(x[done:done + len(v)] - v)
                    done += len(v)
                rest.put(None)
                say("cached")
                say("vocals")
                return
    if vocals is None:
        if os.environ.get("LLS_ENV") == "cloud":
            vocals = tmp_vocals = _cloud_vocals(x, sr, model, os.path.abspath(voc_out))
        else:
            block = os.environ.get("LLS_GPU_FALLBACK") != "cloud"
            gpu = None
            # another job of this process on the GPU counts as busy too (fallback: cloud)
            while not _GPU.acquire(timeout=0.5 if block else 0):
                _check(cancel)
                if not block:
                    break
            else:
                held.append(_GPU)
                _check(cancel)
                gpu = _gpu_lock(block=block, cancel=cancel)
            if gpu is None:
                release()
                print("local GPU busy", file=sys.stderr, flush=True)
                vocals = tmp_vocals = _cloud_vocals(x, sr, model, os.path.abspath(voc_out))
            else:
                held.append(gpu)
    if vocals is not None:
        voc = sf.SoundFile(voc_out, "w", sr, ch, subtype="FLOAT", format="RF64")
        done = 0
        try:
            info = sf.info(vocals)
            if info.samplerate != sr or info.frames != n:
                raise RuntimeError(f"vocals stem {vocals}: {info.frames} frames at {info.samplerate} Hz,"
                                   f" the source has {n} at {sr} Hz")
            g = gain24(vocals)
            for v in sf.blocks(vocals, blocksize=1 << 18, dtype="float32", always_2d=True):
                _check(cancel)
                if g != 1.0:
                    v = v * np.float32(g)
                if v.shape[1] != ch:
                    v = v.mean(axis=1, keepdims=True) if ch == 1 else np.repeat(v[:, :1], ch, 1)
                v = v[:n - done]
                if tmp_vocals:
                    v = stem_cache.quantise(v, qg)[0]
                voc.write(v)
                rest.put(x[done:done + len(v)] - v)
                done += len(v)
            if done < n:
                voc.write(np.zeros((n - done, ch), np.float32))
                rest.put(x[done:])
        finally:
            voc.close()
            if tmp_vocals:
                os.remove(tmp_vocals)
        rest.put(None)
        release()
        say("vocals")
        # (no save here: the cloud's checkpoint and audio-separator version are unknown)
        return

    import soxr
    import torch
    from audio_separator.separator import separator as sep_mod
    from scipy import signal

    # fp16 autocast: 1.9x faster on an RTX 4060, 66 dB from the fp32 stem (inaudible)
    tmp = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(voc_out)))  # fallback's stem
    sep, loaded = _model(model, model_dir, tmp, mid, keep_model)
    if getattr(sep.model_instance, "lls_cpu_fallback", False):
        torch.set_num_threads(_CPU_THREADS)   # a model already moved to the CPU (ext serve)
    inst = sep.model_instance
    sep.output_dir = inst.output_dir = tmp   # this job's (the fallback path writes there)
    cfg = inst.model_data_cfgdict
    sr_m = inst.sample_rate
    # the same input as audio-separator's prepare_mix (librosa.load: soxr HQ, mono doubled)
    mix = soxr.resample(x, sr, sr_m, quality="HQ").T
    if mix.shape[0] == 1:
        mix = np.concatenate([mix, mix])
    # and its normalisation to a 0.9 peak, undone on the stem (audio-separator normalises
    # the stem on its own instead, so it no longer matched x when the mix was scaled)
    peak = float(np.abs(mix).max()) if mix.size else 0.0
    thr = inst.normalization_threshold
    scale = thr / peak if peak > thr else 1.0
    mix = torch.from_numpy(np.ascontiguousarray(mix * scale, np.float32))
    length = mix.shape[1]
    own = bool(getattr(inst, "is_roformer", False) and cfg.training.target_instrument
               and inst.pitch_shift == 0
               and not inst._use_model_segment_override(length / sr_m))

    # a model of the music and effects (its target is not the vocals): the stem is what it leaves
    residual = own and cfg.training.target_instrument.lower() != "vocals"

    def blocks():
        """The stem at sr_m, (frames, channels), in order."""
        if not own:
            # other models, or inputs under 10 s: audio-separator's own path, the stem
            # comes whole at the end (normalised by audio-separator, as before streaming)
            files = sep.separate(src)
            v, sr_v = sf.read(os.path.join(tmp, os.path.basename(files[0])),
                              dtype="float32", always_2d=True)
            yield v if sr_v == sr_m else soxr.resample(v, sr_v, sr_m, quality="VHQ")
            return
        # MDXCSeparator.demix's chunking (override_model_segment_size is off)
        hop = getattr(cfg.model, "stft_hop_length", None) or cfg.audio.hop_length
        chunk = int(hop) * (int(cfg.inference.dim_t) - 1)
        # a music model in one pass whatever its yaml says: a second doubles the time for little
        starts = inst._roformer_chunk_starts(length, chunk, chunk // (1 if residual else inst.overlap))
        device = next(inst.model_run.parameters()).device
        window = torch.tensor(signal.windows.hamming(chunk), dtype=torch.float32, device=device)
        acc = torch.zeros((mix.shape[0], chunk), dtype=torch.float32, device=device)
        cnt = torch.zeros(chunk, dtype=torch.float32, device=device)
        dev_type = getattr(inst, "torch_device", device).type
        # Windows drivers page to system RAM (far slower) instead of reporting out of memory:
        # split from the start when the ~1.3 GB (reserved; the default model) the whole batches
        # need on top of the weights would be tight
        if device.type == "cuda" and (torch.cuda.mem_get_info(device)[0]
                                      + torch.cuda.memory_reserved(device)
                                      - torch.cuda.memory_allocated(device)) < 1.8 * 2**30:
            if _split_transformers(inst, torch):
                print("little GPU memory free: separating in smaller parts",
                      file=sys.stderr, flush=True)
        amp = (torch.autocast(dev_type)
               if sep.effective_precision == sep_mod.AUTOCAST and dev_type != "privateuseone"
               else contextlib.nullcontext())
        with torch.no_grad(), amp:
            # MDXCSeparator.demix's overlap-add, handing on each stretch of the stem as
            # soon as no later chunk reaches it
            for i, s in enumerate(starts):
                _check(cancel)
                part = mix[:, s:s + chunk]
                y = None
                try:
                    y = _run_chunk(inst, part.to(device))
                except (torch.OutOfMemoryError, RuntimeError) as oom:
                    if device.type == "cpu" or "out of memory" not in str(oom).lower():
                        raise
                # the retries: out of the except, its traceback holds GPU memory
                if (y is None and device.type in ("cuda", "xpu", "mps")
                        and _split_transformers(inst, torch)):
                    print("GPU out of memory: separating in smaller parts",
                          file=sys.stderr, flush=True)
                    gc.collect()
                    getattr(torch, device.type).empty_cache()
                    try:
                        y = _run_chunk(inst, part.to(device))
                    except (torch.OutOfMemoryError, RuntimeError) as oom:
                        if "out of memory" not in str(oom).lower():
                            raise
                if y is None:
                    # a GPU with too little memory (or taken by something else): the rest
                    # of the stem on the CPU, slow but it finishes; the model stays there
                    # for this process (ext serve's next jobs too)
                    print("GPU out of memory: the rest of the separation runs on the CPU (slow)",
                          file=sys.stderr, flush=True)
                    device = _model_to_cpu(inst, torch)
                    window, acc, cnt = window.cpu(), acc.cpu(), cnt.cpu()
                    y = inst._run_roformer_model(part.to(device))
                y = y.reshape(-1, y.shape[-2], y.shape[-1])[0].float()
                m = min(part.shape[-1], y.shape[-1], chunk)
                acc[:, :m] += y[:, :m] * window[:m]
                cnt[:m] += window[:m]
                e = (starts[i + 1] if i + 1 < len(starts) else length) - s
                v = (acc[:, :e] / cnt[:e].clamp(min=1e-10)).T.cpu().numpy()
                if residual:
                    # (nothing where the model gave nothing: the last samples of a short input)
                    v = np.where(cnt[:e, None].cpu().numpy() > 0, mix[:, s:s + e].T.numpy() - v, 0)
                v = v / scale
                acc[:, :chunk - e] = acc[:, e:].clone()
                acc[:, chunk - e:] = 0
                cnt[:chunk - e] = cnt[e:].clone()
                cnt[chunk - e:] = 0
                yield v

    rs = soxr.ResampleStream(sr_m, sr, ch, dtype="float32", quality="VHQ")
    voc = sf.SoundFile(voc_out, "w", sr, ch, subtype="FLOAT", format="RF64")
    done = 0                             # output frames written

    def emit(v, last=False):
        nonlocal done, cacheable
        if v.shape[1] != ch:
            v = v.mean(axis=1, keepdims=True) if ch == 1 else np.repeat(v[:, :1], ch, 1)
        v = rs.resample_chunk(np.ascontiguousarray(v, np.float32), last=last)[:n - done]
        if last and done + len(v) < n:
            v = np.concatenate([v, np.zeros((n - done - len(v), ch), np.float32)])
        v, ok = stem_cache.quantise(v, qg)
        cacheable = cacheable and ok
        voc.write(v)
        rest.put(x[done:done + len(v)] - v)
        done += len(v)

    try:
        for v in blocks():
            emit(v)
        emit(np.zeros((0, ch), np.float32), last=True)
    finally:
        voc.close()
        shutil.rmtree(tmp, ignore_errors=True)
    rest.put(None)
    del x, mix, inst, sep
    # free the VRAM now: the next episode's separation starts on "vocals" below,
    # while this job may still be finishing the residual's stretch (ext serve keeps
    # only the model's weights)
    gc.collect()
    if torch.cuda.is_available():        # NVIDIA, and AMD through ROCm
        torch.cuda.empty_cache()
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
    release()
    say("vocals")
    if k is not None and loaded == mid and cacheable:
        stem_cache.save(k, voc_out, qg, lambda: _check(cancel))


def _model(model, model_dir, tmp, mid, keep_model):
    """(Separator with the model loaded, the model id it was loaded as, None when it is not
    mid): kept from an earlier job of this process, or loaded now."""
    import gc
    import logging
    from importlib.util import find_spec

    import torch
    from audio_separator.separator import Separator
    # the GPU does the work: more CPU threads only spin (T05E01: 1.9 cores -> 0.75, same
    # wall time), and in a batch they slow the previous episode's stretch down
    global _CPU_THREADS
    if _CPU_THREADS is None:
        _CPU_THREADS = torch.get_num_threads()   # torch's own default, for a CPU fallback
    torch.set_num_threads(1)

    # onnxruntime-gpu finds the CUDA libraries of torch's nvidia-* wheels (else ONNX models run
    # on the CPU and audio-separator's provider check warns "Failed to load libcurand")
    try:
        import onnxruntime
        if hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
    except (ImportError, OSError):
        pass
    key = (model, os.path.abspath(model_dir))
    sep, loaded = _MODELS.get(key, (None, None))
    if sep is None:
        # bump stem_cache.FORMAT when these settings change the stem
        sep = Separator(output_dir=tmp, output_format="WAV",
                        model_file_dir=model_dir, log_level=logging.WARNING,
                        output_single_stem="Vocals", use_autocast=True,
                        # regional torch.compile of the repeated RoFormer blocks: 2.15x faster
                        # chunks on an RTX 4060, 76 dB from eager; needs Triton (triton-windows,
                        # or the ROCm / XPU torch's own) on CUDA or ROCm, or XPU off Windows
                        # (Inductor's XPU path there needs MSVC)
                        use_torch_compile=find_spec("triton") is not None and (
                            torch.cuda.is_available() or (sys.platform != "win32"
                                                          and hasattr(torch, "xpu")
                                                          and torch.xpu.is_available())),
                        mdxc_params={"segment_size": 256, "override_model_segment_size": False,
                                     "batch_size": 4, "overlap": None, "pitch_shift": 0},
                        # the device: CUDA (NVIDIA, and AMD with a ROCm torch build), else
                        # DirectML (any DX12 GPU) when torch-directml is installed, else CPU
                        use_directml=True)
        # Intel GPUs with a torch XPU build: native, faster than DirectML; audio-separator
        # does not look for them
        if (sep.torch_device.type in ("cpu", "privateuseone") and hasattr(torch, "xpu")
                and torch.xpu.is_available()):
            sep.torch_device = torch.device("xpu")
        print(f"separation device: {sep.torch_device}", file=sys.stderr, flush=True)
        failed = False
        try:
            _load_lean(sep, model, torch)
        except (Exception, SystemExit) as e:   # audio-separator exits on a failed load
            if sep.torch_device.type == "cpu" or (
                    isinstance(e, Exception) and "out of memory" not in str(e).lower()):
                raise
            failed = True                  # handled below: the traceback holds GPU memory
        if failed:
            # the GPU cannot hold the weights (~0.45 GB; audio-separator logs the reason):
            # the whole separation on the CPU, where a bad model file fails again
            print("loading the model on the GPU failed: separating on the CPU (slow)",
                  file=sys.stderr, flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            sep.torch_device = torch.device("cpu")
            sep.load_model(model_filename=model)
        if sep.torch_device.type == "cpu":   # no GPU at all, or one too small
            if getattr(sep.model_instance, "is_roformer", False):
                _model_to_cpu(sep.model_instance, torch)
            else:                            # its model may be no torch module: threads only
                sep.model_instance.lls_cpu_fallback = True
        # the model id as the checkpoint was loaded: a file replaced meanwhile is not saved
        if mid is not None and _stem_cache().model_id(model, model_dir) == mid:
            loaded = mid
        if keep_model:
            _MODELS[key] = (sep, loaded)
    return sep, loaded


def warm(model: str, model_dir: str, tmp_dir: str, cancel: Cancel | None = None):
    """Loads the model ahead of this process's first job (ext serve). Leaves the GPU alone
    where a busy one would send a separation to the cloud."""
    import shutil
    import tempfile
    if os.environ.get("LLS_ENV") == "cloud" or os.environ.get("LLS_GPU_FALLBACK") == "cloud":
        return
    _kernel_cache(model_dir)
    while not _GPU.acquire(timeout=0.5):
        _check(cancel)
    gpu = tmp = None
    try:
        gpu = _gpu_lock(block=True, cancel=cancel)
        tmp = tempfile.mkdtemp(dir=tmp_dir)
        cache = _stem_cache()
        _model(model, model_dir, tmp, cache.model_id(model, model_dir) if cache.config()
               else None, True)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        _gpu_unlock(gpu)
        _GPU.release()


def _load_lean(sep, model, torch):
    """sep.load_model, with a RoFormer for CUDA or XPU loaded on the CPU and moved to the GPU
    by audio-separator afterwards (else checkpoint and model are both there: over 1.5 GB), its
    Linear weights already in fp16 when autocast would cast them anyway: same output (bit for
    bit with the default model), without the fp32 weights next to autocast's fp16 copies (peak
    allocated 2.24 -> 1.40 GB)."""
    try:
        from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
        from audio_separator.separator.execution_policy import AUTOCAST
        from audio_separator.separator.roformer.roformer_loader import RoformerLoader
        load, precision = RoformerLoader.load_model, MDXCSeparator._configure_model_precision
        cast_dtype = torch.get_autocast_dtype
    except (ImportError, AttributeError):    # another audio-separator or torch: its own way
        sep.load_model(model_filename=model)
        return

    def load_on_cpu(self, *args, **kw):
        if str(kw.get("device")).startswith(("cuda", "xpu")):
            kw["device"] = "cpu"
        return load(self, *args, **kw)

    def halve(self, *args, **kw):
        precision(self, *args, **kw)
        dev = self.torch_device.type
        if (dev in ("cuda", "xpu") and self.effective_precision == AUTOCAST
                and cast_dtype(dev) == torch.float16):
            for m in self.model_run.modules():
                if isinstance(m, torch.nn.Linear):
                    m.half()

    RoformerLoader.load_model = load_on_cpu
    MDXCSeparator._configure_model_precision = halve
    try:
        sep.load_model(model_filename=model)
    finally:
        RoformerLoader.load_model = load
        MDXCSeparator._configure_model_precision = precision


def _split_transformers(inst, torch):
    """Makes the RoFormer's transformers take their batch (bands or frames, independent there)
    in 4 parts: same output, peak allocated 1.40 -> 1.09 GB, ~5% slower. Stays for this process; False
    if it was done already."""
    if getattr(inst, "lls_split", False):
        return False

    class Split(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m                   # called as a module: stays compiled

        def forward(self, x):
            return torch.cat([self.m(c) for c in x.chunk(4)])

    for layer in inst.model_run.layers:
        for i, m in enumerate(layer):
            layer[i] = Split(m)
    inst.lls_split = True
    return True


def _run_chunk(inst, part):
    """inst._run_roformer_model, but out of memory reaches the caller: there it would count as
    a failed compile and leave the model uncompiled (~2x slower) for good."""
    try:
        return inst.model_run(part.unsqueeze(0))[0]
    except Exception as e:
        if not getattr(inst, "is_torch_compiled", False) or "out of memory" in str(e).lower():
            raise
    return inst._run_roformer_model(part)


def _model_to_cpu(inst, torch):
    """Moves a loaded RoFormer to the CPU after a GPU out-of-memory: uncompiled (the compiled
    regions were built for the GPU, and a CPU compile needs a C++ compiler), fp32 there
    (autocast on the CPU is bf16, slow). Returns the CPU device."""
    import gc

    from audio_separator.separator.execution_policy import FP32
    if getattr(inst, "is_torch_compiled", False):
        inst._disable_model_compilation()
    cpu = torch.device("cpu")
    inst.model_run.to(cpu).float()       # _load_lean's Linears are fp16
    inst.torch_device = cpu
    inst.lls_cpu_fallback = True
    inst.effective_precision = FP32
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
    torch.set_num_threads(_CPU_THREADS or os.cpu_count() or 4)   # the CPU does the work now
    return cpu


def _stdin_lines():
    """stdin's lines. On Windows without ever leaving a read pending: while one waits on
    the pipe, loading a DLL in another thread (numpy's, a job's first import) blocks until
    the read returns, so the pipe is polled and read only when it holds data."""
    if sys.platform != "win32":
        yield from sys.stdin
        return
    import _winapi
    import msvcrt
    import time
    fd = sys.stdin.fileno()
    h = msvcrt.get_osfhandle(fd)
    buf = b""
    while True:
        try:
            avail = _winapi.PeekNamedPipe(h, 0)[0]
        except OSError:                  # the writer closed its end
            break
        if not avail:
            time.sleep(0.02)
            continue
        buf += os.read(fd, avail)
        *lines, buf = buf.split(b"\n")
        for line in lines:
            yield line.decode() + "\n"
    if buf:
        yield buf.decode()


def serve():
    """Separation jobs for a whole batch in one process, so the model is loaded and its
    torch.compile warmed up once (each separate process paid ~12 s on an RTX 4060).
    stdin lines: "job ID JSON" (JSON: separate's argument list, "--vocals FILE" first as on
    the command line; ["--warm", MODEL, DIR, TMP] only loads the model), "k ID K" (the job's
    ratio), "cancel ID"; EOF cancels what is left.
    stdout lines: "cached ID" (the stem is from the stem cache), "vocals ID" (as
    separate says it), then "done ID" or "fail ID JSON" (the error). Jobs run in threads;
    the GPU part of one at a time (_GPU)."""
    import json
    import queue
    import signal
    import traceback
    # the parent ends it (cancel, EOF): a console Ctrl+C reaching this process too would
    # stop it reading stdin while its jobs keep running, and the parent waits minutes.
    # A handler, not SIG_IGN: an ignored SIGINT would be inherited by its children
    signal.signal(signal.SIGINT, lambda *_: None)
    out = threading.Lock()
    jobs: dict[str, tuple[queue.Queue, Cancel]] = {}
    threads: list[threading.Thread] = []

    def say(line: str):
        with out:
            _PROTO.write(line + "\n")
            _PROTO.flush()

    def run(jid: str, args: list, kq: queue.Queue, cancel: Cancel):
        try:
            vocals = None
            if args[:1] == ["--vocals"]:
                vocals, args = args[1], args[2:]
            if args[:1] == ["--warm"]:
                warm(args[1], args[2], args[3], cancel)
            else:
                turn = args[2] == "-"
                while turn and not _TURN.acquire(timeout=0.5):
                    _check(cancel)
                try:
                    separate(*args, vocals=vocals, read_k=kq.get,
                             say=lambda w: say(f"{w} {jid}"), cancel=cancel, keep_model=True)
                finally:
                    if turn:
                        _TURN.release()
            say(f"done {jid}")
        except BaseException as e:
            print(f"job {jid}:", file=sys.stderr, flush=True)
            traceback.print_exc()
            say(f"fail {jid} {json.dumps(f'{type(e).__name__}: {e}')}")
        finally:
            jobs.pop(jid, None)
            kq.put("")                   # a ratio reader still waiting stops

    for line in _stdin_lines():
        cmd, jid, *rest = line.rstrip("\r\n").split(" ", 2)
        if cmd == "job":
            kq: queue.Queue = queue.Queue()
            jobs[jid] = (kq, Cancel())
            t = threading.Thread(target=run, args=(jid, json.loads(rest[0]), kq, jobs[jid][1]))
            threads.append(t)
            t.start()
        elif jid in jobs:
            kq, cancel = jobs[jid]
            if cmd == "k":
                kq.put(rest[0].strip())
            elif cmd == "cancel":
                cancel.set()
                kq.put("")               # a job still waiting for its ratio stops too
    for kq, cancel in list(jobs.values()):
        cancel.set()
        kq.put("")
    for t in threads:
        t.join()


_PROTO = sys.stdout

if __name__ == "__main__":
    # stdout carries the protocol; anything the libraries print goes to stderr
    _PROTO = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    cmd, *a = sys.argv[1:]
    try:
        import soundfile  # noqa: F401 - the program's own Python has none of the helper's packages
    except ImportError:
        from losslesssync import CMD
        sys.exit(f"separating the voice needs `{CMD} setup --stems` first")
    if cmd == "stretch":
        stretch(a[0], a[1], float(a[2]))
    elif cmd == "separate":
        if a[0] == "--vocals":
            separate(*a[2:], vocals=a[1])
        else:
            separate(*a)
    elif cmd == "serve":
        serve()
    else:
        sys.exit(f"unknown command {cmd}")
