"""Separated vocal stems kept on disk (24-bit FLAC), so repeating an episode with other options
skips the GPU. Used by ext.py's separation; stdlib only at import (numpy and soundfile come
in inside the functions: the main venv may lack soundfile).

LLS_STEM_CACHE_GB (limit) and LLS_STEM_CACHE_DIR set it up; absent, unparsable, non-finite or
<= 0 means off: no read, no write, no eviction. An entry is `<key>.flac`, the key a sha256 of
FORMAT, the source's samples and the model's identity. Least recently used entries (by mtime,
which a hit refreshes) are deleted above the limit. A bad entry is a miss, never deleted
except by that eviction."""
from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import stat
import sys
import threading
import time

# part of every key: bump it when the separation's settings (ext.py) change the stem
FORMAT = 3
BLOCK = 1 << 18
MIN_FREE = 5 * 2**30               # a save leaves this much of the disk free
STALE_S = 24 * 3600                # an abandoned .part of ours older than this is removed
_ENTRY = re.compile(r"[0-9a-f]{64}\.flac")


def is_entry(name: str) -> bool:
    return _ENTRY.fullmatch(name) is not None

_PART = re.compile(r"[0-9a-f]{64}\.[0-9]+\.[0-9]+\.part")


def config() -> tuple[str, int] | None:
    """(cache dir, limit in bytes), or None when the cache is off."""
    d = os.environ.get("LLS_STEM_CACHE_DIR", "")
    try:
        gb = float(os.environ.get("LLS_STEM_CACHE_GB", ""))
    except ValueError:
        return None
    if not d or not math.isfinite(gb) or gb <= 0:
        return None
    return d, int(gb * 2**30)


def model_id(model: str, model_dir: str) -> str | None:
    """The checkpoint's name, size and mtime and audio-separator's version; None when the
    checkpoint is not there (yet)."""
    try:
        st = os.stat(os.path.join(model_dir, model))
    except OSError:
        return None
    try:
        from importlib.metadata import version
        ver = version("audio-separator")
    except Exception:                    # not installed (the stem comes from elsewhere)
        ver = ""
    return f"{model}|{st.st_size}|{st.st_mtime_ns}|{ver}"


def key(x, sr: int, mid: str) -> str:
    """64 hex digits for the source x (frames, channels) float32 and the model id."""
    import numpy as np
    a = np.ascontiguousarray(x, np.float32)
    h = hashlib.sha256()
    h.update(f"{FORMAT}|{sr}|{a.shape[1]}|{a.shape[0]}|{mid}|".encode())
    h.update(memoryview(a.reshape(-1)).cast("B"))
    return h.hexdigest()


def grid(x) -> float:
    """The stem's quantisation range g (a power of two, so exact in float32), from the
    source's peak: the stem's samples are multiples of g / 2**23."""
    peak = max(float(x.max()), -float(x.min())) if x.size else 0.0
    if not math.isfinite(peak):
        return 2.0
    return 2.0 * 2.0 ** math.ceil(math.log2(max(1.0, peak)))


def quantise(v, g: float):
    """(v rounded to the 24-bit grid of range g, True): float32, exact, so a stem kept as
    24-bit FLAC comes back as the very same samples. Why the stem is rounded at all: the
    rest's stretch turns a 1e-7 difference in the stem into an audibly equivalent but
    different output, so a cached stem must be exactly the first one. A block with a sample
    out of range (or not finite) is returned as it is with False: not cacheable."""
    import numpy as np
    t = v * np.float32(2**23 / g)
    if not np.isfinite(t).all():
        return v, False
    k = np.rint(t)
    if k.size and np.abs(k).max() > 2**23 - 1:
        return v, False
    return k * np.float32(g / 2**23) + np.float32(0.0), True     # + 0.0: no -0.0


def load(k: str, voc_out: str, sr: int, n: int, ch: int, check=None) -> bool:
    """The entry decoded into voc_out (float RF64, as ext.py writes it). False on any
    failure (voc_out is then rewritten by the separation); the entry is never deleted here.
    check() raises to cancel: that propagates."""
    cfg = config()
    if cfg is None:
        return False
    path = os.path.join(cfg[0], k + ".flac")
    cancelled: list = []

    def chk():
        if check is not None:
            try:
                check()
            except BaseException as e:
                cancelled.append(e)
                raise

    try:
        import numpy as np
        import soundfile as sf
        with sf.SoundFile(path) as f:
            if f.samplerate != sr or f.channels != ch or f.frames != n:
                return False
            c = f.comment or ""
            g = float(c.split("=", 1)[1]) if c.startswith("lls_gain=") else 1.0
            if not math.isfinite(g) or g <= 0:
                return False
            done = 0
            with sf.SoundFile(voc_out, "w", sr, ch, subtype="FLOAT", format="RF64") as out:
                while done < n:
                    chk()
                    v = f.read(min(BLOCK, n - done), dtype="int32", always_2d=True)
                    if not len(v):
                        break
                    out.write((v >> 8).astype(np.float32) * np.float32(g / 2**23))
                    done += len(v)
        if done != n:
            return False
    except Exception:
        if cancelled:
            raise cancelled[0] from None
        return False
    finally:
        cancelled.clear()              # the exception's traceback must not keep us alive
    try:
        os.utime(path)
    except OSError:
        pass
    return True


def save(k: str, voc_out: str, g: float, check=None) -> None:
    """Keeps the finished stem voc_out (float, quantised on the grid of range g) as the
    entry k, then evicts. Never raises an Exception: a failed save only costs the next run the GPU."""
    cfg = config()
    if cfg is None:
        return
    d, limit = cfg
    tmp = os.path.join(d, f"{k}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        try:
            os.makedirs(d, exist_ok=True)
            est = os.path.getsize(voc_out) * 4 // 5      # 24-bit FLAC is under 3/4 of float32
            if shutil.disk_usage(d).free - est < MIN_FREE:
                print("stem cache: not enough free disk space, stem not kept",
                      file=sys.stderr, flush=True)
                return
            import numpy as np
            import soundfile as sf
            with sf.SoundFile(voc_out) as src, sf.SoundFile(
                    tmp, "w", src.samplerate, src.channels, subtype="PCM_24",
                    format="FLAC") as out:
                out.comment = f"lls_gain={g!r}"
                while True:
                    if check is not None:
                        check()
                    v = src.read(BLOCK, dtype="float32", always_2d=True)
                    if not len(v):
                        break
                    out.write(np.rint(v * np.float32(2**23 / g)).astype(np.int32) << 8)
            if os.path.getsize(tmp) > limit:
                print("stem cache: stem larger than the limit, not kept",
                      file=sys.stderr, flush=True)
            else:
                os.replace(tmp, os.path.join(d, k + ".flac"))
                evict(d, limit, k + ".flac")
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    except Exception as e:
        print(f"stem cache: save failed ({type(e).__name__}: {e})", file=sys.stderr, flush=True)


def evict(d: str, limit: int, keep: str | None = None) -> None:
    """Deletes the oldest entries (`<64 hex>.flac`, plain files) until their total is within
    limit, never `keep`; and our own `.part` files left over a day. Nothing else is touched."""
    entries = []
    stale = []
    total = 0
    now = time.time()
    try:
        with os.scandir(d) as it:
            for e in it:
                entry = is_entry(e.name)
                if not entry and _PART.fullmatch(e.name) is None:
                    continue
                try:
                    st = os.lstat(e.path)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if entry:
                    entries.append((st.st_mtime, e.name, st.st_size, e.path))
                    total += st.st_size
                elif now - st.st_mtime > STALE_S:
                    stale.append(e.path)
    except OSError:
        return
    for p in stale:
        try:
            os.remove(p)
        except OSError:
            pass
    entries.sort()
    for _, name, size, p in entries:
        if total <= limit:
            break
        if name == keep:
            continue
        try:
            os.remove(p)
        except FileNotFoundError:
            total -= size
        except OSError:
            continue
        else:
            total -= size
