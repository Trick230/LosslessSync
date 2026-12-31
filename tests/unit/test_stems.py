"""Voice separation and its cache."""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from losslesssync.app.cli import _gb
from losslesssync.audio.wavio import WavWriter, read_info
from losslesssync.stretch import ext, stem_cache, stems


class FakeJob:
    """A separator that returns its input as the vocals."""
    def __init__(self, raw, voc):
        self.raw, self.voc = raw, voc

    def expect(self, line):
        import shutil
        shutil.copyfile(self.raw, self.voc)

    def wait(self):
        pass

    def kill(self):
        pass


class SeparateSpans(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.old = stems._job
        stems._job = lambda opt, tmp, name, cmd, raw, voc, *a: FakeJob(raw, voc)
        self.opt = types.SimpleNamespace(keep_temp=False, sep_model="m", sep_model_dir="d")
        self.rng = np.random.default_rng(3)

    def tearDown(self):
        stems._job = self.old
        self.dir.cleanup()

    def chunk(self, n):
        return self.rng.standard_normal((n, 2)).astype(np.float32)

    def test_tells_of_a_model_to_download(self):
        said: list = []
        self.opt.sep_model_dir = self.dir.name
        with mock.patch.dict(os.environ):
            os.environ.pop("LLS_ENV", None)
            stems.tell_download(self.opt, said.append)
            open(os.path.join(self.dir.name, "m"), "wb").close()
            stems.tell_download(self.opt, said.append)
        self.assertEqual(len(said), 1)

    def test_dead_helper_says_why(self):
        """Its pipe raised a plain OSError, which no fallback caught."""
        with mock.patch.object(stems, "_cmd", return_value=[
                sys.executable, "-c", "import sys; sys.exit('no soundfile')"]):
            job = stems.Helper(self.opt, self.dir.name, "h")
        job.p.wait()
        with self.assertRaisesRegex(RuntimeError, "no soundfile"):
            job.send("1.04")
        job.kill()

    def test_split(self):
        for pad in (False, True):
            chunks = []
            for n in (1000, 2500, 700):
                if pad:
                    chunks.append(np.zeros((300, 2), np.float32))
                chunks.append(self.chunk(n))
            out = stems.separate_spans(chunks, 1000, 3, self.dir.name, self.opt, "t")
            self.assertEqual(len(out), len(chunks))
            for a, b in zip(chunks, out):
                np.testing.assert_array_equal(a, b)

    def test_remove_vocals_with_extra(self):
        info_path = os.path.join(self.dir.name, "fill.wav")
        x = self.chunk(20000)
        w = WavWriter(info_path, len(x), 2, 1000, 3)
        w.write(x)
        w.close()
        extra = [self.chunk(1500), self.chunk(900)]
        got: list = []
        self.assertTrue(stems.remove_vocals(info_path, [(100, 3000), (8000, 9000)],
                                            self.dir.name, self.opt, lambda m: None, extra, got))
        self.assertEqual(len(got), 2)
        for a, b in zip(extra, got):
            np.testing.assert_array_equal(a, b)
        y = read_info(info_path).memmap()
        np.testing.assert_array_equal(y[100:3000], 0)
        np.testing.assert_array_equal(y[8000:9000], 0)
        np.testing.assert_array_equal(y[3000:8000], x[3000:8000])


class StemCache(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(stem_cache, "MIN_FREE", 0)
        patch.start()
        self.addCleanup(patch.stop)
        self.dir = tempfile.TemporaryDirectory()
        self.env = {k: os.environ.pop(k, None) for k in ("LLS_STEM_CACHE_GB", "LLS_STEM_CACHE_DIR")}
        os.environ["LLS_STEM_CACHE_DIR"] = self.dir.name
        os.environ["LLS_STEM_CACHE_GB"] = "1"

    def tearDown(self):
        for k, v in self.env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
        self.dir.cleanup()

    def entry(self, i, size, age):
        path = os.path.join(self.dir.name, f"{i:064x}.flac")
        with open(path, "wb") as f:
            f.write(b"x" * size)
        t = 1_000_000 - age
        os.utime(path, (t, t))
        return path

    def test_key(self):
        x = np.random.default_rng(1).standard_normal((1000, 2)).astype(np.float32)
        k = stem_cache.key(x, 44100, "m")
        self.assertRegex(k, r"[0-9a-f]{64}")
        self.assertEqual(k, stem_cache.key(x.copy(), 44100, "m"))
        y = x.copy()
        y[500, 1] += 1e-3
        self.assertNotEqual(k, stem_cache.key(y, 44100, "m"))
        self.assertNotEqual(k, stem_cache.key(x, 48000, "m"))
        self.assertNotEqual(k, stem_cache.key(x, 44100, "m2"))
        self.assertNotEqual(k, stem_cache.key(x[:, :1].copy(), 44100, "m"))

    def test_off(self):
        for gb in ("0", "nan", "-1", "inf", "x", ""):
            os.environ["LLS_STEM_CACHE_GB"] = gb
            self.assertIsNone(stem_cache.config(), gb)
        os.environ["LLS_STEM_CACHE_GB"] = "1"
        self.assertEqual(stem_cache.config(), (self.dir.name, 2**30))
        del os.environ["LLS_STEM_CACHE_DIR"]
        self.assertIsNone(stem_cache.config())

    def test_env_off_through_stems(self):
        opt = types.SimpleNamespace(stem_cache_gb=0)
        for gb in (0, float("nan"), -1.0):
            opt.stem_cache_gb = gb
            env = stems._env(opt)           # an inherited value never turns it on
            self.assertNotIn("LLS_STEM_CACHE_GB", env)
            self.assertNotIn("LLS_STEM_CACHE_DIR", env)
        opt.stem_cache_gb = 2.5
        with mock.patch.dict(os.environ):
            os.environ.pop("LLS_ENV", None)
            env = stems._env(opt)
        self.assertEqual(float(env["LLS_STEM_CACHE_GB"]), 2.5)
        self.assertTrue(env["LLS_STEM_CACHE_DIR"].endswith("stem-cache"))
        with mock.patch.dict(os.environ):
            os.environ["LLS_ENV"] = "cloud"
            self.assertNotIn("LLS_STEM_CACHE_GB", stems._env(opt))

    def test_expect_cached(self):
        import io
        h = object.__new__(stems.Helper)
        h.cached, h.cmd = False, []
        h.p = types.SimpleNamespace(stdout=io.StringIO("cached\nvocals\n"))
        h.expect("vocals")
        self.assertTrue(h.cached)
        j = stems.ServerJob(types.SimpleNamespace(cmd=[]), "1", [])
        j.got("cached", "")
        j.got("vocals", "")
        j.expect("vocals")
        self.assertTrue(j.cached)

    def test_out_of_range_flagged(self):
        x = np.array([[0.5, -0.5], [7.0, 0.0]], np.float32)
        v, ok = stem_cache.quantise(x, 2.0)
        self.assertFalse(ok)
        self.assertIs(v, x)
        q, ok = stem_cache.quantise(np.array([[-1e-9, 0.0]], np.float32), 2.0)
        self.assertTrue(ok)
        self.assertFalse(np.signbit(q).any())

    def test_cache_hit_cancel_and_save(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("soundfile")
        x = np.random.default_rng(6).uniform(-.5, .5, (30000, 2)).astype(np.float32)
        q = stem_cache.quantise(x, 2.0)[0]
        voc = os.path.join(self.dir.name, "voc.wav")
        sf.write(voc, q, 44100, subtype="FLOAT")

        def cancel():
            raise RuntimeError("cancelled")

        k = f"{10:064x}"
        stem_cache.save(k, voc, 2.0, cancel)
        # a cancel in save is swallowed and leaves no .part (nor an entry)
        self.assertFalse([f for f in os.listdir(self.dir.name) if f.endswith((".part", ".flac"))])
        stem_cache.save(k, voc, 2.0)
        path = os.path.join(self.dir.name, k + ".flac")
        os.utime(path, (1000, 1000))
        out = os.path.join(self.dir.name, "out.wav")
        with self.assertRaises(RuntimeError):
            stem_cache.load(k, out, 44100, 30000, 2, cancel)
        self.assertTrue(os.path.exists(path))
        self.assertEqual(os.stat(path).st_mtime, 1000)
        self.assertTrue(stem_cache.load(k, out, 44100, 30000, 2))
        self.assertGreater(os.stat(path).st_mtime, 1000)

    def test_cli_gb(self):
        import argparse
        self.assertEqual(_gb("0"), 0.0)
        self.assertEqual(_gb("2.5"), 2.5)
        for bad in ("nan", "-1", "inf", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                _gb(bad)

    def test_evict(self):
        old, mid, new = self.entry(1, 100, 30), self.entry(2, 100, 20), self.entry(3, 100, 10)
        foreign = os.path.join(self.dir.name, "notes.txt")
        near = os.path.join(self.dir.name, "0" * 63 + ".flac")
        near2 = os.path.join(self.dir.name, f"{4:064x}.flac.bak")
        for p in (foreign, near, near2):
            with open(p, "wb") as f:
                f.write(b"x" * 1000)
            os.utime(p, (1, 1))
        sub = os.path.join(self.dir.name, f"{5:064x}.flac")
        os.mkdir(sub)
        link = os.path.join(self.dir.name, f"{6:064x}.flac")
        try:
            os.symlink(foreign, link)
        except (OSError, NotImplementedError):
            link = None
        stem_cache.evict(self.dir.name, 150)
        self.assertFalse(os.path.exists(old) or os.path.exists(mid))
        self.assertTrue(os.path.exists(new))
        for p in (foreign, near, near2, sub):
            self.assertTrue(os.path.exists(p), p)
        if link:
            self.assertTrue(os.path.islink(link))
            self.assertTrue(os.path.exists(foreign))

    def test_evict_keep_and_parts(self):
        a, b = self.entry(1, 100, 30), self.entry(2, 100, 10)
        part = os.path.join(self.dir.name, f"{1:064x}.1.2.part")
        fresh = os.path.join(self.dir.name, f"{2:064x}.1.2.part")
        other = os.path.join(self.dir.name, "x.part")
        for p in (part, fresh, other):
            with open(p, "wb") as f:
                f.write(b"x")
        os.utime(part, (1, 1))
        os.utime(other, (1, 1))
        stem_cache.evict(self.dir.name, 0, os.path.basename(a))
        self.assertTrue(os.path.exists(a))
        self.assertFalse(os.path.exists(b))
        self.assertFalse(os.path.exists(part))
        self.assertTrue(os.path.exists(fresh) and os.path.exists(other))

    def test_too_big_evicts_nothing(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("soundfile")
        others = [self.entry(i, 10, 10 * i) for i in (1, 2)]
        os.environ["LLS_STEM_CACHE_GB"] = str(4000 / 2**30)     # 4000 bytes
        voc = os.path.join(self.dir.name, "voc.wav")
        noise = np.random.default_rng(2).uniform(-.5, .5, (20000, 2)).astype(np.float32)
        sf.write(voc, noise, 44100, subtype="FLOAT")
        k = f"{9:064x}"
        stem_cache.save(k, voc, 2.0)
        self.assertEqual(sorted(os.listdir(self.dir.name)),
                         sorted(["voc.wav"] + [os.path.basename(p) for p in others]))

    def test_quantise(self):
        rng = np.random.default_rng(4)
        for peak in (0.5, 1.0, 3.7):
            x = (rng.uniform(-1, 1, (5000, 2)) * peak).astype(np.float32)
            g = stem_cache.grid(x)
            self.assertGreater(g, peak)
            self.assertEqual(np.log2(g), int(np.log2(g)))
            q, ok = stem_cache.quantise(x, g)
            self.assertTrue(ok)
            self.assertLessEqual(float(np.abs(q - x).max()), g * 2.0**-24)
            q2, ok2 = stem_cache.quantise(q, g)
            self.assertTrue(ok2 and np.array_equal(q, q2))
        v = np.array([[g * 2.0, 0.0]], np.float32)
        self.assertFalse(stem_cache.quantise(v, g)[1])
        self.assertFalse(stem_cache.quantise(np.array([[np.nan, 0.0]], np.float32), g)[1])

    def test_save_load_exact(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("soundfile")
        rng = np.random.default_rng(5)
        for peak in (0.4, 2.5):
            x = (rng.uniform(-1, 1, (30000, 2)) * peak).astype(np.float32)
            g = stem_cache.grid(x)
            q, ok = stem_cache.quantise(x * np.float32(0.9), g)
            self.assertTrue(ok)
            voc = os.path.join(self.dir.name, "voc.wav")
            sf.write(voc, q, 44100, subtype="FLOAT")
            k = f"{8:064x}"
            stem_cache.save(k, voc, g)
            out = os.path.join(self.dir.name, "out.wav")
            self.assertTrue(stem_cache.load(k, out, 44100, 30000, 2))
            got, _ = sf.read(out, dtype="float32", always_2d=True)
            self.assertTrue(np.array_equal(got, q))

    def test_roundtrip_and_corrupt(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("soundfile")
        rng = np.random.default_rng(3)
        stem = (rng.uniform(-1, 1, (30000, 2)) * 2.0).astype(np.float32)      # overs: gain 2
        voc = os.path.join(self.dir.name, "voc.wav")
        sf.write(voc, stem, 44100, subtype="FLOAT")
        k = f"{7:064x}"
        stem = stem_cache.quantise(stem, 4.0)[0]
        sf.write(voc, stem, 44100, subtype="FLOAT")
        stem_cache.save(k, voc, 4.0)
        path = os.path.join(self.dir.name, k + ".flac")
        self.assertTrue(os.path.isfile(path))
        out = os.path.join(self.dir.name, "out.wav")
        self.assertFalse(stem_cache.load(k, out, 48000, 30000, 2))     # wrong rate: a miss
        self.assertTrue(stem_cache.load(k, out, 44100, 30000, 2))
        got, _ = sf.read(out, dtype="float32", always_2d=True)
        self.assertTrue(np.array_equal(got, stem))
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) // 2)
        self.assertFalse(stem_cache.load(k, out, 44100, 30000, 2))
        self.assertTrue(os.path.exists(path))
        with open(path, "wb") as f:
            f.write(b"not a flac")
        self.assertFalse(stem_cache.load(k, out, 44100, 30000, 2))
        self.assertTrue(os.path.exists(path))
        self.assertFalse(stem_cache.load("0" * 64, out, 44100, 30000, 2))


class SeparateElsewhere(unittest.TestCase):
    """LLS_SEPARATE_CMD: the voice separated by a command of the user's (ext._cloud_vocals)."""

    def run_cmd(self, code):
        # numpy's file format in place of FLAC: the project's own Python has no soundfile
        with tempfile.TemporaryDirectory(prefix="lls sep ") as d:
            script = os.path.join(d, "my separator.py")
            with open(script, "w") as f:
                f.write(code)
            env = {"LLS_SEPARATE_CMD": f'"{sys.executable}" "{script}" {{in}} --to={{out}} {{model}}'}
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(ext, "write24", lambda p, x, sr: x.tofile(p)), \
                    mock.patch("sys.stderr", sys.__stderr__):
                out = ext._cloud_vocals(np.arange(4.0), 48000, "m odel", os.path.join(d, "v.wav"))
            return np.fromfile(out)

    def test_runs(self):
        got = self.run_cmd("import shutil, sys\nassert sys.argv[3] == 'm odel'\n"
                           "shutil.copy(sys.argv[1], sys.argv[2].removeprefix('--to='))\n")
        self.assertEqual(got.tolist(), [0, 1, 2, 3])

    def test_failure(self):
        for code in ("raise SystemExit(3)", "pass"):   # an error, and no stem written
            with self.assertRaises(RuntimeError):
                self.run_cmd(code)
