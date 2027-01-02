"""Loudness, fill matching and --enhance."""
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from losslesssync.audio.wavio import WavWriter, read_info
from losslesssync.stretch import stems
from losslesssync.sync import bridge, enhance, pipeline
from losslesssync.sync.pipeline import apply_fill_match, fill_base, fill_match, flux_lag, split_point


class Loudness(unittest.TestCase):
    def test_capped_gain_can_be_reported(self):
        """The peak was a numpy float, so "capped" was a numpy bool, which JSON refuses."""
        loud, report = mock.Mock(), {}
        loud.result.return_value = (-14.0, 0.0)
        info = mock.Mock()
        info.memmap.return_value = np.full((100, 2), 0.5, np.float32)
        with mock.patch.object(pipeline.media, "loudness", return_value=(-30.0, 0.0)), \
                mock.patch.object(pipeline.media, "audio_streams", return_value=[None]):
            pipeline.match_loudness(loud, "x.wav", info, [], [], "flac", lambda m: None, report)
        self.assertIs(report["loudness"]["capped"], True)
        json.dumps(report)


class SilentFill(unittest.TestCase):
    def test_silent_from_a_time_on(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.wav")
            w = WavWriter(p, 48000, 2, 48000, 3)
            w.write(np.ones((48000, 2), np.float32))
            w.close()
            pipeline.silence_from(p, 0.5)
            x = np.array(read_info(p).memmap())
        self.assertTrue((x[:24000] == 1).all() and (x[24000:] == 0).all())


class PiecesOfATempoSource(unittest.TestCase):
    """A part at its own speed, in a source whose pitch was already corrected."""
    SR = 48000

    def piece(self, dur, **patch):
        d = tempfile.mkdtemp()
        src = os.path.join(d, "s.wav")
        rng = np.random.default_rng(1)
        x = np.repeat(rng.normal(0, 0.1, (int((dur + 4) * self.SR), 1)), 2, 1).astype(np.float32)
        w = WavWriter(src, len(x), 2, self.SR, 3)
        w.write(x)
        w.close()
        opt = mock.Mock(pitch="auto", keep_engine="auto", keep_temp=False)
        extra = [{"speed": 1.08, "src_start": 1.5, "src_offset": 0.0, "offset": 0.0,
                  "ref_start": 10.0, "ref_end": 10.0 + dur}]
        with mock.patch.object(pipeline.signalsmith, "available", return_value=True), \
                mock.patch.object(pipeline.signalsmith, "stretch", **patch):
            return pipeline.extra_pieces(src, pipeline.media.audio_streams(src)[0], 25 / 24, extra,
                                         "tempo", opt, d, read_info(src), lambda m: None)[0]

    def test_too_short_to_measure_uses_the_analysis_stretch(self):
        p = self.piece(3.0, side_effect=lambda a, b, k: shutil.copy(a, b))
        self.assertTrue(p["src"].path.endswith("_res.wav"))

    def test_failed_signalsmith_uses_rubber_band(self):
        p = self.piece(8.0, side_effect=RuntimeError("no"))
        self.assertTrue(p["src"].path.endswith("piece0.wav"))
        self.assertGreater(p["src"].frames, 8 * self.SR)


class VoicesStretchedApart(unittest.TestCase):
    SR = 48000

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir, self.said = d.name, []
        self.opt = pipeline.Options(keep_engine="stems")
        x = np.random.default_rng(2).normal(0, 0.1, (6 * self.SR, 2)).astype(np.float32)
        self.wav, self.out = (os.path.join(self.dir, n) for n in ("in.wav", "out.wav"))
        w = WavWriter(self.wav, len(x), 2, self.SR, 3)
        w.write(x)
        w.close()

    def run_it(self, separate):
        """The stretchers' calls, both replaced by plain resampling."""
        calls = []

        def plain(name):
            def stretch(a, b, k, *tol):
                calls.append((name, os.path.basename(a)))
                pipeline.media.resample_speed(a, b, k, self.SR)
            return stretch
        with mock.patch.object(pipeline.stems, "separate_spans", separate), \
                mock.patch.object(pipeline.stems, "tell_download"), \
                mock.patch.object(pipeline.wsola, "stretch", plain("wsola")), \
                mock.patch.object(pipeline.signalsmith, "stretch", plain("smith")):
            pipeline.stretcher(self.dir, self.opt, "t", self.said.append)(self.wav, self.out, 1.04)
        return calls

    def test_each_part_to_its_stretcher(self):
        def half(chunks, *a, then=None):
            return then([np.asarray(c) * 0.25 for c in chunks])
        self.assertEqual(self.run_it(half),
                         [("wsola", "t_voc.wav"), ("smith", "t_rest.wav")])
        whole = os.path.join(self.dir, "whole.wav")
        pipeline.media.resample_speed(self.wav, whole, 1.04, self.SR)
        a, b = (np.array(read_info(p).memmap()) for p in (whole, self.out))
        self.assertEqual(len(b), round(6 * self.SR * 1.04))
        n = min(len(a), len(b))
        self.assertLess(np.abs(a[:n] - b[:n]).max(), 1e-3)          # the two add back, in time
        self.assertEqual(sorted(os.listdir(self.dir)), ["in.wav", "out.wav", "whole.wav"])

    def test_failed_separation_stretches_the_whole(self):
        def fail(*a, then=None):
            raise RuntimeError("no GPU")
        self.assertEqual(self.run_it(fail), [("smith", "in.wav")])
        self.assertIn("no GPU", self.said[0])

    def test_only_with_the_stems_engine(self):
        with mock.patch.object(pipeline.signalsmith, "available", return_value=True):
            self.assertTrue(pipeline.splits_voice(self.opt, 2))
            self.assertFalse(pipeline.splits_voice(self.opt, 6))
            self.opt.keep_engine = "signalsmith"
            self.assertFalse(pipeline.splits_voice(self.opt, 2))


class FillMatch(unittest.TestCase):
    SR = 48000

    def wavs(self, dub, ref):
        d = tempfile.mkdtemp()
        for name, x in (("d.wav", dub), ("r.wav", ref)):
            w = WavWriter(os.path.join(d, name), len(x), 1, self.SR, 4)
            w.write(x.astype(np.float32))
            w.close()
        return os.path.join(d, "d.wav"), os.path.join(d, "r.wav")

    def music(self, n, seed=0):
        """Noise with a rhythm of bursts."""
        rng = np.random.default_rng(seed)
        env = np.zeros(n)
        for a in range(0, n - 4800, 7000 + int(rng.integers(0, 3000))):
            env[a:a + 2400] = 1.0
        return (env * rng.standard_normal(n))[:, None]

    def test_lag(self):
        x = self.music(3 * self.SR)
        late = np.roll(x, int(0.015 * self.SR), axis=0)           # the dub 15 ms later
        self.assertAlmostEqual(flux_lag(late, x, self.SR) / self.SR, 0.015, delta=0.003)
        self.assertAlmostEqual(flux_lag(x, late, self.SR) / self.SR, -0.015, delta=0.003)
        self.assertEqual(flux_lag(self.music(3 * self.SR, 1), x, self.SR), 0)     # no peak

    def pieces(self):
        return [{"start": 0.0, "end": 8.0, "offset": 0.0}, {"start": 11.0, "end": 19.0, "offset": 0.0}]

    def run_match(self, dub_p, dub_q, ref_p, ref_q, pieces=None):
        n = 20 * self.SR
        dub, ref = np.zeros((n, 1)), np.zeros((n, 1))
        dub[:8 * self.SR], dub[11 * self.SR:19 * self.SR] = dub_p, dub_q
        ref[:8 * self.SR], ref[11 * self.SR:19 * self.SR] = ref_p, ref_q
        d, r = self.wavs(dub, ref)
        return fill_match(pieces or self.pieces(), n, read_info(d), r, 1.0, 300)

    def test_per_side_gain(self):
        a, b = self.music(8 * self.SR, 1), self.music(8 * self.SR, 2)
        m = self.run_match(a * 0.5, b * 2.0, a, b)
        self.assertEqual(len(m), 2)                      # the gap, and the end after the last piece
        self.assertAlmostEqual(20 * np.log10(m[0]["gp"]), -6.0, places=3)     # clamped
        self.assertAlmostEqual(20 * np.log10(m[0]["gq"]), 6.0, places=3)
        self.assertEqual((m[0]["lag_p"], m[0]["lag_q"]), (0, 0))
        m = self.run_match(a * 0.7, b * 1.4, a, b)
        self.assertAlmostEqual(20 * np.log10(m[0]["gp"]), -3.10, places=1)
        self.assertAlmostEqual(20 * np.log10(m[0]["gq"]), 2.92, places=1)

    def test_spread_side_rejected(self):
        a, b = self.music(8 * self.SR, 1), self.music(8 * self.SR, 2)
        wild = a.copy()
        wild[int(6.5 * self.SR):] *= 4.0               # 0 dB then +12 dB over the window
        m = self.run_match(wild, b * 0.7, a, b)
        self.assertAlmostEqual(20 * np.log10(m[0]["gp"]), -3.10, places=1)    # takes q's

    def test_clamp_one_side_missing(self):
        a, b = self.music(8 * self.SR, 1), self.music(8 * self.SR, 2)
        m = self.run_match(a * 0.5, np.zeros_like(b), a, b)           # silent dub after the gap
        self.assertAlmostEqual(20 * np.log10(m[0]["gq"]), -6.0, places=3)    # takes p's
        m = self.run_match(a * 8, b, a * 0.05, b)
        self.assertAlmostEqual(20 * np.log10(m[0]["gp"]), 6.0, places=3)
        n = 20 * self.SR
        d, r = self.wavs(np.ones((n, 1)), np.ones((n, 1)))
        m = fill_match([{"start": 0.0, "end": 0.6, "offset": 0.0}], n, read_info(d), r, 1.0, 300)
        self.assertEqual((m[0]["gp"], m[0]["gq"]), (1.0, 1.0))

    def test_lag_per_side(self):
        a, b = self.music(8 * self.SR, 1), self.music(8 * self.SR, 2)
        k = int(0.015 * self.SR)
        m = self.run_match(a, np.roll(b, k, axis=0), a, b)
        self.assertEqual(m[0]["lag_p"], 0)
        self.assertAlmostEqual(m[0]["lag_q"] / self.SR, 0.015, delta=0.003)

    def test_small_lag_is_zero(self):
        x = self.music(3 * self.SR)
        self.assertEqual(flux_lag(np.roll(x, int(0.004 * self.SR), axis=0), x, self.SR), 0)

    def test_split_and_apply(self):
        sr = self.SR
        seg = np.ones((sr, 1), np.float32)
        self.assertIsNone(split_point(seg, sr))
        seg[10000:30000] = 0                                   # 417 ms of silence
        self.assertAlmostEqual(split_point(seg, sr), 20000, delta=500)
        # apply: no silence -> one version, the gain ramping from gp to gq over the gap
        n = 2 * sr
        mt = self.apply(np.ones((n, 1), np.float32), 1.0, 0.5, sr)
        y, m = mt
        self.assertIsNone(m["split"])
        self.assertAlmostEqual(float(y[sr // 2 - 100]), 1.0, places=5)
        self.assertAlmostEqual(float(y[3 * sr // 2 + 100]), 0.5, places=5)
        self.assertAlmostEqual(float(y[sr]), 0.75, delta=0.01)
        self.assertEqual(float(y[0]), 1.0)
        # with a silence: a step at its middle, cross-faded
        x = np.ones((n, 1), np.float32)
        x[sr - 6000:sr + 6000] = 0
        y, m = self.apply(x, 1.0, 0.5, sr)
        self.assertAlmostEqual(m["split"], sr, delta=500)
        self.assertAlmostEqual(float(y[sr - 8000]), 1.0, places=5)
        self.assertAlmostEqual(float(y[sr + 8000]), 0.5, places=5)

    def apply(self, x, gp, gq, sr, gap=None, base=1.0):
        f = os.path.join(tempfile.mkdtemp(), "f.wav")
        w = WavWriter(f, len(x), 1, sr, 4)
        w.write(x)
        w.close()
        a, b = gap or (sr // 2, 3 * sr // 2)
        mt = [{"a": a, "b": b, "gp": gp, "gq": gq, "lag_p": 0, "lag_q": 0, "base": base,
               "outer": a == 0 or b == len(x)}]
        apply_fill_match(f, mt, sr, 100)
        return np.array(read_info(f).memmap()[:, 0]), mt[0]

    def test_back_to_the_reference_level(self):
        """Next to a dub louder than the reference only the join is raised, not the whole fill."""
        sr = self.SR
        x = np.ones((10 * sr, 1), np.float32)
        y, _ = self.apply(x, 1.0, 1.7, sr, (0, 6 * sr))                    # the track's start
        np.testing.assert_allclose(y[[0, 4 * sr, 5 * sr, 6 * sr]], [1, 1, 1.35, 1.7], atol=1e-3)
        y, _ = self.apply(x, 1.7, 1.0, sr, (4 * sr, 10 * sr))              # its end
        np.testing.assert_allclose(y[[4 * sr, 5 * sr, 6 * sr, 10 * sr - 1]], [1.7, 1.35, 1, 1], atol=1e-3)
        y, _ = self.apply(x, 1.7, 0.5, sr, (2 * sr, 8 * sr))               # a long gap inside
        np.testing.assert_allclose(y[[2 * sr, 5 * sr, 8 * sr]], [1.7, 1, 0.5], atol=1e-3)
        x[5 * sr:6 * sr] = 0                                               # a pause, then a logo
        y, _ = self.apply(x, 1.7, 1.0, sr, (int(4.5 * sr), 10 * sr))
        np.testing.assert_allclose(y[[int(4.5 * sr), 7 * sr, 9 * sr]], [1.7, 1, 1], atol=1e-3)
        y, _ = self.apply(x, 0.6, 0.6, sr, (int(4.5 * sr), 10 * sr), 0.6)  # a track kept quieter
        np.testing.assert_allclose(y[[7 * sr, 9 * sr]], 0.6, atol=1e-3)

    def test_ends_and_base(self):
        a, b = self.music(8 * self.SR, 1), self.music(8 * self.SR, 2)
        m = self.run_match(a * 0.7, b * 1.4, a, b)
        self.assertEqual((m[1]["gq"], m[1]["base"]), (1.0, 1.0))           # nothing after the end
        n = 20 * self.SR
        x = self.music(n, 3)
        d, r = self.wavs(x * 0.5, x)
        self.assertAlmostEqual(fill_base(None, self.pieces(), read_info(d), r, 1.0), 0.5, places=3)
        # a dub 1 s late in its file, a start with no dub, a gain, and no loudness measured
        d, r = self.wavs(np.roll(x, self.SR, axis=0) * 0.5, x)
        late = [{"start": 5.0, "end": 18.0, "offset": -1.0}]
        base = fill_base({"measured": False}, late, read_info(d), r, 0.8)
        self.assertAlmostEqual(base, 0.4, places=3)
        self.assertEqual(fill_base(None, [{**late[0], "src": 1}], read_info(d), r, 0.8), 1.0)
        m = fill_match(late, n, read_info(d), r, 0.8, 300, base)
        self.assertEqual([k["outer"] for k in m], [True, True])
        self.assertEqual((m[0]["gp"], m[1]["gq"]), (base, base))
        self.assertAlmostEqual(m[0]["gq"], 0.4, places=3)
        m = fill_match(late, n, read_info(d), r, 0.8, 300, 0.1)            # +12 dB: clamped around base
        self.assertAlmostEqual(20 * np.log10(m[0]["gq"] / 0.1), 6.0, places=3)
        self.assertEqual([k["outer"] for k in fill_match(self.pieces(), n, read_info(d), r, 1.0, 300)], [False, True])
        loud = {"measured": True, "output_lufs": -26.0, "reference_lufs": -23.0}
        self.assertAlmostEqual(20 * np.log10(fill_base(loud, [], read_info(d), r, 1.0)), -3.0, places=5)


class Enhance(unittest.TestCase):
    """--enhance on synthetic parts (no separation): a dub that already matches is left as it
    is; a TV-like dub (cut at 8 kHz, compressed rest) gets its highs and dynamics back; the
    block size does not change the result."""
    SR = 48000

    def parts(self, tv: bool, dur=40.0):
        rng = np.random.default_rng(5)
        n = int(dur * self.SR)
        t = np.arange(n) / self.SR
        env_db = 8 * np.sin(2 * np.pi * 0.15 * t)                   # the rest's level
        rest = rng.standard_normal((n, 2)) * 0.05 * 10 ** (env_db / 20)[:, None]
        on = (np.floor(t) % 2 == 0)[:, None]                         # speech 1 s on, 1 s off
        voc = rng.standard_normal((n, 2)) * 0.002 * on
        if not tv:
            return (rest + voc).astype(np.float32), voc.astype(np.float32)
        rest_tv = rng.standard_normal((n, 2)) * 0.05 * 10 ** (env_db / 40)[:, None]

        def lowpass(x):
            X = np.fft.rfft(x, axis=0)
            X[np.fft.rfftfreq(n, 1 / self.SR) > 8000] = 0
            return np.fft.irfft(X, n, axis=0)

        voc_tv = lowpass(rng.standard_normal((n, 2)) * 0.002 * on)
        return (lowpass(rest_tv) + voc_tv).astype(np.float32), voc_tv.astype(np.float32)

    def run_process(self, d, r, dv, rv, block=enhance.BLOCK, exclude=()):
        path = os.path.join(tempfile.mkdtemp(), "enh.wav")
        rep = enhance.process(d, r, dv, rv, self.SR, path, 3, exclude, block,
                                lambda m: None, None)
        y = np.array(read_info(path).memmap())
        os.remove(path)
        return y, rep

    @staticmethod
    def band_db(x, sr, lo, hi):
        X = np.abs(np.fft.rfft(x[:, 0])) ** 2
        f = np.fft.rfftfreq(len(x), 1 / sr)
        return 10 * np.log10(X[(f >= lo) & (f < hi)].sum() + 1e-20)

    @staticmethod
    def levels(x, fr):
        m = len(x) // fr
        return 10 * np.log10((x[:m * fr, 0].astype(np.float64) ** 2).reshape(m, fr).mean(axis=1))

    def test_matching_dub_untouched(self):
        r, rv = self.parts(tv=False)
        y, rep = self.run_process(r, r, rv, rv)
        self.assertNotIn("voice_cutoff_hz", rep)
        self.assertNotIn("rest_cutoff_hz", rep)
        self.assertLess(float(np.abs(y - r).max()), 1e-4)

    def test_tv_dub(self):
        r, rv = self.parts(tv=False)
        d, dv = self.parts(tv=True)
        y, rep = self.run_process(d, r, dv, rv)
        self.assertIn("rest_cutoff_hz", rep)
        hi_r, hi_d, hi_y = (self.band_db(x, self.SR, 11000, 20000) for x in (r, d, y))
        self.assertLess(hi_d, hi_r - 60)
        self.assertLess(abs(hi_y - hi_r), 3.0)
        fr = self.SR // 2
        lr, ld, ly = self.levels(r, fr), self.levels(d, fr), self.levels(y, fr)
        self.assertLess(np.polyfit(lr, ld, 1)[0], 0.6)
        self.assertGreater(np.polyfit(lr, ly, 1)[0], 0.85)

    def test_fill_gap_untouched(self):
        r, rv = self.parts(tv=False)
        d, dv = self.parts(tv=True)
        a, b = 10 * self.SR, 20 * self.SR             # a gap: the fill is the reference
        d[a:b], dv[a:b] = r[a:b], rv[a:b]
        y, rep = self.run_process(d, r, dv, rv, exclude=[(a, b)])
        self.assertIn("rest_cutoff_hz", rep)
        m = self.SR // 2                              # past the ramp at the gap's edges
        self.assertLess(float(np.abs(y[a + m:b - m] - d[a + m:b - m]).max()), 1e-4)

    def test_blocks_seamless(self):
        r, rv = self.parts(tv=False, dur=20.0)
        d, dv = self.parts(tv=True, dur=20.0)
        a, _ = self.run_process(d, r, dv, rv)
        b, _ = self.run_process(d, r, dv, rv, block=37 * enhance.HOP)
        self.assertLess(float(np.abs(a - b).max()), 1e-4)

    def run_paired(self, parts, tmp, wait):
        """enhance.run on parts with the reference's pair given, or a function that waits for
        it: the track, the report and the order of the steps."""
        p, seen = {k: os.path.join(tmp, k + ".wav") for k in parts}, []
        for k, x in parts.items():
            w = WavWriter(p[k], len(x), 2, self.SR, 3)
            w.write(x)
            w.close()
        real = enhance.measure_part

        def part(*a):
            seen.append("measured")
            return real(*a)

        def ready():
            seen.append("asked")
            return p["r"], p["rv"]

        with mock.patch.object(enhance, "measure_part", part):
            rep = enhance.run(p["d"], "", None, 1.0, [], tmp, mock.Mock(keep_temp=False),
                              lambda m: None, vocals_wav=p["dv"],
                              ref=ready if wait else (p["r"], p["rv"]))
        return np.array(read_info(p["d"]).memmap()), rep, seen

    def test_waiting_for_the_reference(self):
        """The dub's side measured before the reference's vocals are there gives the same
        track as with both there from the start."""
        r, rv = self.parts(tv=False, dur=20.0)
        d, dv = self.parts(tv=True, dur=20.0)
        parts = {"d": d, "dv": dv, "r": r, "rv": rv}
        with tempfile.TemporaryDirectory() as tmp:
            y0, rep0, seen0 = self.run_paired(parts, tmp, False)
            y1, rep1, seen1 = self.run_paired(parts, tmp, True)
        self.assertEqual((seen0, seen1), (["measured"] * 2, ["measured", "asked", "measured"]))
        self.assertTrue(np.array_equal(y0, y1))
        self.assertEqual(rep0, rep1)


class EarlyVocals(unittest.TestCase):
    """--enhance: the separations started beside the analysis."""

    def test_a_failed_one_is_not_used(self):
        said, job = [], mock.Mock()
        job.result.side_effect = pipeline.media.MediaError("gone")
        self.assertIsNone(pipeline.dub_vocals(job, said.append))
        self.assertIn("WARNING", said[-1])

    def test_a_moved_line_leaves_the_vocals_too(self):
        """Left in the vocals only, the line came back inverted in track - vocals."""
        sr, n = 48000, 48000 * 4
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, x) for x in ("inter.wav", "voc.wav")]
            for p in paths:
                w = WavWriter(p, n, 2, sr, 3)
                w.write(np.full((n, 2), 0.25, np.float32))
                w.close()
            c = {"ref_s": 1.0, "dub_a0": 0, "p_end_inter": sr, "q_start_inter": 2 * sr}
            dub = np.full((n, 2), 0.25, np.float32)
            got = ({"tail": sr, "tail_s": 1.0}, "", True)
            with mock.patch.object(bridge, "decide", return_value=got):
                plan, _ = bridge.prepare([c], [None, dub, None, dub], read_info(paths[0]),
                                         paths[0], mock.Mock(fade_ms=10.0), 1.0, paths[1])
            self.assertEqual(len(plan), 1)
            mix, voc = (np.array(read_info(p).memmap()) for p in paths)
            self.assertLess(float(np.abs(mix[2 * sr:3 * sr]).max()), 1e-6)
            np.testing.assert_array_equal(mix, voc)


class WarmServer(unittest.TestCase):
    def closed(self, *args):
        """Whether close() killed a server whose running jobs have these arguments."""
        s = stems.Server.__new__(stems.Server)
        s.lock, s.p, s.err = threading.Lock(), mock.Mock(), mock.Mock()
        s.jobs = {str(i): mock.Mock(args=[a]) for i, a in enumerate(args)}
        s.close()
        return s.p.kill.called

    def test_only_a_load_is_killed(self):
        self.assertTrue(self.closed("--warm"))
        self.assertFalse(self.closed("--warm", "raw.wav"))
        self.assertFalse(self.closed())


class SharedRest(unittest.TestCase):
    """--verify-deep on the separation --enhance made."""

    def rest(self, early, pitch=1.04):
        sr = pipeline.ANA_SR
        x = np.random.default_rng(3).normal(0, 0.1, 90 * sr).astype(np.float32)
        voc = np.random.default_rng(4).normal(0, 0.1, len(x)).astype(np.float32)
        ref16 = x + voc
        tracks = {"mix": np.roll(ref16, -early), "voc": np.roll(voc, -early)}
        with mock.patch.object(pipeline.media, "audio_streams", return_value=[None]), \
                mock.patch.object(pipeline.media, "decode_mono", lambda p, st, sr: tracks[p]):
            got = pipeline.shared_rest(("mix", "voc"), ref16, pitch, lambda m: None)
        return x, got

    def test_shifter_delay_taken_out(self):
        for early in (48, -48, 0):
            x, got = self.rest(early)
            a, b = 1000, len(x) - 1000
            np.testing.assert_allclose(got[a:b], x[a:b], atol=1e-5)

    def test_nothing_to_share(self):
        self.assertIsNone(pipeline.shared_rest(None, None, 1.0, lambda m: None))
