"""Unit tests of the pure building blocks (fast, no media, no lls-dsp): `lls test` runs them
next to the synthetic cases."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from losslesssync.app import batch as batch_mod  # noqa: E402
from losslesssync.app import cli, config, console, remote, show, storage, tracks, worker  # noqa: E402
from losslesssync.app.batch import _lang, episode_key, needs_check, summarize  # noqa: E402
from losslesssync.app.cli import _gb, listing_lines, tracks_lines  # noqa: E402
from losslesssync.audio import media  # noqa: E402
from losslesssync.audio.media import AudioStream, MediaError, encode_args  # noqa: E402
from losslesssync.audio.render import render  # noqa: E402
from losslesssync.audio.wavio import WavWriter, read_info  # noqa: E402
from losslesssync.stretch import ext, native, stem_cache, stems  # noqa: E402
from losslesssync.sync import enhance, gaps, pipeline, review, tune  # noqa: E402
from losslesssync.sync.bridge import candidates, decide, line_envelope  # noqa: E402
from losslesssync.sync.cuts import best_cut  # noqa: E402
from losslesssync.sync.features import ANA_SR, features, frame_positions, mel_filterbank, pool  # noqa: E402
from losslesssync.sync.gaps import offset_runs  # noqa: E402
from losslesssync.sync.pipeline import Options, apply_fill_match, fill_match, flux_lag, split_point  # noqa: E402
from losslesssync.sync.segments import (  # noqa: E402
    FLUX_BLOCK,
    FLUX_HOP,
    Segment,
    _flux_bands,
    fine_measure,
    flux_slice,
    residual_drift,
)
from losslesssync.sync.speed import Anchor  # noqa: E402


class WavIO(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "a.wav")

    def tearDown(self):
        self.dir.cleanup()

    def test_round_trip(self):
        x = np.random.default_rng(0).standard_normal((1000, 2)).astype(np.float32)
        w = WavWriter(self.path, 1000, 2, 48000, mask=3)
        w.write(x[:600])
        w.write(x[600:])
        w.close()
        info = read_info(self.path)
        self.assertEqual((info.frames, info.channels, info.sr, info.mask), (1000, 2, 48000, 3))
        m = info.memmap()
        np.testing.assert_array_equal(m, x)
        del m                                # Windows: the map holds the file open

    def test_close_pads_with_silence(self):
        w = WavWriter(self.path, 500, 1, 8000)
        w.write(np.ones((100, 1), np.float32))
        w.close()
        info = read_info(self.path)
        m = info.memmap()
        self.assertEqual(info.frames, 500)
        self.assertEqual(float(m[:100].sum()), 100.0)
        self.assertEqual(float(np.abs(m[100:]).sum()), 0.0)
        del m

    def test_write_past_length(self):
        w = WavWriter(self.path, 10, 1, 8000)
        with self.assertRaises(ValueError):
            w.write(np.zeros((11, 1), np.float32))
        w.close()

    def test_rejects_int_pcm(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
        data = b"\0" * 20
        body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
        with open(self.path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
        with self.assertRaises(ValueError):
            read_info(self.path)

    def test_rejects_non_wav(self):
        with open(self.path, "wb") as f:
            f.write(b"not a wav file at all")
        with self.assertRaises(ValueError):
            read_info(self.path)


class Render(unittest.TestCase):
    def test_butt_splice_keeps_continuous_sound(self):
        # two pieces of one source with the same offset: the splice's cross-fade must give
        # the source back exactly (no dip to silence)
        with tempfile.TemporaryDirectory() as d:
            sr, n = 8000, 8000
            x = np.random.default_rng(1).standard_normal((n, 2)).astype(np.float32)
            src, out = os.path.join(d, "src.wav"), os.path.join(d, "out.wav")
            w = WavWriter(src, n, 2, sr)
            w.write(x)
            w.close()
            pieces = [{"start": 0.0, "end": 0.5, "offset": 0.0},
                      {"start": 0.5, "end": 1.0, "offset": 0.0}]
            render(read_info(src), pieces, n, out)
            m = read_info(out).memmap()
            np.testing.assert_allclose(m, x, atol=1e-6)
            del m
            # an offset jump at the splice: each side reads its own source mapping
            pieces[1]["offset"] = -0.1           # the second piece reads 800 frames later
            render(read_info(src), pieces, n, out)
            m = read_info(out).memmap()
            s, h = 4000, 16                      # splice frame, splice_ms / 2 at 8 kHz
            np.testing.assert_allclose(m[:s - h], x[:s - h], atol=1e-6)
            np.testing.assert_allclose(m[s + h:n - 800], x[s + h + 800:], atol=1e-6)
            t = (np.arange(2 * h) + 0.5) / (2 * h)
            up = (0.5 - 0.5 * np.cos(np.pi * t))[:, None]
            np.testing.assert_allclose(m[s - h:s + h], x[s - h:s + h] * (1 - up)
                                       + x[s - h + 800:s + h + 800] * up, atol=1e-5)
            del m
            # a gap filled with the same signal: the pieces' fades cross-fade into the fill,
            # so the source comes back exactly
            pieces = [{"start": 0.0, "end": 0.4, "offset": 0.0},
                      {"start": 0.6, "end": 1.0, "offset": 0.0}]
            render(read_info(src), pieces, n, out, fill=read_info(src), fade_ms=50.0)
            m = read_info(out).memmap()
            np.testing.assert_allclose(m, x, atol=1e-6)
            del m


class BestCut(unittest.TestCase):
    # similarity per frame: A matches the first part, B the last; tau scores the gap state
    def test_clean_switch(self):
        sA = np.r_[np.ones(40), np.zeros(60)]
        sB = np.r_[np.zeros(40), np.ones(60)]
        self.assertEqual(best_cut(sA, sB), (40, 40))

    def test_expected_gap_is_kept(self):
        sA = np.r_[np.ones(40), np.zeros(60)]
        sB = np.r_[np.zeros(50), np.ones(50)]
        self.assertEqual(best_cut(sA, sB, expected_gap=10), (40, 50))

    def test_gap_never_shorter_than_expected(self):
        sA = np.r_[np.ones(50), np.zeros(50)]
        sB = np.r_[np.zeros(50), np.ones(50)]
        c1, c2 = best_cut(sA, sB, expected_gap=8)
        self.assertGreaterEqual(c2 - c1, 8)

    def test_only_one_side(self):
        # a gap pays off only once tau * its length beats gap_pen (0.08 * 60 > 3)
        s = np.r_[np.zeros(60), np.ones(40)]
        self.assertEqual(best_cut(None, s), (0, 60))
        self.assertEqual(best_cut(s[::-1].copy(), None), (40, 100))
        short = np.r_[np.zeros(30), np.ones(70)]
        self.assertEqual(best_cut(None, short), (0, 0))

    def test_gap_longer_than_window(self):
        self.assertEqual(best_cut(np.ones(10), np.ones(10), expected_gap=20), (0, 10))


class OffsetRuns(unittest.TestCase):
    def test_one_outlier_does_not_split(self):
        obs = [(t, 0.100) for t in range(10)] + [(10, 0.200)] + [(t, 0.100) for t in range(11, 20)]
        runs = offset_runs(obs)
        self.assertEqual(len(runs), 1)
        self.assertEqual(len(runs[0]), 19)

    def test_two_levels(self):
        obs = [(t, 0.100) for t in range(8)] + [(t, 0.150) for t in range(8, 16)]
        runs = offset_runs(obs)
        self.assertEqual([len(r) for r in runs], [8, 8])

    def test_short_run_dropped(self):
        obs = [(t, 0.100) for t in range(8)] + [(t, 0.300) for t in range(8, 11)]
        self.assertEqual([len(r) for r in offset_runs(obs)], [8])


class Features(unittest.TestCase):
    def test_frame_positions(self):
        np.testing.assert_array_equal(frame_positions(1000, 100.0), np.arange(10) * 100)
        np.testing.assert_array_equal(frame_positions(1000, 100.0, speed=2.0)[:3], [0, 50, 100])
        self.assertEqual(len(frame_positions(10, 100.0, start=50.0)), 0)

    def test_pool(self):
        F = np.arange(14, dtype=float).reshape(7, 2)
        np.testing.assert_array_equal(pool(F, 3), [[2.0, 3.0], [8.0, 9.0]])

    def test_mel_filterbank_covers_every_band(self):
        fb = mel_filterbank(16000, 512, 40, 50.0, 8000.0)
        self.assertEqual(fb.shape, (40, 257))
        self.assertTrue((fb.sum(axis=1) > 0).all())
        self.assertTrue((fb >= 0).all() and (fb <= 1).all())


class SegmentCore(unittest.TestCase):
    def test_core_spans_anchor_centres(self):
        s = Segment(anchors=[Anchor(10.0, 12.0, 0.9, 2.0), Anchor(20.0, 22.0, 0.9, 2.0)])
        self.assertEqual(s.core(1.0, 4.0), (14.0, 24.0))
        self.assertAlmostEqual(s.coarse_offset(1.0), 2.0)


class ResidualDrift(unittest.TestCase):
    def test_jumps_are_not_drift(self):
        """A recording that loses 10 ms now and then, always the same way: the speed is the slope
        between the losses, not the one of a line through them (90 ppm off here)."""
        t = np.arange(0, 600, 3.0)
        for ppm in (0.0, -50.0, 15.0):
            o = ppm * 1e-6 * t - 0.010 * (t // 110) + np.random.default_rng(0).normal(0, 5e-5, len(t))
            slope, n, span = residual_drift([Segment([], fine=[(a, b, 20.0, "phat") for a, b in zip(t, o)])])
            self.assertAlmostEqual(slope * 1e6, ppm, delta=3.0)
            self.assertEqual((n, span), (200, 597.0))

    def test_most_pairs_straddle_a_jump(self):
        """20 ms lost every 40 s: a median of the pairs would be hundreds of ppm off."""
        t = np.arange(0, 600, 3.0)
        o = -30e-6 * t - 0.020 * (t // 40) + np.random.default_rng(0).normal(0, 1e-4, len(t))
        slope, _, _ = residual_drift([Segment([], fine=[(a, b, 20.0, "phat") for a, b in zip(t, o)])])
        self.assertAlmostEqual(slope * 1e6, -30.0, delta=3.0)

    def test_jumps_both_ways(self):
        """+-20 ms again and again, as in a recording that loses packets and catches up."""
        rng = np.random.default_rng(0)
        t = np.arange(0, 600, 3.0)
        o = -33e-6 * t + 0.020 * (np.searchsorted(np.cumsum(rng.exponential(40, 40)), t) % 2)
        o += rng.normal(0, 5e-5, len(t))
        slope, _, _ = residual_drift([Segment([], fine=[(a, b, 20.0, "phat") for a, b in zip(t, o)])])
        self.assertAlmostEqual(slope * 1e6, -33.0, delta=3.0)

    def test_windows_in_far_bursts(self):
        t = np.r_[np.arange(5) * 1.5, 300 + np.arange(5) * 1.5]
        slope, n, _ = residual_drift([Segment([], fine=[(a, 50e-6 * a, 20.0, "phat") for a in t])])
        self.assertAlmostEqual(slope * 1e6, 50.0, delta=0.5)
        self.assertEqual(n, 10)

    def test_nothing_to_measure(self):
        self.assertEqual(residual_drift([]), (0.0, 0, 0.0))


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


class SameTune(unittest.TestCase):
    """A song sung again: the backing's hits, played on other noise under other voices."""
    LAG = 7.0043             # off the 10 ms frames of the features

    @staticmethod
    def song(hits, seed, dur=130.0, at=0.0, voices=250):
        rng = np.random.default_rng(seed)
        x = 0.003 * rng.standard_normal(int(dur * ANA_SR))
        n = ANA_SR // 8
        fade = np.exp(-np.arange(n) / (0.03 * ANA_SR))
        voice = [(t, rng.uniform(300, 3000), 0.6) for t in rng.uniform(0, 88, voices)]
        for t, f, level in [*hits, *voice]:
            i = int((t + at) * ANA_SR)
            tone = np.sin(2 * np.pi * f * np.arange(n) / ANA_SR + rng.uniform(0, 6.28))
            x[i:i + n] += level * fade * (tone + 0.3 * rng.standard_normal(n))
        return x.astype(np.float32)

    @staticmethod
    def hits(seed, bars=11, bar=8.0):
        """The same bar over and over, with a few hits of its own in each."""
        rng = np.random.default_rng(seed)
        loop = [(t, f, 0.5) for t, f in zip(rng.integers(0, 64, 30) / 8, rng.uniform(200, 5000, 30))]
        own = [(t, f, 0.5) for t, f in zip(rng.uniform(0, bars * bar, 12 * bars), rng.uniform(200, 5000, 12 * bars))]
        return [(b * bar + t, f, v) for b in range(bars) for t, f, v in loop] + own

    @staticmethod
    def match(ref, src, segs=()):
        return tune.find(list(segs), features(ref, hp_s=0.15), features(src, hp_s=0.15), ref, src,
                         len(ref) / ANA_SR)

    def find(self, src_hits, segs=()):
        return self.match(self.song(self.hits(1), 2), self.song(src_hits, 3, at=self.LAG), segs)

    def test_other_voices(self):
        got = self.find(self.hits(1))
        self.assertEqual([s.method for s in got], ["tune"])
        self.assertAlmostEqual(got[0].offset, -self.LAG, delta=0.003)
        self.assertLess(got[0].ref_start, 1.0)
        self.assertAlmostEqual(got[0].ref_end, 88, delta=5)

    def test_check_tells_in_place_from_displaced(self):
        ref, out = self.song(self.hits(1), 2), self.song(self.hits(1), 3)
        self.assertTrue(tune.check(ref, out, 0.0, 88.0))
        for ms in (100, -100, 500, 2000, 8000, -8000, 16000):
            self.assertFalse(tune.check(ref, np.roll(out, ms * ANA_SR // 1000), 0.0, 88.0))
        self.assertFalse(tune.check(ref, self.song(self.hits(5), 3), 0.0, 88.0))
        out[24 * ANA_SR:54 * ANA_SR] = out[24 * ANA_SR - 4800:54 * ANA_SR - 4800].copy()
        self.assertFalse(tune.check(ref, out, 0.0, 88.0))          # 30 s of it

    def test_loosely_timed_hits(self):
        """Mushiking's titles: a few seconds do not tell the offset to the ms, the whole song does."""
        def played(seed):
            rng = np.random.default_rng(seed)
            return [(t + rng.normal(0, 0.01), f, v) for t, f, v in self.hits(1)]
        ref, src = self.song(played(21), 2, voices=500), self.song(played(22), 3, at=self.LAG, voices=500)
        got = self.match(ref, src)
        self.assertEqual([s.method for s in got], ["tune"])
        self.assertAlmostEqual(got[0].offset, -self.LAG, delta=0.003)
        self.assertEqual(got[0].spread_ms, 1.0)

    def test_another_song(self):
        self.assertEqual(self.find(self.hits(5)), [])

    def test_another_song_on_the_same_beat(self):
        """The same drums under other melodies."""
        beat = [(b / 2, 200.0 if b % 2 else 3000.0, 0.5) for b in range(176)]
        for seed in range(4):
            songs = [self.song(beat + self.hits(20 + 2 * seed + k), 40 + k, at=k * self.LAG) for k in (0, 1)]
            self.assertEqual(self.match(*songs), [])

    def test_ends_with_the_song(self):
        """The song in the middle of the hole: only it is placed, not what surrounds it."""
        for seed in range(3):
            ref = self.song(self.hits(seed), 50 + seed, dur=170.0, at=40.0)
            got = self.match(ref, self.song(self.hits(seed), 60 + seed, dur=170.0, at=40.0 + self.LAG))
            self.assertEqual([s.method for s in got], ["tune"])
            self.assertAlmostEqual(got[0].ref_start, 40, delta=5)
            self.assertAlmostEqual(got[0].ref_end, 128, delta=5)

    def test_cut_short_is_not_put_on_another_verse(self):
        """Three alike verses, of which the source holds half: right or nowhere."""
        for seed in range(3):
            verse = self.hits(seed, bars=4)
            song = [(t + 30 * k, f, v) for k in range(3) for t, f, v in verse if t < 30]
            ref = self.song(song, 70 + seed)
            for src in (self.song(song, 80 + seed, dur=150.0, at=45.0)[:93 * ANA_SR],
                        self.song(song, 90 + seed)[42 * ANA_SR:]):
                for s in self.match(ref, src):
                    self.assertLess(min(abs(s.offset + 45), abs(s.offset - 42)), 0.02)

    def test_played_twice_and_dubbed_once(self):
        """The same backing at two places of the hole, one in the source: which one is not known."""
        for seed in range(4):
            hits = self.hits(seed, bars=6)
            a, b, src = (self.song(hits, n + seed)[:63 * ANA_SR] for n in (100, 110, 120))
            self.assertEqual(self.match(np.r_[a, b], src), [])

    def test_runs_on_from_a_neighbour(self):
        after = Segment(anchors=[], offset=-self.LAG - 0.0004, method="phat", ref_start=70.0, ref_end=130.0)
        got = self.find(self.hits(1), [after])
        self.assertEqual((got[0].offset, got[0].ref_end), (after.offset, 70.0))

    def test_two_songs(self):
        ref, src = (np.r_[self.song(self.hits(1), a, dur=92.0), self.song(self.hits(7), a + 1, dur=gap + 95.0, at=gap)]
                    for a, gap in ((2, 0.0), (4, 25.0)))
        got = self.match(ref, src)
        self.assertEqual([round(s.offset, 2) for s in got], [0.0, -25.0])

    def test_keeps_the_rest_of_a_coarse_match(self):
        """What the song does not take, unless it shows the match to be on the wrong bars."""
        right = Segment(anchors=[], offset=-self.LAG, ref_start=0.0, ref_end=122.0)
        got = self.find(self.hits(1), [right])
        self.assertEqual([s.method for s in got], ["tune", "coarse"])
        self.assertEqual((got[1].ref_start, got[1].ref_end), (got[0].ref_end, 122.0))
        reused = Segment(anchors=[], offset=-self.LAG + 30, ref_start=110.0, ref_end=125.0)
        got = self.find(self.hits(1), [reused])
        self.assertEqual([s.method for s in got][0], "tune")
        self.assertTrue(all(s.ref_start - s.offset >= got[0].ref_end - got[0].offset - 1e-6 for s in got[1:]))

    def test_replaces_a_match_some_bars_away(self):
        """Mushiking 45: chunks of the titles matched two repeats late, and nothing confirmed it."""
        wrong = Segment(anchors=[], offset=-self.LAG - 16, ref_start=20.0, ref_end=75.0)
        got = self.find(self.hits(1), [wrong])
        self.assertEqual([s.method for s in got], ["tune"])
        self.assertAlmostEqual(got[0].offset, -self.LAG, delta=0.003)

    def test_replaces_a_match_some_beats_away(self):
        """Mushiking 08: half of the credits were timed by their rhythm alone, 231 ms off."""
        def flux(offset, end=35.0):
            return Segment(anchors=[], offset=offset, spread_ms=0.2, method="flux", ref_start=0.0, ref_end=end)
        got = self.find(self.hits(1), [flux(-self.LAG - 0.231)])
        self.assertEqual([s.method for s in got], ["tune"])
        self.assertAlmostEqual(got[0].offset, -self.LAG, delta=0.003)
        # what the song confirms stays, and so does what holds most of it: that may be a cut
        for kept in (flux(-self.LAG), flux(-self.LAG - 0.231, 60.0)):
            self.assertIs(self.find(self.hits(1), [kept])[0], kept)

    def test_right_rhythm_beside_a_cut(self):
        """The source lacks a bar: the song after the cut fits the bars before it too, but worse."""
        for seed in (1, 2, 3):
            hits = self.hits(seed)
            cut = [(t if t < 20 else t - 8, f, v) for t, f, v in hits if not 20 <= t < 28]
            before = Segment(anchors=[], offset=-self.LAG, spread_ms=0.2, method="flux", ref_end=20.0)
            got = self.match(self.song(hits, 2 + seed), self.song(cut, 30 + seed, at=self.LAG), [before])
            self.assertIs(got[0], before)

    def test_rhythm_stays_without_a_song(self):
        """Two segments that would each yield, but together leave a hole with two rival lags."""
        hits = self.hits(2)
        cut = [(t if t < 44 else t - 8, f, v) for t, f, v in hits if not 44 <= t < 52]
        segs = [Segment(anchors=[], offset=off - 0.231, spread_ms=0.2, method="flux", ref_start=a, ref_end=a + 12)
                for off, a in ((-self.LAG, 12.0), (8 - self.LAG, 64.0))]
        self.assertTrue(self.match(self.song(hits, 4), self.song(cut, 32, at=self.LAG), segs))

    def test_keeps_the_rhythm_before_the_song(self):
        """Right until the song starts, after a cut: only what the song takes goes."""
        rng = np.random.default_rng(1)
        talk = [(t, f, 0.5) for t, f in zip(rng.uniform(0, 15, 60), rng.uniform(200, 5000, 60))]
        song = [(t + 15, f, v) for t, f, v in self.hits(1)]
        late = [(t + 3.3, f, v) for t, f, v in song]
        seg = Segment(anchors=[], offset=-self.LAG, spread_ms=0.2, method="flux", ref_end=33.0)
        got = self.match(self.song(talk + song, 3), self.song(talk + late, 31, at=self.LAG), [seg])
        self.assertEqual([s.method for s in got], ["flux", "tune"])
        self.assertAlmostEqual(got[0].ref_end, 15, delta=4)

    def test_keeps_clear_of_the_neighbours(self):
        after = Segment(anchors=[], offset=-self.LAG, method="phat", ref_start=70.0, ref_end=130.0)
        got = self.find(self.hits(1), [after])
        self.assertEqual([s.method for s in got], ["tune", "phat"])
        self.assertLessEqual(got[0].ref_end, 70.0)


class DropoutRuns(unittest.TestCase):
    def runs(self, offset):
        """What split_on_dropouts keeps of a phase-coherent segment at 1 s when tracking finds
        one run, matched mostly by levels, at the given offset."""
        seg = Segment([Anchor(4.0, 5.0, 1.0, 10.0)], fine=[(7.0, 1.0, 20.0, "phat")] * 4, offset=1.0)
        obs = [(5 + i / 4, offset, 0.5, "flux" if i % 3 else "phat") for i in range(40)]
        with mock.patch.object(gaps, "track_offsets", return_value=obs):
            return gaps.split_on_dropouts([seg], None, None, None, None, 1.0, 6.0, 60.0)

    def test_own_offset_is_kept(self):
        self.assertEqual([len(s.fine) for s in self.runs(1.0)], [40])

    def test_other_offset_is_not(self):
        self.assertEqual([len(s.fine) for s in self.runs(1.3)], [4])

    def test_overlap_is_cut_not_dropped(self):
        """Two searches both find 40-45 s: the smaller segment loses that, not all it has."""
        segs = [Segment([Anchor(c - 3 - o, c - 3, 1.0, 10.0)], fine=[(c - o, o, 20.0, "phat")] * 4,
                        offset=o) for c, o in ((20.0, 1.0), (60.0, 1.1))]
        obs = [[(c / 4, o, 20.0, "phat") for c in range(a * 4, b * 4)]
               for a, b, o in ((5, 45, 1.0), (40, 100, 1.1))]
        with mock.patch.object(gaps, "track_offsets", side_effect=obs):
            out = gaps.split_on_dropouts(segs, None, None, None, None, 1.0, 6.0, 120.0)
        self.assertEqual([(s.offset, len(s.fine)) for s in out], [(1.0, 140), (1.1, 240)])
        self.assertLess(out[0].core(1.0, 6.0)[1], 40.0)

    def test_short_rest_is_dropped(self):
        """A false match that ran into the better segment must not survive as its first seconds."""
        segs = [Segment([Anchor(c - 3 - o, c - 3, 1.0, 10.0)], fine=[(c - o, o, 20.0, "phat")] * 4,
                        offset=o) for c, o in ((20.0, 1.0), (60.0, 1.1))]
        obs = [[(37.0 + c / 4, 1.0, 20.0, "phat") for c in range(18)],
               [(40 + c / 4, 1.1, 20.0, "phat") for c in range(240)]]
        with mock.patch.object(gaps, "track_offsets", side_effect=obs):
            out = gaps.split_on_dropouts(segs, None, None, None, None, 1.0, 6.0, 120.0)
        self.assertEqual([s.offset for s in out], [1.1])

    def test_overlap_in_the_middle_drops_the_smaller(self):
        """Cut there, it would still span the better segment."""
        segs = [Segment([Anchor(c - 3 - o, c - 3, 1.0, 10.0)], fine=[(c - o, o, 20.0, "phat")] * 4,
                        offset=o) for c, o in ((20.0, 1.0), (60.0, 1.1))]
        obs = [[(float(c), 1.0, 20.0, "phat") for c in range(5, 100)],
               [(40 + c / 8, 1.1, 20.0, "phat") for c in range(160)]]
        with mock.patch.object(gaps, "track_offsets", side_effect=obs):
            out = gaps.split_on_dropouts(segs, None, None, None, None, 1.0, 6.0, 120.0)
        self.assertEqual([(s.offset, len(s.fine)) for s in out], [(1.1, 160)])

    def test_levels_alone_do_not_hide_a_dropout(self):
        """A few windows matched only by levels at the segment's offset, after a real jump."""
        seg = Segment([Anchor(4.0, 5.0, 1.0, 10.0)], fine=[(7.0, 1.0, 20.0, "phat")] * 4, offset=1.0)
        kinds = [(1.0, "phat")] * 100 + [(1.2, "phat")] * 20 + [(1.0, "flux")] * 4
        obs = [(5 + i / 4, o, 9.0, m) for i, (o, m) in enumerate(kinds)]
        with mock.patch.object(gaps, "track_offsets", return_value=obs):
            segs = gaps.split_on_dropouts([seg], None, None, None, None, 1.0, 6.0, 60.0)
        self.assertEqual([(s.offset, len(s.fine)) for s in segs], [(1.0, 100), (1.2, 20)])

    def slip(self, seconds, by, how="phat", talk=0):
        """What is placed where the source plays some seconds elsewhere and then goes back, with
        a voice over both changes (s)."""
        rng = np.random.default_rng(0)
        src = rng.normal(0, 0.01, 90 * ANA_SR).astype(np.float32)
        for t in (29.0, 29.0 + seconds):
            src[int((t - talk / 2) * ANA_SR):int((t + talk / 2) * ANA_SR)] *= 10
        n = seconds * 4
        kinds = [(1.0, "phat")] * 100 + [(1.0 + by, how)] * n + [(1.0, "phat")] * 80
        obs = [(5 + i / 4, o, 9.0, m) for i, (o, m) in enumerate(kinds)]
        slips: list = []
        seg = Segment([Anchor(4.0, 5.0, 1.0, 10.0)], fine=[(7.0, 1.0, 20.0, "phat")] * 4, offset=1.0)
        with mock.patch.object(gaps, "track_offsets", return_value=[o for o in obs if not talk or min(
                abs(o[0] - 30), abs(o[0] - 30 - seconds)) > talk / 2]):
            segs = gaps.split_on_dropouts([seg], None, None, None, None, 1.0, 6.0, 90.0, slips=slips)
        self.assertEqual([s.offset for s in segs], [1.0])      # to place, it is one segment
        segs[0].ref_start, segs[0].ref_end = 1.0, 89.0
        return gaps.follow_slips(segs, slips, src)

    def test_long_slip_is_followed(self):
        for by, talk in ((-0.0075, 0), (0.0075, 0), (-0.0075, 6), (0.0075, 6)):
            a, x, b = self.slip(40, by, talk=talk)
            np.testing.assert_allclose([a.offset, x.offset, b.offset], [1.0, 1.0 + by, 1.0])
            self.assertEqual((a.ref_start, a.ref_end, x.ref_end, b.ref_end), (1.0, x.ref_start, b.ref_start, 89.0))
            self.assertAlmostEqual(x.ref_start, 30, delta=0.3 + talk / 2)
            self.assertAlmostEqual(x.ref_end, 70, delta=0.3 + talk / 2)

    def test_other_detours_are_not(self):
        for seconds, by, how in ((8, 0.0075, "phat"), (40, 0.4, "phat"), (40, 0.0075, "flux")):
            self.assertEqual(len(self.slip(seconds, by, how)), 1)


class ShortSlips(unittest.TestCase):
    """A dub 1 s ahead of the reference, some seconds of it laid elsewhere."""
    def pieces(self, by, spans=((20.0, 24.0),), sign=1.0, over=0.0):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 0.1, 50 * ANA_SR).astype(np.float32)
        out = ref.copy()
        for t0, t1 in spans:
            i, j, d = int(t0 * ANA_SR), int(t1 * ANA_SR), round(by * ANA_SR)
            out[i:j] = sign * ref[i + d:j + d] + over * ref[i:j]
        src = out[ANA_SR:]
        seg = Segment([], offset=1.0)
        seg.ref_start, seg.ref_end = 1.0, 49.0
        self.ref, self.out = ref, out
        return gaps.follow_slips([seg], gaps.find_short_slips([seg], ref, src), src)

    def test_followed(self):
        for by, sign in ((0.027, 1), (-0.042, 1), (0.027, -1)):
            got = self.pieces(by, sign=sign)
            np.testing.assert_allclose([s.offset for s in got], [1.0, 1.0 + by, 1.0], atol=1e-4)
            self.assertAlmostEqual(got[1].ref_start, 20, delta=0.8)
            self.assertAlmostEqual(got[1].ref_end, 24, delta=0.8)
            self.assertEqual((got[0].ref_end, got[1].ref_end), (got[1].ref_start, got[2].ref_start))

    def test_several(self):
        got = self.pieces(0.027, ((12.0, 15.0), (30.0, 34.0)))
        np.testing.assert_allclose([s.offset for s in got], [1.0, 1.027, 1.0, 1.027, 1.0], atol=1e-4)

    def test_what_is_in_place_ends_it(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 0.1, 50 * ANA_SR).astype(np.float32)
        ahead = np.roll(ref, -round(0.027 * ANA_SR))
        out, s = ref.copy(), slice(20 * ANA_SR, 24 * ANA_SR)
        out[s] = ahead[s]
        both = slice(24 * ANA_SR, 30 * ANA_SR)
        out[both] = ahead[both] + 0.6 * ref[both]
        seg = Segment([], offset=0.0)
        seg.ref_start, seg.ref_end = 0.0, 50.0
        x, = gaps.find_short_slips([seg], ref, out)
        self.assertLess(x.end[1], 25.0)

    def test_pulse_is_not_moved_a_period(self):
        for seed, period in ((0, 0.04), (1, 0.05)):
            rng = np.random.default_rng(seed)
            ref = rng.normal(0, 0.1, 50 * ANA_SR)
            pulse = np.zeros(6 * ANA_SR)
            pulse[::round(period * ANA_SR)] = 1.0
            pulse = np.convolve(pulse, rng.normal(0, 1, 160), "same")
            out = ref.copy()
            ref[20 * ANA_SR:26 * ANA_SR] = pulse + rng.normal(0, 0.1, len(pulse))
            out[20 * ANA_SR:26 * ANA_SR] = np.roll(pulse, 48) + rng.normal(0, 0.1, len(pulse))       # 3 ms
            seg = Segment([], offset=0.0)
            seg.ref_start, seg.ref_end = 0.0, 50.0
            self.assertEqual(gaps.find_short_slips([seg], ref, out), [])

    def test_wrong_splice_is_reported(self):
        for by, bad in ((0.0, False), (0.04, True)):
            self.pieces(by)
            spans = [{"start": a, "end": b, "offset": o} for a, b, o in ((1, 20, 1.0), (20, 24, 1.04), (24, 49, 1.0))]
            v = pipeline.verify(self.ref, self.out, spans)
            v["short"] = review.search_short(self.ref, self.out, spans)
            self.assertEqual([x["kind"] for x in review.review({"verify": v})], ["off"] * bad)

    def test_left_alone(self):
        self.assertEqual(len(self.pieces(0.008)), 1)                        # not heard
        self.assertEqual(len(self.pieces(0.027, ((20.0, 21.0),))), 1)       # too short to tell
        self.assertEqual(len(self.pieces(0.027, over=1.0)), 1)              # another layer is in place
        self.assertEqual(len(self.pieces(0.027, ((20.0, 49.5),))), 1)       # it does not come back


class SlipRuns(unittest.TestCase):
    @staticmethod
    def take(*levels):
        """The offsets left and the slips taken, of (seconds, offset in ms) in a row."""
        t, runs = 0.0, []
        for seconds, ms in levels:
            runs.append([(t + i / 4, ms / 1000, 9.0, "phat") for i in range(seconds * 4)])
            t += seconds
        rest, slips = gaps._take_slips(runs)
        return [round(r[0][1] * 1000) for r in rest], [round(x.obs[0][1] * 1000) for x in slips]

    def test_only_what_comes_back_is_a_slip(self):
        self.assertEqual(self.take((30, 0), (40, -8), (30, 0)), ([0, 0], [-8]))
        self.assertEqual(self.take((30, 0), (40, -8), (30, 0), (60, 300)), ([0, 0, 300], [-8]))   # lost audio after
        self.assertEqual(self.take((30, 0), (40, 8), (40, -8), (30, 0)), ([0, 8, -8, 0], []))
        self.assertEqual(self.take((30, 0), (40, 8)), ([0, 8], []))
        self.assertEqual(self.take((3, 6), (86, 0), (5, 6), (29, 0), (6, 6), (127, 0))[1], [])     # Dragon 4
        self.assertEqual(self.take(), ([], []))


class FineFlux(unittest.TestCase):
    def test_slice_across_blocks_matches_direct(self):
        x = np.random.default_rng(1).standard_normal((FLUX_BLOCK + 500) * FLUX_HOP + 256)
        f0, n = FLUX_BLOCK - 300, 700
        seg = x[f0 * FLUX_HOP:(f0 + n - 1) * FLUX_HOP + 256].astype(np.float32)
        win, W = _flux_bands(256, 8)
        frames = np.lib.stride_tricks.sliding_window_view(seg, 256)[::FLUX_HOP][:n]
        B = np.log(np.abs(np.fft.rfft(frames * win, axis=1)) @ W + 1e-5).T
        F = np.maximum(np.diff(B, axis=1), 0)
        F = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-9)
        np.testing.assert_allclose(flux_slice(x, f0, n), F, atol=1e-3)
        self.assertIsNone(flux_slice(x, -1, n))

    def test_flux_fallback_off_grid_offset(self):
        # Same onsets, unrelated waveforms (no phase coherence): only the flux can measure.
        # The true offset is off the 1 ms grid, and the guess is 4 ms off.
        sr, D = 16000, 0.0123
        rng = np.random.default_rng(2)
        ref, src = np.zeros(20 * sr), np.zeros(20 * sr)
        env = np.exp(-np.arange(800) / 120.0)
        for t in np.sort(rng.uniform(0.5, 19.0, 60)):
            for y, at in ((ref, t), (src, t - D)):
                i = int(round(at * sr))
                y[i:i + 800] += rng.standard_normal(800) * env
        res = fine_measure(ref, src, 5.0, D + 0.004, 6.0, max_lag=0.03, phat_thr=1e9)
        self.assertIsNotNone(res)
        self.assertEqual(res[2], "flux")
        self.assertAlmostEqual(res[0], D, delta=0.0005)


class EncodeArgs(unittest.TestCase):
    def test_defaults_unchanged(self):
        self.assertEqual(encode_args("flac"), (
            ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
             "-compression_level", "8"], []))
        self.assertEqual(encode_args("wav"), (["-c:a", "pcm_s24le", "-rf64", "auto"], []))
        self.assertEqual(encode_args("flac", "24"), encode_args("flac"))

    def test_16_bit_is_dithered(self):
        args, flt = encode_args("flac", "16")
        self.assertIn("s16", args)
        self.assertEqual(flt, ["-af", "aresample=osf=s16:dither_method=triangular"])
        args, flt = encode_args("wav", "16")
        self.assertEqual(args, ["-c:a", "pcm_s16le", "-rf64", "auto"])
        self.assertEqual(len(flt), 2)

    def test_float_wav_only(self):
        self.assertEqual(encode_args("wav", "32f")[0], ["-c:a", "pcm_f32le", "-rf64", "auto"])
        with self.assertRaises(MediaError):
            encode_args("flac", "32f")

    def test_sample_rate(self):
        _, flt = encode_args("ac3", None, 48000)
        self.assertEqual(flt, ["-af", "aresample=48000:resampler=soxr:precision=28"])
        _, flt = encode_args("flac", "16", 44100)
        self.assertEqual(flt[1], "aresample=44100:resampler=soxr:precision=28,"
                                 "aresample=osf=s16:dither_method=triangular")


class Batch(unittest.TestCase):
    def test_episode_key(self):
        self.assertEqual(episode_key("Show S01E02 PT.mkv"), "s1e2")
        self.assertEqual(episode_key("show.t1.e12.eng.flac"), "s1e12")
        self.assertEqual(episode_key("Show 2x05 dobrado.ts"), "s2e5")
        self.assertEqual(episode_key("O Filme Português.mkv"), "o filme")

    def test_lang(self):
        self.assertEqual(_lang("/x/Show S01E01 ENG.mkv"), "ref")
        self.assertEqual(_lang("/x/Show S01E01 PT.ts"), "src")
        self.assertIsNone(_lang("/x/Show S01E01.mkv"))

    def test_needs_check(self):
        self.assertEqual(needs_check({"status": "error"}, 5.0), ["failed, see log"])
        self.assertEqual(needs_check({"status": "ok", "median_ms": 0.1, "p95_ms": 1.0}, 5.0), [])
        why = needs_check({"status": "ok", "review": ["1:05 dropout"], "median_ms": 0.1, "p95_ms": 9.0}, 5.0)
        self.assertEqual(why, ["1:05 dropout", "loose timing, p95 9.00 ms"])
        self.assertEqual(needs_check({"status": "ok"}, 5.0), ["not verified"])

    def test_summarize(self):
        r = summarize({"coverage_pct": 99.5, "gaps": [1, 2], "dropouts": None,
                       "verify": {"median_abs_ms": 0.01, "p95_abs_ms": 0.5}})
        self.assertEqual((r["coverage_pct"], r["gaps"], r["dropouts"], r["median_ms"], r["p95_ms"]),
                         (99.5, 2, 0, 0.01, 0.5))
        self.assertEqual(r["review"], [])


class Review(unittest.TestCase):
    """What an episode's report says to listen to."""
    def said(self, points, **kw):
        rep = {"verify": {"points": [[4.0 + 5 * i, e] for i, e in enumerate(points)], **kw.pop("verify", {})}, **kw}
        return [review.describe(x) for x in review.review(rep)]

    def test_good(self):
        self.assertEqual(self.said([0.1, None, -0.2, 2.2, 4.0, 0.0], coverage_pct=99.0), [])

    def test_a_run_out_of_place(self):
        self.assertEqual(self.said([0.1, -19.0, -20.0, 0.1]), ["0:06-0:17 plays 20 ms late"])
        self.assertEqual(self.said([0.1, -18.0, None, None, -18.0, 0.1]), ["0:06-0:27 plays 18 ms late"])
        self.assertEqual(self.said([0.1, -12.0, -12.0, 12.0]), [])   # as the dub's own mix does
        self.assertEqual(self.said([0.1, 40.0, 0.1]), ["0:06-0:12 plays 40 ms early"])

    def test_the_wide_search(self):
        none = [0.0] + [None] * 7 + [0.0]
        self.assertEqual(self.said(none), ["0:06-0:42 no shared sound to check it by"])
        at = [9.0 + 5 * i for i in range(7)]
        self.assertEqual(self.said(none, verify={"searched": [[c, 2000.0] for c in at]}),
                         ["0:06-0:42 plays 2.00 s late"])
        self.assertEqual(self.said(none, verify={"searched": [[at[3], 0.1]]}), [])   # in place
        self.assertEqual(self.said(none, verify={"silent": at}), [])
        seg = [{"ref_start": 0.0, "ref_end": 60.0}]                  # in place on both sides
        self.assertEqual(self.said(none, segments=seg), [])
        self.assertEqual(self.said(none, segments=[{"ref_start": 8.0, "ref_end": 60.0}]),
                         ["0:06-0:42 no shared sound to check it by"])

    def test_a_song_heard_in_place(self):
        none = [0.0] + [None] * 14 + [0.0]
        self.assertEqual(self.said(none, verify={"songs": [[5.0, 80.0]]}), [])
        self.assertEqual(self.said(none, verify={"songs": [[5.0, 40.0]]}),
                         ["0:41-1:17 no shared sound to check it by"])

    def test_dropouts(self):
        d = [{"start": 10.0, "end": 10.025}, {"start": 20.0, "end": 20.2}]
        self.assertEqual(review.dropouts({"dropouts": d}), d[1:])
        self.assertEqual(review.dropouts({"dropouts": None}), [])
        many = [{"start": float(t), "end": t + 0.06} for t in range(10)]
        self.assertEqual(review.dropouts({"dropouts": many}), many)

    def test_a_tune_that_repeats_is_not_late(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 0.1, 60 * 16000).astype(np.float32)
        out = np.concatenate([np.zeros(32000, np.float32), ref[:-32000]])
        self.assertTrue(review.confirmed(ref, out, 30.0, 2.0))
        self.assertTrue(review.confirmed(ref, np.roll(ref, 64), 30.0, 0.004))
        bar = np.tile(ref[:32000], 30)
        self.assertFalse(review.confirmed(bar, bar, 30.0, 2.0))

    def test_low_coverage_lists_the_gaps(self):
        gaps = [{"start": 60.0, "end": 61.0}, {"start": 3700.0, "end": 3720.0}]
        self.assertEqual(self.said([0.0], coverage_pct=90.0, gaps=gaps), ["1:01:40-1:02:00 no dub"])
        self.assertEqual(self.said([0.0], coverage_pct=97.0, gaps=gaps), [])

    def test_the_short_search(self):
        fine = [0.0] * 9
        short = [[20.0, 300.0], [21.0, 300.0], [30.0, -40.0], [31.0, -40.0]]
        self.assertEqual(self.said(fine, verify={"short": short}),
                         ["0:17-0:24 plays 300 ms late", "0:27-0:34 plays 40 ms early"])
        # already said by verify's windows
        self.assertEqual(self.said([0.0, 0.0, 0.0, -300.0, 0.0], verify={"short": short[:2]}),
                         ["0:16-0:22 plays 300 ms late"])
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 0.1, 40 * 16000).astype(np.float32)
        out = ref.copy()
        out[15 * 16000:21 * 16000] = ref[15 * 16000 - 4800:21 * 16000 - 4800]
        pieces = [{"start": 0.0, "end": 40.0}]
        got = review.search_short(ref, out, pieces)
        self.assertTrue(got)
        self.assertTrue(all(15 <= c <= 21 and abs(e - 300.0) < 0.1 for c, e in got), got)
        self.assertEqual(review.search_short(ref, ref, pieces), [])

    def test_verify_wants_one_error(self):
        def said(*ms):
            got = [None if x is None else (x / 1000, 0.15, "flux") for x in ms]
            with mock.patch.object(pipeline.segments, "fine_measure", side_effect=got):
                return pipeline.verify_window(np.zeros(1), np.zeros(1), 0.0)
        self.assertIsNone(said(-69.9, -69.9, -76.1, None))       # a real one: in place in fact
        self.assertAlmostEqual(said(-69.9, -70.0, -71.0, None), -0.07)
        self.assertAlmostEqual(said(-19.4, -18.0, -19.0, 40.0), -0.019)

    def test_wide_window(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(0, 0.1, 60 * 16000).astype(np.float32)
        late = np.concatenate([np.zeros(32000, np.float32), ref[:-32000]])
        self.assertAlmostEqual(review.wide_window(ref, late, 30.0), 2.0, places=3)
        self.assertAlmostEqual(review.wide_window(late, ref, 30.0), -2.0, places=3)
        self.assertAlmostEqual(review.wide_window(ref, late, 50.0), 2.0, places=3)   # near the end
        self.assertIsNone(review.wide_window(ref, rng.normal(0, 0.1, len(ref)).astype(np.float32), 30.0))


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

    def apply(self, x, gp, gq, sr):
        f = os.path.join(tempfile.mkdtemp(), "f.wav")
        w = WavWriter(f, len(x), 1, sr, 4)
        w.write(x)
        w.close()
        mt = [{"a": sr // 2, "b": 3 * sr // 2, "gp": gp, "gq": gq, "lag_p": 0, "lag_q": 0}]
        apply_fill_match(f, mt, sr, 100)
        return np.array(read_info(f).memmap()[:, 0]), mt[0]


class Bridge(unittest.TestCase):
    SR = 1000

    def piece(self, a, b, off, **kw):
        return {"start": a, "end": b, "offset": off, **kw}

    def test_candidate(self):
        ps = [self.piece(0, 100, 4.185), self.piece(105, 200, 7.128)]
        c = candidates(ps, 200 * self.SR, self.SR, 300)
        self.assertEqual(len(c), 1)
        self.assertAlmostEqual(c[0]["unused_s"], 2.057, places=3)
        self.assertEqual(c[0]["p_end_inter"], 100000 - 4185)
        self.assertEqual(c[0]["q_start_inter"], 105000 - 7128)

    def test_no_candidate(self):
        n = 200 * self.SR
        extra = [self.piece(0, 100, 4.0), self.piece(105, 200, 9.5)]       # inserted material
        self.assertEqual(candidates(extra, n, self.SR, 300), [])
        small = [self.piece(0, 100, 4.0), self.piece(105, 200, 4.2)]
        self.assertEqual(candidates(small, n, self.SR, 300), [])
        own = [self.piece(0, 100, 4.0), self.piece(105, 200, 7.0, src=object())]
        self.assertEqual(candidates(own, n, self.SR, 300), [])

    def case(self, dub_voice, ref_voice=None, ref_db=0.0, gain=1.0, q_len=100000):
        sr = self.SR
        c = {"dub_a0": 0, "p_end_inter": 1000, "q_start_inter": 3000,
             "p_end_out": 10000, "q_start_out": 15000, "q_len": q_len}
        rng = np.random.default_rng(1)
        dub, ref = np.zeros((6300, 1), np.float32), np.zeros((3300, 1), np.float32)
        for a, b in dub_voice:
            dub[int(a * sr):int(b * sr)] = 0.1 * rng.standard_normal((int((b - a) * sr), 1))
        for a, b in ref_voice or []:
            ref[int(a * sr):int(b * sr)] = 0.1 * 10 ** (ref_db / 20) * rng.standard_normal((int((b - a) * sr), 1))
        return decide(c, dub, ref, sr, 300, gain)

    def test_accept(self):
        got, why, had = self.case([(0.8, 4.0)])
        self.assertTrue(had)
        self.assertIsNotNone(got, why)
        self.assertAlmostEqual(got["tail_s"], 1.0, delta=0.03)

    def test_no_tail(self):
        got, why, had = self.case([(0.8, 2.6)])
        self.assertIsNotNone(got, why)
        self.assertEqual(got["tail"], 0)

    def test_long_tail(self):
        got, why, had = self.case([(0.8, 6.2)])
        self.assertIsNone(got)
        self.assertTrue(had and why)

    def test_ref_voiced(self):
        got, why, had = self.case([(0.8, 4.0)], [(0.5, 1.0)])
        self.assertIsNone(got)
        self.assertTrue(had and why)

    def test_ref_voice_far_below(self):
        got, why, had = self.case([(0.8, 4.0)], [(0.5, 1.0)], ref_db=-24)
        self.assertIsNotNone(got, why)

    def test_ref_voice_10db_below(self):
        got, why, had = self.case([(0.8, 4.0)], [(0.5, 1.0)], ref_db=-10)
        self.assertIsNone(got)
        self.assertTrue(had and why)

    def test_line_envelope(self):
        sr = 1000
        voc = np.zeros((4000, 1), np.float32)
        rng = np.random.default_rng(2)
        voc[1000:2000] = 0.1 * rng.standard_normal((1000, 1))
        voc[3000:3500] = 0.0005 * rng.standard_normal((500, 1))          # leaked music
        env = line_envelope(voc, sr, 500, 3600, 300)
        self.assertEqual(float(env[3000 - 500:3500 - 500].max()), 0.0)
        self.assertEqual(float(env[:400].max()), 0.0)
        self.assertGreater(float(env[1200 - 500:1800 - 500].min()), 0.99)
        self.assertLess(float(env[1000 - 500, 0]), 0.01)                    # 30 ms edge
        self.assertLess(float(env[-1, 0]), 0.01)

    def test_ref_threshold_follows_gain(self):
        got, why, had = self.case([(0.8, 4.0)], [(0.5, 1.0)], ref_db=-24, gain=0.1)
        self.assertIsNone(got)
        self.assertTrue(had and why)

    def test_j_cut_not_moved(self):
        got, why, had = self.case([(1.5, 4.0)])          # starts 0.5 s inside the cut
        self.assertIsNone(got)
        self.assertTrue(had and why)
        got, why, had = self.case([(1.2, 4.0)])          # a pause under 250 ms is allowed
        self.assertIsNotNone(got, why)
        got, why, had = self.case([(0.5, 1.05), (1.6, 4.0)])  # a tail past u0, then the next line
        self.assertIsNone(got)
        self.assertTrue(had and why)

    def test_next_part_too_short(self):
        got, why, had = self.case([(0.8, 4.0)], q_len=1000)
        self.assertIsNone(got)
        self.assertTrue(had and why)

    def test_no_voice(self):
        got, why, had = self.case([(3.5, 4.0)])
        self.assertEqual((got, why, had), (None, "", False))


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


class TrackProbe(unittest.TestCase):
    def streams(self):
        def st(i, lang, codec, ch, layout, title=""):
            return AudioStream(index=i + 1, aidx=i, codec=codec, channels=ch, sample_rate=48000,
                               layout=layout, language=lang, title=title, duration=60.0,
                               start_time=0.0)
        return [st(0, "por", "aac", 2, "stereo", "Dobra\tgem\nx"), st(1, "eng", "ac3", 6, "5.1(side)"),
                st(2, "jpn", "flac", 2, "stereo")]

    def test_lines_and_pick(self):
        ss = self.streams()
        ref = tracks_lines("ref", ss, ("eng", "jpn"))
        src = tracks_lines("src", ss, ("eng", "jpn"))
        self.assertEqual([x.split("\t")[1] for x in ref], ["0", "1", "0"])
        self.assertEqual([x.split("\t")[1] for x in src], ["1", "0", "0"])
        self.assertEqual(ref[1], "1\t1\teng\tac3\t6\t5.1(side)\t")
        self.assertEqual(src[0].split("\t")[6], "Dobra gem x")
        self.assertEqual([x.split("\t")[1] for x in tracks_lines("ref", ss, ("jpn",))], ["0", "0", "1"])

    def test_fields_are_cleaned(self):
        ss = self.streams()
        ss[1].language = "en\tg\n"
        ss[1].layout = "5.1\t(side)"
        for line in tracks_lines("ref", ss, ("eng", "jpn")):
            self.assertEqual(len(line.split("\t")), 7)
        self.assertEqual(tracks_lines("ref", ss, ("eng", "jpn"))[1].split("\t")[2], "en g")


class SavedOptions(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "sub", "ui-settings.txt")
        p = mock.patch.dict(os.environ, {"LLS_UI_SETTINGS": self.path, "LLS_CONFIG": "1"})
        p.start()
        self.addCleanup(p.stop)

    def write(self, text):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_round_trip_keeps_the_rest(self):
        self.write("ref-dir=/a=b\nmissing=0\nsettings=4\n")
        config.save({"fill": "silence", "loudness": "off", "stem-cache": "0", "jobs": "2", "dub-speed": "25",
                     "ref-speed": "23.976", "pitch": "KEEP"})
        got = config.load()
        self.assertEqual({k: got[k] for k in ("fill", "loudness", "stem-cache", "jobs", "pitch")},
                         {"fill": "silence", "loudness": "off", "stem-cache": "0", "jobs": "2", "pitch": "keep"})
        with open(self.path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("ref-dir=/a=b\n", text)
        self.assertIn("missing=2\n", text)
        d = config.defaults(got)
        self.assertEqual((d["speed"], d["jobs"], d["match_loudness"], d["stem_cache"]), ("1001/960", 2, False, 0.0))

    def test_refusals(self):
        for bad in ({"fill": "loud"}, {"nope": "1"}, {"jobs": "0"}, {"stem-cache": "-1"}):
            with self.assertRaises(MediaError):
                config.save(bad)
        self.assertFalse(os.path.exists(self.path))
        self.write("fill=0\nsettings=3\n")          # an older window's: neither read nor written
        self.assertEqual(config.load(), {})
        with self.assertRaises(MediaError):
            config.save({"fill": "ref"})

    def run_batch(self, *argv):
        with mock.patch.object(batch_mod, "batch", return_value={"episodes": []}) as b, \
                mock.patch("builtins.print"), mock.patch.object(cli, "voices_ready"):
            cli.main(["batch", "--ref-dir", "r", "--out-dir", "o", *argv])
        return b.call_args

    def test_nothing_saved(self):
        for ready, want in ((True, ("me", "stems")), (False, ("silence", "signalsmith"))):
            with mock.patch.object(config, "stems_ready", return_value=ready):
                o = self.run_batch().args[3]
            self.assertEqual((o.fill, o.keep_engine, o.pitch, o.speed), (*want, "auto", "auto"))

    def test_command_line_wins(self):
        self.write("missing=0\njobs=3\nformat=0\nbit-depth=2\nsettings=4\n")
        c = self.run_batch()
        self.assertEqual((c.args[3].fill, c.kwargs["jobs"], c.args[3].bit_depth), ("me", 3, None))
        c = self.run_batch("--fill", "ref", "-j", "1", "--format", "wav")
        self.assertEqual((c.args[3].fill, c.kwargs["jobs"], c.args[3].bit_depth), ("ref", 1, "32f"))
        self.assertEqual(self.run_batch("--progress").args[3].fill, "silence")   # the window's own runs


class ConsoleKeys(unittest.TestCase):
    """A key pressed in a real console (Windows) or terminal (Linux), without Enter."""

    def wait_for(self, press):
        got, came = [], threading.Event()
        with console.Keys(lambda c: (got.append(c), came.set())):
            press()
            came.wait(5)
        self.assertEqual(got, ["s"])

    @unittest.skipUnless(sys.platform == "win32", "Windows")
    def test_windows(self):
        import subprocess
        # a console of its own, and a key event as the keyboard's (ungetwch is not seen by kbhit)
        code = """
import ctypes, struct, threading
from ctypes import wintypes
from losslesssync.app.console import Keys
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.restype = wintypes.HANDLE
h = wintypes.HANDLE(k.CreateFileW("CONIN$", 0xC0000000, 3, None, 3, 0, None))
got, came, n = [], threading.Event(), wintypes.DWORD()
with Keys(lambda c: (got.append(c), came.set())):
    key = struct.pack("<HHiHHHHI", 1, 0, 1, 1, 0x53, 0x1F, ord("S"), 0)
    if not k.WriteConsoleInputW(h, key, 1, ctypes.byref(n)):
        raise ctypes.WinError(ctypes.get_last_error())
    came.wait(10)
raise SystemExit(0 if got == ["s"] else f"got {got}")
"""
        r = subprocess.run([sys.executable, "-c", code], stderr=subprocess.PIPE, text=True, check=False, cwd=ROOT,
                           env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")},
                           creationflags=0x10)   # CREATE_NEW_CONSOLE
        self.assertEqual(r.returncode, 0, r.stderr)

    @unittest.skipIf(sys.platform == "win32", "Linux")
    def test_linux(self):
        import pty
        import termios
        ours, theirs = pty.openpty()
        with os.fdopen(theirs, "r") as term, mock.patch.object(sys, "stdin", term):
            was = termios.tcgetattr(theirs)
            self.wait_for(lambda: os.write(ours, b"S"))
            now = termios.tcgetattr(theirs)
            now[3] &= ~getattr(termios, "PENDIN", 0x20000000 if sys.platform == "darwin" else 0)   # set by macOS itself
            self.assertEqual(now, was)
        os.close(ours)


@unittest.skipUnless(shutil.which("rclone"), "no rclone (lls test brings it)")
class Storage(unittest.TestCase):
    """A folder somewhere else (rclone's alias of a local one): the batch, claims and the worker."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        for n in ("refs/Show S01E01 EN.mkv", "refs/Show S01E02 EN.mkv", "dubs/Show S01E01 PT.mkv",
                  "dubs/Show S01E02 PT.mkv"):
            p = os.path.join(self.d, "there", *n.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(n)
        conf = os.path.join(self.d, "rclone.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(f"[far]\ntype = alias\nremote = {os.path.join(self.d, 'there')}\n")
        for p in (mock.patch.dict(os.environ, {"RCLONE_CONFIG": conf}), mock.patch.object(storage, "SETTLE_S", 0.0),
                  mock.patch.object(worker, "POLL_S", 0.05),
                  mock.patch.object(storage, "HELD", os.path.join(self.d, "held")),
                  mock.patch.object(remote, "CACHE", os.path.join(self.d, "cache"))):
            p.start()
            self.addCleanup(p.stop)
        self.ran = []

    def sync(self, ref, src, out, opt, log_fn=print, progress=None, split=None):
        with open(ref) as f:
            self.ran.append(f.read()[-10:-7])
        if self.bad and self.bad in src:
            raise RuntimeError("bad file")
        open(out, "wb").close()
        rep = {"reference": ref, "source": src, "output": out, "coverage_pct": 100.0, "gaps": [], "dropouts": [],
               "segments": [], "verify": {"median_abs_ms": 0.1, "p95_abs_ms": 20.0, "max_abs_ms": 20.0, "points": []}}
        with open(opt.report, "w", encoding="utf-8") as f:
            json.dump(rep, f)
        return rep

    bad = ""

    def run_far(self, **kw):
        said = []
        with mock.patch.object(batch_mod, "sync", side_effect=self.sync), \
                mock.patch.object(batch_mod, "episode_html", return_value=None):
            got = remote.run("far:refs", "far:dubs", "far:out", Options(), log_fn=said.append, **kw)
        return got, said

    def there(self, *more):
        return sorted(os.listdir(os.path.join(self.d, "there", *more)))

    def test_names(self):
        for p in ("far:refs", "s3:b/c", "my drive:x", ":sftp,host=h:x", "far:"):
            self.assertTrue(storage.is_remote(p), p)
        for p in ("C:\\refs", "c:/refs", "refs", "./a:b", "/a/bc:d", "", None, "..\\x"):
            self.assertFalse(storage.is_remote(p), p)

    def test_batch(self):
        self.bad = "E02"
        got, _ = self.run_far()
        self.assertEqual([e["status"] for e in got["episodes"]], ["ok", "error"])
        self.assertEqual(self.there("out", ".claims"), [])
        self.assertEqual(os.listdir(remote.CACHE), [])
        self.bad = ""
        got, _ = self.run_far()                         # only what is missing
        self.assertEqual(self.ran, ["E01", "E02", "E02"])
        self.assertEqual([e["status"] for e in got["episodes"]], ["ok", "ok"])
        with open(os.path.join(self.d, "there", "out", "Show S01E02 PT_synced.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["reference"], "far:refs/Show S01E02 EN.mkv")
        with mock.patch("builtins.print") as said:
            cli.main(["review", "far:out", "S01E01", "--ok"])
            cli.main(["review", "far:out"])
        self.assertIn("1 OK, 1 to review, 0 failed", said.call_args.args[0])

    def test_left_to_the_machine_that_has_it(self):
        held = storage.Claim(storage.Folder("far:out"), "Show S01E01 PT_synced")
        self.assertTrue(held.take())
        self.assertFalse(storage.Claim(storage.Folder("far:out"), "Show S01E01 PT_synced").take())
        got, said = self.run_far()
        self.assertEqual([e["episode"] for e in got["episodes"]], ["s1e2"])
        self.assertIn("s1e1 is being done by another machine", said)
        with mock.patch.object(storage, "STALE_S", -1.0):      # that machine is gone
            self.assertEqual(len(self.run_far()[0]["episodes"]), 2)
        held.drop()

    def test_one_of_many_claims_it(self):
        with mock.patch.object(storage, "SETTLE_S", 3.0):
            claims = [storage.Claim(storage.Folder("far:out"), "x") for _ in range(4)]
            won = []
            ts = [threading.Thread(target=lambda c=c: won.append(c.take())) for c in claims]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(sorted(won), [False, False, False, True])
            for c in claims:
                c.drop()

    def test_one_of_two_claims_it_where_writing_is_slow(self):
        write = storage.Folder.write

        def slow(folder, name, text):
            time.sleep(0.3)
            write(folder, name, text)
        with mock.patch.object(storage, "SETTLE_S", 0.4), mock.patch.object(storage.Folder, "write", slow):
            alone = storage.Claim(storage.Folder("far:out"), "y")
            self.assertTrue(alone.take())
            alone.drop()
            claims = [storage.Claim(storage.Folder("far:out"), "x") for _ in range(2)]
            won = []
            ts = [threading.Thread(target=lambda c=c: won.append(c.take())) for c in claims]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(sorted(won), [False, True])
            for c in claims:
                c.drop()

    def test_a_claim_of_a_killed_process_ends_at_once(self):
        code = ("import os, sys; from losslesssync.app import storage; storage.SETTLE_S = 0; "
                f"storage.HELD = {storage.HELD!r}; "
                "c = storage.Claim(storage.Folder('far:out'), 'x'); print(c.take(), flush=True); os._exit(1)")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(p.stdout.strip(), "True", p.stderr)
        self.assertEqual(len(self.there("out", ".claims")), 1)
        c = storage.Claim(storage.Folder("far:out"), "x")
        self.assertTrue(c.take())
        self.assertEqual(self.there("out", ".claims"), [c.name])
        c.drop()

    def test_a_folder_there_as_the_window_runs_it(self):
        fake = [AudioStream(1, 0, "ac3", 6, 48000, "5.1", "eng", "", 60.0, 0.0)]
        opened = []
        with mock.patch.object(media, "audio_streams", side_effect=lambda p: opened.append(p) or fake), \
                mock.patch("builtins.print") as said:
            cli.main(["batch", "--ref-dir", "far:refs", "--src-dir", "far:dubs", "--out-dir", "far:out",
                      "--list-tracks"])
        lines = said.call_args.args[0].split("\n")
        self.assertIn("E\t0\ts1e1\tfar:refs/Show S01E01 EN.mkv\tfar:dubs/Show S01E01 PT.mkv\t\t", lines)
        self.assertEqual(len(opened), 4)
        self.assertTrue(all(p.startswith("http://127.0.0.1:") for p in opened), opened)
        events = []
        given = [("b", "far:refs/Show S01E02 EN.mkv", "far:dubs/Show S01E02 PT.mkv", False),
                 ("a", "far:refs/Show S01E01 EN.mkv", "far:dubs/Show S01E01 PT.mkv", False)]
        self.bad = "E01"
        got, _ = self.run_far(given=given, event=lambda *a: events.append(a))
        self.assertEqual([e["episode"] for e in got["episodes"]], ["a", "b"])
        self.assertEqual([e[:2] for e in events if e[1] != "run"], [(0, "review"), (1, "failed")])
        events.clear()
        self.run_far(given=given[:1], event=lambda *a: events.append(a))      # done before
        self.assertEqual([e[:2] for e in events], [(0, "review")])
        self.assertEqual(self.ran, ["E02", "E01"])
        self.run_far(given=[(*given[0][:3], True)])
        self.assertEqual(self.ran, ["E02", "E01", "E02"])

    def test_files_there(self):
        with storage.Reach() as at:
            self.assertEqual(at("here.mkv"), "here.mkv")
            url = at("far:dubs/Show S01E01 PT.mkv")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url) as f:
                self.assertEqual(f.read(), b"dubs/Show S01E01 PT.mkv")
        self.assertEqual(storage.split("far:a/b\\c.mkv"), ("far:a/b", "c.mkv"))
        self.assertEqual(storage.split("far:c.mkv"), ("far:", "c.mkv"))

    def test_a_claim_that_does_not_show_is_no_claim(self):
        with mock.patch.object(storage.Folder, "list", return_value={}):
            with self.assertRaisesRegex(storage.StorageError, "does not keep"):
                storage.Claim(storage.Folder("far:out"), "x").take()

    def ask(self, separate, model="m.ckpt"):
        src, out = os.path.join(self.d, "in.flac"), os.path.join(self.d, "voice.flac")
        with open(src, "wb") as f:
            f.write(b"audio")
        with mock.patch.object(worker, "separate", side_effect=separate), mock.patch.object(worker, "note"), \
                mock.patch.dict(os.environ):
            t = threading.Thread(target=worker.serve, args=("far:queue", 0.1))
            t.start()
            try:
                worker.ask("far:queue", src, out, model)
            finally:
                t.join()
        with open(out, "rb") as f:
            return f.read()

    def test_worker(self):
        def separate(src, out, model, models):
            with open(src, "rb") as f, open(out, "wb") as g:
                g.write(f.read() + model.encode())
        self.assertEqual(self.ask(separate), b"audiom.ckpt")
        self.assertEqual(self.there("queue"), [".claims"])

    def test_queue_named_from_another_folder(self):
        ns = types.SimpleNamespace(separate_at="queue")
        with mock.patch.dict(os.environ):
            cli.separate_there(ns)
            self.assertEqual(os.environ["LLS_SEPARATE_AT"], os.path.abspath("queue"))
            ns.separate_at = "far:queue"
            cli.separate_there(ns)
            self.assertEqual(os.environ["LLS_SEPARATE_AT"], "far:queue")

    def test_worker_failure(self):
        with self.assertRaisesRegex(storage.StorageError, "no memory"):
            self.ask(RuntimeError("no memory"))
        with self.assertRaisesRegex(storage.StorageError, "not a model"):
            self.ask(None, "../../x.ckpt")
        self.assertEqual(self.there("queue"), [".claims"])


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


class Setup(unittest.TestCase):
    def test_here_unless_asked(self):
        with mock.patch.object(NoSetup.tool(), "LOCAL", os.path.join(tempfile.gettempdir(), "lls-none")):
            self.assertEqual(NoSetup.tool().mode(), "pc")

    def test_torch_named(self):
        with mock.patch.dict(os.environ, {"LLS_TORCH": "cu130"}):
            self.assertEqual(NoSetup.tool().torch_variant()[0], "cu130")

    def test_torch_without_nvidia_smi(self):
        t = NoSetup.tool()
        with tempfile.TemporaryDirectory() as d:
            version = os.path.join(d, "version")
            with open(version, "w") as f:
                f.write("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.45.04  Release Build\n")
            with mock.patch.dict(os.environ, {"LLS_TORCH": ""}), mock.patch.object(t, "PLAT", "linux-x64"), \
                    mock.patch.object(t.shutil, "which", return_value=None), \
                    mock.patch.object(t, "NVIDIA_VERSION", (version,)):
                for dev, want in (("2882", "cu132"), ("1b80", "cu126")):
                    self.assertEqual(t.torch_variant([("nvidia", dev, "")])[0], want)

    def test_macos_stems(self):
        t = NoSetup.tool()
        with mock.patch.dict(os.environ, {"LLS_TORCH": ""}), mock.patch.object(t, "PLAT", "macos-arm64"):
            self.assertEqual(t.torch_variant()[0], "mps")
        with mock.patch.object(t, "PLAT", "macos-x64"), mock.patch.object(t, "uv") as uv:
            with self.assertRaisesRegex(t.Fail, "Intel Macs"):
                t.setup_stems(False)
        uv.assert_not_called()

    def test_release_file(self):
        import io
        t = NoSetup.tool()
        with mock.patch.object(t.urllib.request, "urlopen", return_value=io.BytesIO(b"abc  x\n")), \
                mock.patch.object(t, "fetch", return_value=b"data") as fetch:
            self.assertEqual(t.release_file("tag", "x"), b"data")
        fetch.assert_called_once_with(t.RELEASES + "/tag/x", "abc")
        with mock.patch.object(t.urllib.request, "urlopen", side_effect=t.urllib.error.URLError("404")):
            self.assertIsNone(t.release_file("tag", "x"))


class NoSetup(unittest.TestCase):
    """LLS_NO_SETUP: tools/lls.py ensure() reports what needs repair and never repairs it."""

    @staticmethod
    def tool():
        with mock.patch.object(sys, "path", [os.path.join(ROOT, "tools"), *sys.path]):
            import lls
        return lls

    def run_ensure(self, env, stale):
        t = self.tool()
        repairs = []
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(t, "root_stamp", return_value="elsewhere" if stale else t.LOCAL), \
                mock.patch.object(t, "venv_fresh", return_value=not stale), \
                mock.patch.object(t, "has_rubberband", return_value=not stale), \
                mock.patch.object(t, "relocate", side_effect=lambda: repairs.append("relocate")), \
                mock.patch.object(t, "setup_venv", side_effect=lambda: repairs.append("venv")), \
                mock.patch.object(t, "setup_ffmpeg", side_effect=lambda: repairs.append("ffmpeg")), \
                mock.patch("sys.stderr", new_callable=__import__("io").StringIO) as err:
            code = None
            try:
                t.ensure()
            except SystemExit as e:
                code = e.code
        return code, repairs, err.getvalue()

    def test_passive_probe_never_repairs(self):
        code, repairs, err = self.run_ensure({"LLS_NO_SETUP": "1"}, stale=True)
        self.assertEqual((code, repairs), (1, []))
        self.assertEqual(len(err.strip().splitlines()), 1)
        code, repairs, _ = self.run_ensure({"LLS_NO_SETUP": "1"}, stale=False)
        self.assertEqual((code, repairs), (None, []))

    def test_without_it_the_repair_happens(self):
        env = {k: v for k, v in os.environ.items() if k != "LLS_NO_SETUP"}
        with mock.patch.dict(os.environ, env, clear=True):
            code, repairs, _ = self.run_ensure({}, stale=True)
        self.assertEqual((code, repairs), (None, ["relocate", "venv", "ffmpeg"]))


def _st(i, lang, codec="ac3", ch=6, title=""):
    return AudioStream(index=i + 1, aidx=i, codec=codec, channels=ch, sample_rate=48000,
                       layout="", language=lang, title=title, duration=60.0, start_time=0.0)


class TrackMatch(unittest.TestCase):
    def pick(self, streams, want, fallback=0):
        return tracks.match(streams, tracks.signature(want), streams[fallback])

    def test_exact(self):
        want = _st(0, "por", "ac3", 6, "Dobragem")
        ss = [_st(0, "eng"), _st(1, "por", "ac3", 6, " dobragem ")]
        self.assertEqual(self.pick(ss, want), (1, True))

    def test_reordered(self):
        want = _st(1, "por", "ac3", 6)
        self.assertEqual(self.pick([_st(0, "por", "ac3", 6), _st(1, "eng")], want), (0, True))

    def test_other_codec_and_channels(self):
        want = _st(0, "por", "ac3", 6)
        ss = [_st(0, "eng"), _st(1, "por", "aac", 2), _st(2, "por", "eac3", 6)]
        self.assertEqual(self.pick(ss, want), (2, False))
        ss = [_st(0, "por", "eac3", 2), _st(1, "por", "aac", 6)]
        self.assertEqual(self.pick(ss, want), (1, False))   # channels before codec

    def test_commentary_first_is_avoided(self):
        want = _st(0, "por", "ac3", 6)
        ss = [_st(0, "por", "aac", 2, "Comentario / Commentary"), _st(1, "por", "eac3", 6)]
        self.assertEqual(self.pick(ss, want), (1, False))
        ss = [_st(0, "por", "ac3", 6, "Audio Description"), _st(1, "por", "aac", 2)]
        self.assertEqual(self.pick(ss, want), (1, False))
        # wanted is the commentary itself
        want = _st(0, "por", "aac", 2, "Commentary")
        self.assertEqual(self.pick(ss + [_st(2, "por", "aac", 2, "Commentary x")], want), (2, False))

    def test_untagged(self):
        want = _st(0, "", "ac3", 6)
        ss = [_st(0, "eng", "ac3", 6), _st(1, "und", "aac", 2)]
        self.assertEqual(self.pick(ss, want), (1, False))
        self.assertEqual(tracks.signature(ss[1])[0], "")

    def test_language_missing_uses_the_automatic_pick(self):
        want = _st(0, "por")
        ss = [_st(0, "jpn"), _st(1, "eng")]
        self.assertEqual(self.pick(ss, want, fallback=1), (1, False))

    def test_duplicates(self):
        want = _st(0, "por", "ac3", 6)
        self.assertEqual(self.pick([_st(0, "por"), _st(1, "por")], want), (0, False))

    def test_choices_counts(self):
        files = [[_st(0, "eng"), _st(1, "por")], [_st(0, "por"), _st(1, "por", "aac", 2)],
                 [_st(0, "por")], []]
        ch = tracks.choices(files)
        self.assertEqual([(sig[:2], n) for sig, n, _ in ch], [(("por", "ac3"), 3), (("eng", "ac3"), 1),
                                                              (("por", "aac"), 1)])


class BatchTracks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = self.dir.name
        self.streams = {}
        for n in (1, 2, 3):
            for lang in ("EN", "PT"):
                p = os.path.join(self.d, f"Show S01E0{n} {lang}.mkv")
                open(p, "wb").close()
                self.streams[os.path.normcase(p)] = (
                    [_st(0, "eng"), _st(1, "jpn")] if lang == "EN" else
                    [_st(0, "por", "ac3", 6)] if n == 1 else
                    [_st(0, "por", "aac", 2, "Commentary"), _st(1, "por", "eac3", 6)] if n == 2 else
                    [_st(0, "eng")])
        patch = mock.patch.object(batch_mod.media, "audio_streams", side_effect=self.probe)
        patch.start()
        self.addCleanup(patch.stop)

    def probe(self, p):
        ss = self.streams[os.path.normcase(p)]
        if ss is None:   # what ffprobe says about a corrupt file
            raise MediaError(f"command failed (1): ffprobe -show_streams {p}\n{p}: Invalid data found "
                             f"when processing input")
        return ss

    def path(self, name):
        return os.path.join(self.d, name)

    def break_file(self, name):
        self.streams[os.path.normcase(self.path(name))] = None

    def run_whole(self, **kw):
        """batch() with the sync itself replaced: writes a report and the output."""
        ran = []

        def sync(ref, src, out, opt, log_fn=print, progress=None, split=None):
            ran.append((episode_key(os.path.basename(src)), opt.src_track))
            for f in (0.0, 0.5):
                progress("decode", f)
            open(out, "wb").close()
            late = 40.0 if "E02" in src else 0.1
            rep = {"reference": ref, "source": src, "output": out, "coverage_pct": 100.0, "gaps": [], "dropouts": [],
                   "verify": {"median_abs_ms": 0.1, "p95_abs_ms": 0.1, "max_abs_ms": late,
                              "points": [[3.0 + 5 * i, -late if i in (4, 5) else 0.1] for i in range(12)]}}
            with open(opt.report, "w", encoding="utf-8") as f:
                json.dump(rep, f)
            return rep
        out = os.path.join(self.d, "out")
        with mock.patch.object(batch_mod, "sync", side_effect=sync):
            batch_mod.batch(self.d, self.d, out, Options(ext_python="x"), log_fn=lambda m: None, **kw)
        return ran, out

    def test_only(self):
        self.assertEqual(self.run_whole(only=batch_mod.only("S01E01, 1x03"))[0], [("s1e1", None), ("s1e3", None)])
        keys = ["s1e1", "s1e2", "s1e3", "s2e1", "special"]
        self.assertEqual(batch_mod.only("S01E02-S02E01")(keys), {"s1e2", "s1e3", "s2e1"})
        self.assertEqual(batch_mod.only("S01E01-E02,special")(keys), {"s1e1", "s1e2", "special"})
        with self.assertRaises(MediaError):
            batch_mod.only("S01E09")(keys)

    def test_track_by_words(self):
        m = {"ref": {"kind": None, "files": {}}, "src": {"kind": None, "files": {}, "words": "pt 6ch"}}
        ran, _ = self.run_whole(track_map=m)
        self.assertEqual(ran, [("s1e1", 0), ("s1e2", 1)])        # E03 has no such track: it fails alone
        self.assertEqual([(e["key"], bool(e["error"])) for e in show.results(os.path.join(self.d, "out"))],
                         [("s1e1", False), ("s1e2", False), ("s1e3", True)])

    def test_skip(self):
        w = console.Watch()
        w.draw = lambda: None
        w.progress = lambda f, label: w.key("s") if label.startswith("s1e2 ") else None
        ran, out = self.run_whole(skip=w.skip, progress=w.progress)
        self.assertEqual([k for k, _ in ran], ["s1e1", "s1e2", "s1e3"])
        self.assertEqual([e["key"] for e in show.results(out)], ["s1e1", "s1e3"])

    def test_review(self):
        _, out = self.run_whole()
        eps = show.results(out)
        text = "\n".join(show.review_text(out, eps))
        self.assertIn("S01E02  Show S01E02 PT.mkv\n   1  0:20-0:31  plays 40 ms late\n", text)
        self.assertIn("2 OK, 1 to review, 0 failed", text)
        with mock.patch("builtins.print"):
            cli.main(["review", out, "S01E02", "--ok"])
        self.assertIn("3 OK, 0 to review, 0 failed", "\n".join(show.review_text(out, show.results(out))))
        with self.assertRaises(MediaError):
            show.choose(eps, ["S01E09"])

    def test_folder_tracks(self):
        text = show.folder_tracks(self.d, self.d, ("eng", "jpn"))
        self.assertEqual(text[:3], ["S01E01", "  reference  Show S01E01 EN.mkv  a:0 ENG, AC3, 6 ch",
                                    "  dub        Show S01E01 PT.mkv  a:0 POR, AC3, 6 ch"])

    def test_listing(self):
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))
        self.assertEqual([e["key"] for e in got["episodes"]], ["s1e1", "s1e2", "s1e3"])
        c = got["src"]["choices"][0]
        self.assertEqual((c["language"], c["codec"], c["count"]), ("por", "ac3", 1))
        picks = {(x["language"], x["codec"]): x["picks"] for x in got["src"]["choices"]}
        self.assertEqual(picks[("por", "ac3")], [[0, True], [1, False], [0, False]])
        self.assertEqual(got["ref"]["choices"][0]["picks"], [[0, True]] * 3)
        text = listing_lines(got)
        self.assertEqual(sum(x.startswith("E\t") for x in text), 3)
        self.assertTrue(any(x.startswith("C\tsrc\t1\tpor\tac3\t6\t") and x.endswith("0:1,1:0,0:0")
                            for x in text))

    def test_unreadable_file_does_not_fail_the_listing(self):
        self.break_file("Show S01E02 PT.mkv")
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))
        ep = got["episodes"][1]
        # the short reason only: no path, no command line
        self.assertEqual((ep["ref_error"], ep["src_error"]), ("", "Invalid data found when processing input"))
        self.assertEqual(ep["src_tracks"], [])
        self.assertEqual(got["src"]["choices"][0]["picks"][1], [-1, False])
        # both files of a pair bad: each role has its own error
        self.break_file("Show S01E02 EN.mkv")
        ep = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))["episodes"][1]
        self.assertTrue(ep["ref_error"] and ep["src_error"])
        line = [x for x in listing_lines(batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn")))
                if x.startswith("E\t1\t")][0]
        self.assertEqual(line.split("\t")[5:], [ep["ref_error"], ep["src_error"]])

    def test_listing_adds_a_chosen_kind_nobody_has(self):
        m = self.map_file(self.src_map(["por", "ac3", 2, "x"]))
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"), track_map=m)
        c = got["src"]["choices"][-1]
        self.assertEqual((c["language"], c["codec"], c["channels"], c["title"], c["count"]), ("por", "ac3", 2, "x", 0))
        self.assertEqual([p[0] for p in c["picks"]], [0, 1, 0])
        # a kind that is there is not added twice; no map: nothing added
        m = self.map_file(self.src_map(self.POR_AC3))
        n = len(batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))["src"]["choices"])
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"), track_map=m)
        self.assertEqual(len(got["src"]["choices"]), n)

    def run_batch(self, data, **kw):
        """Runs the batch with the map `data` (None: no map); the episodes are faked."""
        seen, logs = {}, []

        def fake(ref, src, out, rep, lp, opt, *a):
            seen[os.path.basename(src)] = (opt.ref_track, opt.src_track)
            return {"status": "ok", "seconds": 0.0, "coverage_pct": 100.0, "median_ms": 0.1,
                    "p95_ms": 0.2, "dropouts": 0}
        track_map = self.map_file(data) if data is not None else None
        with mock.patch.object(batch_mod, "run_episode", side_effect=fake), \
                mock.patch.object(batch_mod, "episode_html", return_value=None):
            summary = batch_mod.batch(self.d, self.d, os.path.join(self.d, "out"),
                                      Options(pitch="resample", src_track=kw.pop("src_track", None)),
                                      track_map=track_map, log_fn=logs.append, **kw)
        return seen, logs, summary

    def map_file(self, data):
        p = self.path("map.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return batch_mod.load_track_map(p)

    POR_AC3 = ["por", "ac3", 6, ""]
    POR_EAC3 = ["por", "eac3", 6, ""]

    def src_map(self, kind=None, files=None):
        return {"ref": {"kind": None, "files": {}}, "src": {"kind": kind, "files": files or {}}}

    def test_hand_pick_is_kept(self):
        # Windows paths compare without case
        name = "show s01e02 pt.MKV" if os.name == "nt" else "Show S01E02 PT.mkv"
        pick = {self.path(name): {"aidx": 1, "kind": self.POR_EAC3}}
        seen, logs, _ = self.run_batch(self.src_map(None, pick), src_track=0)
        self.assertEqual(seen["Show S01E02 PT.mkv"], (None, 1))
        self.assertEqual(seen["Show S01E01 PT.mkv"], (None, 0))     # the option for the rest
        self.assertFalse([x for x in logs if "warning" in x])

    def test_stale_hand_pick_is_found_by_kind(self):
        # the pick said a:0, but a:0 is the commentary now: the eac3 one is found
        pick = {self.path("Show S01E02 PT.mkv"): {"aidx": 0, "kind": self.POR_EAC3}}
        seen, logs, _ = self.run_batch(self.src_map(None, pick))
        self.assertEqual(seen["Show S01E02 PT.mkv"], (None, 1))
        self.assertEqual([x for x in logs if "by hand" in x][0][:34], "warning: s1e2: the src track picke")

    def test_kind_reaches_every_file_and_warns_when_not_exact(self):
        seen, logs, _ = self.run_batch(self.src_map(self.POR_AC3))
        self.assertEqual([seen[f"Show S01E0{n} PT.mkv"][1] for n in (1, 2, 3)], [0, 1, 0])
        warns = [x for x in logs if "no exact match" in x]
        self.assertEqual(len(warns), 2)
        self.assertTrue(warns[0].startswith("warning: s1e2: no exact match for the chosen src track, using a:1"))

    def test_unprobeable_file_fails_alone(self):
        self.break_file("Show S01E02 PT.mkv")
        seen, logs, summary = self.run_batch(self.src_map(self.POR_AC3))
        self.assertTrue([x for x in logs if x.startswith("[") and "/3] s1e2 error" in x])
        self.assertEqual(sorted(seen), ["Show S01E01 PT.mkv", "Show S01E03 PT.mkv"])
        status = {e["episode"]: e["status"] for e in summary["episodes"]}
        self.assertEqual(status, {"s1e1": "ok", "s1e2": "error", "s1e3": "ok"})
        # a file the map asks nothing of is not probed, so it does not fail
        seen, _, _ = self.run_batch(self.src_map(None, {}))
        self.assertEqual(len(seen), 3)

    def test_hand_pick_of_a_file_not_in_the_batch_warns(self):
        pick = {self.path("Show S09E09 PT.mkv"): {"aidx": 0, "kind": self.POR_AC3}}
        _, logs, _ = self.run_batch(self.src_map(None, pick))
        self.assertIn("warning: Show S09E09 PT.mkv: hand-picked track ignored, the file is not in this batch", logs)

    def test_no_map_probes_nothing(self):
        self.streams.clear()
        seen, _, _ = self.run_batch(None)
        self.assertEqual(set(seen.values()), {(None, None)})

    def pairs(self, *rows):
        p = self.path("pairs.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump([{"key": k, "ref": self.path(r), "src": self.path(s), "redo": redo}
                       for k, r, s, redo in rows], f)
        return batch_mod.load_pairs(p)

    def test_files_without_a_pair_are_listed(self):
        os.remove(self.path("Show S01E02 PT.mkv"))
        for name in ("Show S01E10 EN.mkv", "Show S01E03 PT v2.mkv"):
            open(self.path(name), "wb").close()
            self.streams[os.path.normcase(self.path(name))] = [_st(0, "eng")]
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))
        name = os.path.basename
        self.assertEqual([(e["key"], name(e["ref"]), name(e["src"])) for e in got["episodes"]], [
            ("s1e1", "Show S01E01 EN.mkv", "Show S01E01 PT.mkv"), ("s1e2", "Show S01E02 EN.mkv", ""),
            ("s1e3", "Show S01E03 EN.mkv", ""), ("s1e3", "", "Show S01E03 PT v2.mkv"),
            ("s1e3", "", "Show S01E03 PT.mkv"), ("s1e10", "Show S01E10 EN.mkv", "")])
        self.assertEqual(got["episodes"][1]["src_error"], "")
        self.assertEqual(got["src"]["choices"][0]["picks"][1], [-1, False])
        # the run takes the pairs alone
        seen, _, _ = self.run_batch(None)
        self.assertEqual(list(seen), ["Show S01E01 PT.mkv"])

    def test_given_pairs_and_events(self):
        out = self.path("out")
        os.makedirs(out)
        for n in (1, 2):
            base = os.path.join(out, f"Show S01E0{n} PT_synced")
            open(base + ".flac", "wb").close()
            with open(base + ".json", "w") as f:
                json.dump({}, f)
        given = self.pairs(("s1e3", "Show S01E03 EN.mkv", "Show S01E02 PT.mkv", True),
                           ("s1e1", "Show S01E01 EN.mkv", "Show S01E01 PT.mkv", False))
        events = []
        seen, _, summary = self.run_batch(None, given=given, event=lambda *a: events.append(a),
                                          progress=lambda *a: None)
        self.assertEqual(list(seen), ["Show S01E02 PT.mkv"])     # the done one is left alone
        self.assertEqual([e["episode"] for e in summary["episodes"]], ["s1e3", "s1e1"])
        self.assertIn((0, "ok"), events)
        self.assertEqual([e[1] for e in events if e[0] == 1], ["ok"])

    def test_stop_file(self):
        stop = self.path("stop")

        def event(n, state, *more):
            open(stop, "w").close()
        seen, _, summary = self.run_batch(None, event=event, progress=lambda *a: None, stop_file=stop)
        self.assertEqual(list(seen), ["Show S01E01 PT.mkv"])
        self.assertEqual([e["episode"] for e in summary["episodes"]], ["s1e1"])

    def test_accepted_episode_is_ok(self):
        from losslesssync.app.listen import accept
        rep = self.path("a.json")
        with open(rep, "w") as f:
            json.dump({"reference": "r", "source": "s", "gaps": [], "segments": [], "speed": 1.0,
                       "coverage_pct": 50.0, "verify": {"median_abs_ms": 9.0, "p95_abs_ms": 9.0}}, f)
        with open(self.path("batch_summary.json"), "w") as f:
            json.dump({"episodes": [{"episode": "s1e1", "status": "ok", "report": rep, "check": ["x"]}]}, f)
        accept(rep)
        with open(rep) as f:
            r = {"status": "ok", **summarize(json.load(f))}
        self.assertEqual(needs_check(r, 2.0), [])
        with open(self.path("index.html")) as f:
            self.assertNotIn("REVIEW", f.read())

    def test_bad_pairs(self):
        one = ("Show S01E01 EN.mkv", "Show S01E01 PT.mkv", False)
        with self.assertRaises(MediaError):     # both would write one output
            self.pairs(("a", *one), ("b", *one))
        got = self.pairs(("a", *one), ("a", "Show S01E02 EN.mkv", "Show S01E02 PT.mkv", False))
        self.assertEqual([g[0] for g in got], ["a", "a (2)"])

    def test_invalid_map_stops(self):
        for bad in ({"src": {"kind": ["por", "ac3"], "files": {}}},
                    {"src": {"kind": None, "files": {"x": {"aidx": "1", "kind": self.POR_AC3}}}},
                    {"src": {"kind": None, "files": {"x": {"aidx": 1}}}}):
            with self.subTest(bad), self.assertRaises(MediaError):
                self.map_file(bad)
        bad = self.path("bad.json")
        with open(bad, "w") as f:
            f.write("{nope")
        with self.assertRaises(MediaError):
            batch_mod.load_track_map(bad)
        with self.assertRaises(MediaError):
            batch_mod.load_track_map(self.path("missing.json"))

    def test_skipped_episode_made_with_another_track_warns(self):
        out = os.path.join(self.d, "out")
        os.makedirs(out)
        for n in (1, 2, 3):
            base = os.path.join(out, f"Show S01E0{n} PT_synced")
            open(base + ".flac", "wb").close()
            with open(base + ".json", "w") as f:
                json.dump({"reference_track": 0, "source_track": 0}, f)
        _, logs, _ = self.run_batch(self.src_map(self.POR_AC3))
        warns = [x for x in logs if "another track" in x]
        self.assertEqual(warns, ["warning: s1e2 was made with another track (a:0); "
                                 "use --overwrite to redo it"])
        self.assertTrue(os.path.exists(os.path.join(out, "Show S01E02 PT_synced.flac")))
        # nothing asked: nothing probed, nothing said
        self.streams.clear()
        _, logs, _ = self.run_batch(None)
        self.assertFalse([x for x in logs if "another track" in x])
        # asked for, but the file cannot be probed: ignored
        _, logs, _ = self.run_batch(self.src_map(self.POR_AC3))
        self.assertFalse([x for x in logs if "another track" in x])


class TrackLanguages(unittest.TestCase):
    def test_same_language_other_tag(self):
        want = _st(0, "pt", "ac3", 6)
        ss = [_st(0, "eng"), _st(1, "por", "ac3", 6)]
        self.assertEqual(tracks.match(ss, tracks.signature(want), ss[0]), (1, False))
        self.assertEqual(tracks.lang_base("pt-BR"), "por")
        for a, b in (("ger", "deu"), ("de", "deu"), ("fre", "fra"), ("en", "eng"), ("ja", "jpn")):
            self.assertEqual(tracks.lang_base(a), tracks.lang_base(b))
        self.assertEqual(tracks.lang_base("und"), "")

    def test_exact_tag_before_channels_and_codec(self):
        want = _st(0, "pt-PT", "ac3", 6)
        ss = [_st(0, "pt-BR", "ac3", 6), _st(1, "pt-PT", "aac", 2)]
        self.assertEqual(tracks.match(ss, tracks.signature(want), ss[0]), (1, False))
        # the title rule stays ahead of the tag
        ss = [_st(0, "pt-BR", "ac3", 6, "Dobragem"), _st(1, "pt-PT", "ac3", 6)]
        self.assertEqual(tracks.match(ss, tracks.signature(_st(0, "pt-PT", "ac3", 6, "dobragem")), ss[1]), (0, False))

    def test_comentarios_is_an_extra_track(self):
        want = _st(0, "por", "ac3", 6)
        ss = [_st(0, "por", "ac3", 6, "Comentários do realizador"), _st(1, "por", "aac", 2)]
        self.assertEqual(tracks.match(ss, tracks.signature(want), ss[0]), (1, False))


class Packaged(unittest.TestCase):
    def test_a_package_keeps_its_data_outside(self):
        code = "import losslesssync as s; print(s.PACKAGED, s.LLS, s.BIN, s.venv_python('venv'), sep='\\n')"
        with tempfile.TemporaryDirectory() as d:
            d = os.path.realpath(d)   # macOS: /var is a link to /private/var
            os.makedirs(os.path.join(d, "src", "losslesssync"))
            shutil.copy(os.path.join(ROOT, "src", "losslesssync", "__init__.py"),
                        os.path.join(d, "src", "losslesssync"))

            def ask(**env):
                base = {k: v for k, v in os.environ.items() if k not in ("LLS_HOME", "XDG_DATA_HOME")}
                r = subprocess.run([sys.executable, "-B", "-c", code], cwd=d,
                                   env={**base, "PYTHONPATH": os.path.join(d, "src"), **env},
                                   capture_output=True, text=True, check=True)
                return r.stdout.splitlines()

            self.assertEqual(ask()[:2], ["False", os.path.join(d, ".lls")])
            os.mkdir(os.path.join(d, "bundle"))
            home, shared = os.path.join(d, "home"), os.path.join(d, "xdg")
            packaged, data, bin_, py = ask(LLS_HOME=home, XDG_DATA_HOME=shared)
            self.assertEqual((packaged, data, bin_), ("True", home, os.path.join(d, "bundle", "bin")))
            self.assertEqual(py, os.path.join(d, "bundle", "python", "bin", "python3.14"))
            self.assertEqual(ask(XDG_DATA_HOME=shared)[1], os.path.join(shared, "losslesssync"))
            fallback = os.path.join(os.path.expanduser("~/.local/share"), "losslesssync")
            self.assertEqual(ask(XDG_DATA_HOME="relative")[1], fallback)

    def test_old_software_vulkan_is_left_out(self):
        lls = NoSetup.tool()
        with tempfile.TemporaryDirectory() as d:
            def driver(name, version):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    json.dump({"ICD": {"api_version": version, "library_path": "x.so"}}, f)
                return os.path.join(d, name)
            self.assertIsNone(lls.vulkan_drivers([d, os.path.join(d, "missing")]))
            driver("lvp_icd.x86_64.json", "1.3.255")
            self.assertEqual(lls.vulkan_drivers([d]), "/nonexistent")
            radeon = driver("radeon_icd.x86_64.json", "1.3.255")
            self.assertEqual(lls.vulkan_drivers([d]), radeon)
            driver("lvp_icd.x86_64.json", "1.4.305")
            self.assertIsNone(lls.vulkan_drivers([d]))

    def test_native_v3_only_where_the_cpu_runs_it(self):
        with tempfile.TemporaryDirectory() as d:
            base, v3 = os.path.join(d, native._EXE), os.path.join(d, "lls-dsp-v3")
            for p in (base, v3):
                open(p, "wb").close()
            with mock.patch.object(native, "PACKAGED", True), mock.patch.object(native, "BIN", d), \
                    mock.patch.dict(os.environ, {"LOSSLESSSYNC_DSP": ""}):
                for level, want in (("x86-64-v3", v3), ("generic", base)):
                    with mock.patch.object(native, "_cpu_level", return_value=level), \
                            mock.patch.object(native, "LOCAL", d), mock.patch.object(native, "ROOT", d):
                        self.assertEqual(native.dsp.__wrapped__(), want)


if __name__ == "__main__":
    unittest.main()
