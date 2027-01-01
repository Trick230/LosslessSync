"""Features, segments, drift and cut points."""
import unittest

import numpy as np

from losslesssync.sync.cuts import best_cut
from losslesssync.sync.features import frame_positions, mel_filterbank, pool
from losslesssync.sync.segments import (
    FLUX_BLOCK,
    FLUX_HOP,
    Segment,
    _flux_bands,
    drop_ref_nested,
    fine_measure,
    flux_slice,
    residual_drift,
)
from losslesssync.sync.speed import Anchor


class DropRefNested(unittest.TestCase):
    @staticmethod
    def seg(t0, t1, n, offset, method):
        return Segment([Anchor(float(t) - offset, float(t), 1.0, 2.0) for t in np.linspace(t0, t1, n)], offset,
                       method=method)

    def kept(self, *segs):
        return [s.offset for s in drop_ref_nested(list(segs), 1.0, 4.0)]

    def test_rhythm_some_beats_away_gives_way_to_exact_timing(self):
        a, b = self.seg(552, 719, 27, 3.505, "phat"), self.seg(721, 858, 27, 3.517, "phat")
        self.assertEqual(self.kept(a, self.seg(640, 889, 7, 3.220, "flux"), b), [3.505, 3.517])

    def test_rhythm_stays_beside_exact_timing(self):
        a = self.seg(552, 719, 27, 3.505, "phat")
        self.assertEqual(self.kept(a, self.seg(700, 889, 7, 3.220, "flux")), [3.505, 3.220])

    def test_rhythm_with_more_anchors_stays(self):
        a = self.seg(640, 700, 5, 3.505, "phat")
        self.assertEqual(self.kept(a, self.seg(630, 720, 20, 3.220, "flux")), [3.220])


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
