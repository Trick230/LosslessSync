"""Bridges between two offsets."""
import unittest

import numpy as np

from losslesssync.sync.bridge import candidates, decide, line_envelope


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
