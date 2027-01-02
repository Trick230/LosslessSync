"""Corrupted codec frames mended in the decoded recording."""
import os
import tempfile
import unittest

import numpy as np

from losslesssync.audio import mend
from losslesssync.audio.wavio import WavWriter, read_info

SR = 48000
L = round(0.024 * SR)


def programme(stop=None):
    """70 s of a voice-like tone over soft noise, with hissing consonants and sharp hits."""
    rng = np.random.default_rng(0)
    t = np.arange(70 * SR) / SR
    x = 0.002 * rng.standard_normal(len(t))
    x += 0.1 * np.sin(2 * np.pi * 200 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    hiss = np.diff(rng.standard_normal(len(t) + 1)) * 0.03
    for a in range(SR, 69 * SR, SR):
        x[a:a + 5760] += hiss[a:a + 5760] * np.hanning(5760)                 # an "s"
        x[a + SR // 2:a + SR // 2 + 4800] += 4 * hiss[:4800] * np.exp(-np.arange(4800) / 1500)
    if stop:
        x[stop[0]:stop[1]] = 0
    return np.stack([x, x], 1).astype(np.float32), rng


class Mend(unittest.TestCase):
    def test_clean_sound_is_left_alone(self):
        x, _ = programme()
        y = x.copy()
        self.assertEqual(mend.mend(y, SR), [])
        np.testing.assert_array_equal(x, y)

    def test_frame_is_concealed(self):
        clean, rng = programme()
        x, a = clean.copy(), round(30.3 * SR)
        x[a:a + L, 0] = 0.8 * rng.uniform(-1, 1, L)       # loud in one channel,
        x[a:a + L, 1] += 0.05 * rng.uniform(-1, 1, L)     # under the limit in the other
        spans = mend.mend(x, SR)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0][0], 30.3, delta=0.006)
        # the tone goes on: nowhere louder than the sound around it, nor a jump in it
        q = slice(a - L, a + 2 * L)
        self.assertLess(np.abs(x[q]).max(), 1.15 * np.abs(clean[q]).max())
        self.assertLess(np.abs(np.diff(x[q], axis=0)).max(), 0.02)
        self.assertGreater((x[a:a + L] ** 2).mean(), 0.5 * (clean[a:a + L] ** 2).mean())
        np.testing.assert_array_equal(x[:a - L], clean[:a - L])
        np.testing.assert_array_equal(x[a + 2 * L:], clean[a + 2 * L:])

    def test_the_whole_frame_where_one_channel_has_less_of_it(self):
        x, rng = programme()
        a = round(30.3 * SR)
        x[a:a + L // 2, 0] = 0.8 * rng.uniform(-1, 1, L // 2)
        x[a + L // 2:a + L, 0] = 0.3 * rng.uniform(-1, 1, L // 2)      # fading: not one by itself
        x[a:a + round(0.016 * SR), 1] = 0.8 * rng.uniform(-1, 1, round(0.016 * SR))
        (p, q), = mend.find(x, SR)[0]
        self.assertLessEqual(p, a)
        self.assertGreaterEqual(q, a + L)

    def test_one_frame_in_each_channel(self):
        for gap in (L // 4, L // 2, L):
            x, rng = programme()
            a = round(30.3 * SR)
            x[a:a + L, 0] = 0.8 * rng.uniform(-1, 1, L)
            x[a + gap:a + gap + L, 1] = 0.8 * rng.uniform(-1, 1, L)
            mend.mend(x, SR)
            self.assertLess(np.abs(x[a - L:a + 3 * L]).max(), 0.3, gap)

    def test_a_lone_hit_is_left_alone(self):
        for peak, tau in ((0.8, 0.002), (0.8, 0.004), (0.8, 0.008), (0.8, 0.015), (0.3, 0.015)):
            for hole in (False, True):
                rng = np.random.default_rng(1)
                x = 0.002 * rng.standard_normal((70 * SR, 1)).astype(np.float32)
                a, n = round(30.3 * SR), SR // 5
                x[a:a + n, 0] += peak * rng.uniform(-1, 1, n) * np.exp(-np.arange(n) / tau / SR)
                if hole:                                    # in an otherwise silent track
                    x[:a - SR], x[a + SR:] = 0, 0
                self.assertEqual(mend.mend(x, SR), [], (peak, tau, hole))

    def test_a_click_beside_the_frame_in_the_other_channel(self):
        a = round(30.3 * SR)
        for hops in range(-20, 21):
            x, rng = programme()
            x = x[:62 * SR]
            x[a:a + L, 0] = 0.8 * rng.uniform(-1, 1, L)
            b = a + hops * 96
            x[b:b + 48, 1] += 0.2 * rng.uniform(-1, 1, 48)
            for found in mend.find(x, SR):
                for p, q in found:
                    self.assertGreaterEqual(q - p, 0.014 * SR, hops)
                    self.assertLessEqual(q - p, 0.036 * SR, hops)

    def test_beside_a_stop_the_live_side_goes_on(self):
        a = round(30.3 * SR)
        x, rng = programme((a + L, a + 10 * L))
        x[a:a + L] = 0.8 * rng.uniform(-1, 1, (L, 1))
        self.assertEqual(len(mend.mend(x, SR)), 1)
        self.assertGreater(np.sqrt((x[a:a + L] ** 2).mean()), 0.03)
        self.assertEqual(np.abs(x[a + 2 * L:a + 9 * L]).max(), 0)

    def test_wav_in_place(self):
        x, rng = programme()
        a = round(30.3 * SR)
        x[a:a + L] = 0.8 * rng.uniform(-1, 1, (L, 1))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "a.wav")
            w = WavWriter(path, len(x), 2, SR)
            w.write(x)
            w.close()
            spans = mend.mend_wav(path)
            y = np.array(read_info(path).memmap())
            # another WAV at the times already known
            w = WavWriter(path, len(x), 2, SR)
            w.write(x)
            w.close()
            mend.mend_wav_at(path, [*spans, (-0.01, 0.01), (69.99, 70.01)])
            z = np.array(read_info(path).memmap())
        self.assertEqual(len(spans), 1)
        self.assertLess(np.abs(y[a:a + L]).max(), 0.3)
        self.assertLess(np.abs(z[a:a + L]).max(), 0.3)
        # the mono analysis copy, mended at the same times
        m = mend.mend_at(x[::3].mean(1), SR // 3, spans)
        self.assertLess(np.abs(m[a // 3:(a + L) // 3]).max(), 0.3)


if __name__ == "__main__":
    unittest.main()
