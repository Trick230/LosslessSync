"""Catch-ups of a receiver after a stop: found where they are, undone without a click."""
import os
import tempfile
import unittest

import numpy as np

from losslesssync.audio.wavio import WavWriter, read_info
from losslesssync.sync import catchup

SR = 16000
STOP, LATE = 60.0, 0.36


def sound(seconds: float) -> np.ndarray:
    """Noise that falls with frequency and changes level, as speech does: never periodic, so
    every moment of it has one place."""
    rng = np.random.default_rng(5)
    n = round(seconds * SR)
    spec = np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.fft.rfftfreq(n, 1 / SR), 100)
    y = np.fft.irfft(spec, n)
    level = rng.uniform(0.1, 1, round(seconds * 5) + 1)
    return (0.1 * y / y.std() * np.interp(np.arange(n) / SR * 5, np.arange(len(level)), level)).astype(np.float32)


def caught_up(x: np.ndarray) -> np.ndarray:
    """x as the receiver gives it: nothing for 0.4 s, late after that, 24 samples (1.5 ms) left
    out of each 1536, smoothly, until it is in time again."""
    stop, late, gone = round(STOP * SR), round(LATE * SR), round(0.4 * SR)
    out = [x[:stop], np.zeros(gone, np.float32)]
    at = stop + gone - late
    while late > 0:
        part = x[at:at + 1512].copy()
        part[-64:] += (x[at + 1472:at + 1536] - part[-64:]) * np.linspace(0, 1, 64)
        out.append(part)
        at += 1536
        late -= 24
    return np.concatenate([*out, x[at:]])


class CatchUp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = sound(150.0)
        cls.rec = caught_up(cls.ref)
        cls.bases = [(0.0, STOP, 0.0), (90.0, 150.0, 0.0)]

    def test_found(self):
        self.assertEqual(len(self.rec), len(self.ref))
        got = catchup.find(self.ref, self.rec, self.bases)
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0].start, STOP + 0.4, delta=0.03)
        self.assertAlmostEqual(got[0].late, LATE, delta=0.004)
        self.assertAlmostEqual(got[0].end, STOP + 0.4 + LATE * catchup.FAST, delta=0.5)

    def test_plain_stop_left_alone(self):
        rec = self.ref.copy()
        rec[round(STOP * SR):round((STOP + 0.4) * SR)] = 0
        self.assertEqual(catchup.find(self.ref, rec, self.bases), [])

    def test_sound_of_its_own_after_a_stop(self):
        # nothing to follow after the stop, and the next segment far off at another offset
        rec = self.ref.copy()
        rec[round(STOP * SR):round((STOP + 0.4) * SR)] = 0
        rec[round((STOP + 0.4) * SR):round(110 * SR)] = sound(200.0)[-round(110 * SR) + round((STOP + 0.4) * SR):]
        for off in (0.2, 5.0, 60.0):
            with self.subTest(off=off):
                self.assertEqual(catchup.find(self.ref, rec, [(0.0, STOP, 0.0), (110.0, 150.0, off)]), [])

    def test_near_a_segment_far_off(self):
        bases = [*self.bases[:1], (85.0, 110.0, 60.0), (110.0, 150.0, 0.0)]
        self.assertEqual(len(catchup.find(self.ref, self.rec, bases)), 1)

    def test_a_stop_much_later_is_another(self):
        # nothing to follow after the first: the search ends there, however the times round
        rec = sound(200.0)[-len(self.ref):]
        for p in (20.0, 24.034, 24.04, 24.046):
            with self.subTest(p=p):
                stops = [(p - 0.4, p), (99.6, 100.0)]
                self.assertEqual(catchup._follow(self.ref, rec, stops, 0, 0.0)[2], 0)

    def test_repaired(self):
        late = catchup.Late(STOP, STOP + 0.4, STOP + 0.4 + LATE * catchup.FAST, LATE)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rec.wav")
            w = WavWriter(path, len(self.rec), 1, SR)
            w.write(self.rec[:, None])
            w.close()
            catchup.repair(path, [late], 1.0)
            y = np.array(read_info(path).memmap()[:, 0])
        a, b = round(STOP * SR), round((late.end + 1) * SR)
        np.testing.assert_array_equal(y[:a - 100], self.rec[:a - 100])
        np.testing.assert_array_equal(y[b:], self.rec[b:])
        off = []
        for s in range(a + SR, b - 2 * SR, 2 * SR):      # every 2 s, where it belongs
            r = [float(self.ref[s + d:s + d + SR] @ y[s:s + SR]) for d in range(-800, 801)]
            off.append(abs(int(np.argmax(r)) - 800) / SR)
        self.assertLess(max(off), catchup.REPEAT_S[1])
        self.assertLess(np.mean(off), 0.005)
        # no step that the sound itself does not have
        self.assertLess(np.abs(np.diff(y[a:b])).max(), 1.3 * np.abs(np.diff(self.ref[a:b])).max())


if __name__ == "__main__":
    unittest.main()
