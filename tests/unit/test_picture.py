"""Cuts placed by the picture: made-up films, no video files."""
import unittest
from unittest import mock

import numpy as np

from losslesssync.audio import media
from losslesssync.sync import picture
from losslesssync.sync.features import ANA_SR
from losslesssync.sync.segments import Segment

FILM_S, CUT, LOST, LAG = 120, 50.0, 10.0, 0.7


def film(seed: int) -> np.ndarray:
    """A scene every 2 s, with something moving in it."""
    rng = np.random.default_rng(seed)
    n = FILM_S * picture.FPS
    scenes = rng.uniform(0, 255, (FILM_S // 2, 6, 8)).repeat(6, 1).repeat(8, 2)
    x = scenes[np.arange(n) // (2 * picture.FPS)].astype(np.float32)
    return np.stack([np.roll(f, i % 20, axis=1) for i, f in enumerate(x)])


def seg(t0, t1, offset) -> Segment:
    return Segment([], offset, [], 0.0, "phat", t0, t1)


class CloseCuts(unittest.TestCase):
    def setUp(self):
        self.ref = film(1)
        # the source lost LOST s at CUT, and its picture is LAG s ahead of its sound
        i = np.arange((FILM_S - int(LOST)) * picture.FPS) + int(LAG * picture.FPS)
        i = np.where(i < CUT * picture.FPS, i, i + int(LOST * picture.FPS))
        self.src = self.ref[np.minimum(i, len(self.ref) - 1)]
        self.segs = [seg(0, 42, 0.0), seg(68, 115, LOST)]
        self.sound = np.random.default_rng(2).normal(0, 0.1, FILM_S * ANA_SR).astype(np.float32)

    def close(self, src=None, segs=None, taken=()):
        files = {"ref": self.ref, "src": self.src if src is None else src}

        def frames(path, t0, n, fps):
            i = int(round(t0 * picture.FPS))
            return files[path][i:i + n]
        with mock.patch.object(picture, "_frames", frames):
            return picture.close_cuts(segs or self.segs, "ref", "src",
                                      self.sound, 1.0, taken)

    def dip(self, t):
        self.sound[int((t - 0.03) * ANA_SR):int((t + 0.03) * ANA_SR)] = 0

    def test_without_a_dip_the_doubtful_part_stays_out(self):
        # cut with the picture or LAG after it: nothing tells which
        out, added = self.close()
        self.assertAlmostEqual(out[0].ref_end, CUT - LAG, delta=0.15)
        self.assertAlmostEqual(out[1].ref_start, CUT + LOST, delta=0.15)
        self.assertEqual((out[0].ref_start, out[1].ref_end), (0, 115))
        self.assertEqual(added, [(42, out[0].ref_end, LOST), (out[1].ref_start, 68, LOST)])

    def test_the_cut_goes_to_the_dip_in_the_sound(self):
        for t in (CUT + 0.13, CUT - LAG + 0.13):        # late against the picture, or with it
            self.setUp()
            self.dip(t)
            out, _ = self.close()
            self.assertAlmostEqual(out[0].ref_end, t, delta=0.04)
            self.assertAlmostEqual(out[1].ref_start, t + LOST, delta=0.04)

    def test_another_picture_changes_nothing(self):
        self.assertEqual(self.close(src=film(3)), (self.segs, []))

    def test_a_scene_of_its_own_in_the_hole_stays_out(self):
        src = self.src.copy()
        src[43 * picture.FPS:57 * picture.FPS] = film(4)[:14 * picture.FPS]
        self.assertEqual(self.close(src=src), (self.segs, []))

    def test_a_short_strange_scene_stays_out(self):
        src = self.src.copy()
        src[43 * picture.FPS:46 * picture.FPS] = film(4)[:3 * picture.FPS]
        self.assertEqual(self.close(src=src), (self.segs, []))

    def test_a_hole_already_handled_is_left_alone(self):
        self.assertEqual(self.close(taken=[(50, 55)]), (self.segs, []))

    def test_no_hole_or_no_picture(self):
        whole = [seg(0, 50, 0.0), seg(60, 115, LOST)]                # nothing unused
        self.assertEqual(self.close(segs=whole), (whole, []))
        with mock.patch.object(picture, "_frames", side_effect=media.MediaError("no video")):
            self.assertEqual(picture.close_cuts(self.segs, "ref", "src", self.sound, 1.0), (self.segs, []))


if __name__ == "__main__":
    unittest.main()
