"""What a report says to listen to."""
import unittest
from unittest import mock

import numpy as np

from losslesssync.sync import pipeline, review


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

    def test_what_a_song_runs_on(self):
        run_on = {"run_on": [[50.0, 61.0], [70.0, 71.0]]}
        self.assertEqual(self.said([0.1] * 9 + [None] * 3 + [0.1] * 8, verify=run_on),
                         ["0:50-1:01 part of a song placed only by the quiet next to it"])
        self.assertEqual(self.said([0.1] * 20, verify=run_on), [])      # measured in place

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
