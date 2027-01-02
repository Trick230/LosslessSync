"""What a report says to listen to."""
import unittest
from unittest import mock

import numpy as np

from losslesssync.app import report_html
from losslesssync.sync import heard, pipeline, review
from losslesssync.sync.segments import ANA_SR, Segment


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

    def test_too_little_to_hear(self):
        rep = {"verify": {"points": [[4, 0.1], [9, -40.0], [14, 0.1], [19, 0.0], [24, -60.0], [29, -61.0],
                                     [34, 0.0]]}}
        self.assertEqual(review.notes(rep), "too little to hear: 0:06")
        self.assertEqual(review.to_listen(rep), ["0:21-0:32 plays 61 ms late"])

        # and it hides no fault inside it
        rep = {"verify": {"points": [[4, 0.1], [9, -20.0], [14, 0.1]], "short": [[9.0, 300.0], [10.0, 300.0]]}}
        self.assertEqual(len(review.to_listen(rep)), 1)

    def test_one_measurement_alone_proves_nothing(self):
        for late, alone in (([-96.0], True), ([-60.0, -90.0], True), ([-60.0, -65.0], False),
                            ([-60.0, -75.0, -90.0], False)):
            rep = {"verify": {"points": [[4.0 + 5 * i, e] for i, e in enumerate([0.1, *late, 0.1])]}}
            self.assertEqual(review.to_listen(rep) == [], alone, late)
            self.assertEqual(review.notes(rep), "one measurement alone: 0:06" if alone else "")
        # the short search says the same, or finds its own fault there
        for e, said in ((96.0, ["0:06-0:12 plays 96 ms late"]), (300.0, ["0:06-0:13 plays 300 ms late"]), (5.0, [])):
            rep = {"verify": {"points": [[4, 0.1], [9, -96.0], [14, 0.1]], "short": [[9.0, e], [10.0, e]]}}
            self.assertEqual(review.to_listen(rep), said)
        # the wide search already wanted several that agree
        rep = {"verify": {"points": [[4, 0.1], [9, None], [14, 0.1]], "searched": [[9, 2000.0]]}}
        self.assertEqual(review.to_listen(rep), ["0:06-0:12 plays 2.00 s late"])

    def test_not_checked_is_no_fault(self):
        rep = {"verify": {"points": [[4.0 + 5 * i, None] for i in range(9)], "run_on": [[100.0, 110.0]]},
               "played_through": [[200, 220, 0.01]]}
        self.assertEqual(review.to_listen(rep), [])
        self.assertEqual(report_html.review_items({**rep, "verify": {**rep["verify"], "measured": 1}}), [])
        self.assertEqual(review.notes(rep), "not checked: 0:01, 1:40, 3:20")

    def test_only_what_can_be_heard_is_listed(self):
        v = {"cuts": [[0.0, 3.8], [50.0, 50.0], [60.0, 61.0], [96.0, 100.0]],
             "differs": [[20.0, 20.1, "foreign"], [30.0, 30.4, "missing"]]}
        seg = [{"ref_start": 3.8, "ref_end": 50.0, "src_start": 0.2, "src_end": 46.4},
               {"ref_start": 50.0, "ref_end": 96.0, "src_start": 46.5, "src_end": 92.5}]
        rep = {"verify": v, "reference_duration": 100.0, "segments": seg}
        self.assertEqual(review.to_listen(rep), ["0:30-0:30 sound of the dub is missing",
                                                 "1:00-1:01 the dub is cut in the middle of a sound"])
        self.assertEqual(review.notes(rep), "start or end unlike the reference: 0:00, 1:36; "
                                             "too short to hear: 0:20, 0:50")
        row = {"episode": "s1e1", "status": "ok", "check": [], "notes": review.notes(rep)}
        self.assertIn("OK<br><small class=mut>start or end unlike", report_html.batch_index({"episodes": [row]}, "."))

        seg[1]["src_start"] = 49.4      # 3 s of the dub skipped there, none of the reference
        self.assertIn("0:50-0:50 the dub is cut in the middle of a sound", review.to_listen(rep))
        seg[0]["src_start"] = 30.0      # the recording has more before its first piece
        self.assertIn("0:00-0:04 the dub is cut in the middle of a sound", review.to_listen(rep))
        # a dropout too short to list hides no hole
        rep = {"verify": {"cuts": [[50.0, 53.0]]}, "dropouts": [{"start": 50.0, "end": 50.04}]}
        self.assertEqual(len(review.to_listen(rep)), 1)
        # many short ones add up
        rep = {"verify": {"differs": [[float(i), i + 0.2, "missing"] for i in range(9)]}}
        self.assertEqual(len(review.to_listen(rep)), 1)

    def test_many_of_a_kind_share_a_line(self):
        v = {"cuts": [[100.0 * i, 100.0 * i + 10] for i in range(1, 6)]}
        self.assertEqual(review.to_listen({"verify": v}),
                         ["no dub, 5 times, 50.0 s in all: 1:40, 3:20, 5:00, 6:40 and 1 more"])

    def test_holes_played_through(self):
        for hole, n in (([100, 110, 0.01], 0), ([100, 120, 0.01], 1), ([100, 105, -0.13], 1), ([100, 102, -0.13], 0)):
            self.assertEqual(len(review.review({"played_through": [hole]})), n)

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
        long = {"start": 30.0, "end": 31.0}
        self.assertEqual(review.dropouts({"dropouts": [d[0], long]}), [long])

    def test_the_dub_compared(self):
        v = {"cuts": [[60.0, 61.0], [100.0, 120.0]], "differs": [[30.0, 30.5, "missing"], [40.0, 41.0, "foreign"]]}
        drops = [{"start": 60.0, "end": 61.0, "kind": "lost"}]
        gaps = [{"start": 100.0, "end": 120.0}]
        self.assertEqual(self.said([0.0], verify=dict(v), dropouts=drops, gaps=gaps, coverage_pct=90.0),
                         ["0:30-0:30 sound of the dub is missing", "0:40-0:41 sound that is not the dub's",
                          "1:40-2:00 no dub"])
        self.assertEqual(review.to_listen({"verify": {}, "dropouts": drops}), ["1:00 dropout"])

    def test_the_page_lists_only_what_can_be_heard(self):
        v = {"points": [[4.0 + 5 * i, 5.4] for i in range(40)], "measured": 40, "windows": 40, "p95_abs_ms": 5.4}
        seg = {"ref_start": 0.0, "ref_end": 200.0, "src_start": 0.0, "src_end": 200.0, "offset_s": 0.0,
               "method": "fine", "spread_ms": 2.1, "anchors": 3}
        rep = {"verify": v, "segments": [seg], "reference_duration": 200.0}
        self.assertEqual(report_html.review_items(rep), [])
        self.assertIn("Nothing flagged", report_html.episode_page(rep))
        v["points"][7][1] = 40.0
        self.assertEqual(report_html.review_items(rep), [])
        self.assertIn("Nothing to do: too little to hear: 0:36", report_html.episode_page(rep))
        v["cuts"] = [[50.0, 51.0]]
        self.assertEqual(len(report_html.review_items(rep)), 1)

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


def seg(a, b, offset):
    return Segment([], offset, ref_start=a, ref_end=b)


class Heard(unittest.TestCase):
    """The track against the dub it was made from."""
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.dub = np.zeros(60 * ANA_SR, np.float32)
        for k in range(0, 60, 2):            # a sound of 1.5 s every 2 s, each with its own colour
            x = rng.normal(0, 1, ANA_SR * 3 // 2)
            x = np.convolve(x, rng.normal(0, 1, 24), "same")
            cls.dub[k * ANA_SR:k * ANA_SR + len(x)] = 0.1 * x / x.std()
        cls.bands = heard.bands(cls.dub)
        cls.seg = [seg(5.0, 55.0, 5.0)]
        cls.out = np.concatenate([np.zeros(5 * ANA_SR, np.float32), cls.dub]) * 0.5

    def test_the_same(self):
        self.assertEqual(heard.differs(self.bands, heard.bands(self.out), self.seg), [])

    def test_a_muted_word(self):
        out = self.out.copy()
        out[round(27.2 * ANA_SR):round(27.8 * ANA_SR)] = 0
        got = heard.differs(self.bands, heard.bands(out), self.seg)
        self.assertTrue(any(abs(a - 27.2) < 0.1 and abs(b - 27.8) < 0.1 and w == "missing" for a, b, w in got), got)
        self.assertEqual(heard.differs(self.bands, heard.bands(out), self.seg, [(27.15, 27.85)]), [])
        self.assertEqual(len(heard.differs(self.bands, heard.bands(out), self.seg, [(27.5, 27.53)])), 2)

    def test_a_dub_mostly_silent(self):
        dub, out = self.dub.copy(), self.out * 6
        dub[20 * ANA_SR:] = 0
        out[25 * ANA_SR:] = 0
        self.assertEqual(heard.differs(heard.bands(dub), heard.bands(out), self.seg), [])
        self.assertEqual(heard.differs(heard.bands(dub * 0), heard.bands(out * 0), self.seg), [])

    def test_a_foreign_sound(self):
        out = self.out.copy()
        a = round(26.6 * ANA_SR)                                 # where the dub is quiet
        out[a:a + ANA_SR * 3 // 10] += np.random.default_rng(1).normal(0, 0.05, ANA_SR * 3 // 10).astype(np.float32)
        got = heard.differs(self.bands, heard.bands(out), self.seg)
        self.assertEqual([w for *_, w in got], ["foreign"], got)

    def test_cuts(self):
        def cuts(at, skip=()):
            return heard.cut_sounds(self.bands, [seg(0.0, at, 0.0), seg(at + 1, 60.0, 0.0)], 60.0, skip)
        self.assertEqual(cuts(20.7), [[20.7, 21.7]])             # in a sound
        self.assertEqual(cuts(20.7, [(20.7, 21.7)]), [])         # the dub goes on there
        self.assertEqual(cuts(20.7, [(21.2, 21.7)]), [[20.7, 21.2]])     # only in the rest of the hole
        self.assertEqual(heard.cut_sounds(self.bands, [seg(0.0, 21.75, 0.0), seg(23.75, 60.0, 0.0)], 60.0), [])
        self.assertEqual(heard.cut_sounds(self.bands, [], 60.0), [])
