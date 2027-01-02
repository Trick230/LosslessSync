"""Gaps: offset runs, dropouts and short slips."""
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from losslesssync.sync import gaps, pipeline, review
from losslesssync.sync.features import ANA_SR
from losslesssync.sync.gaps import offset_runs
from losslesssync.sync.segments import Segment
from losslesssync.sync.speed import Anchor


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
            self.assertEqual([x["kind"] for x in review.review({"verify": v})], ["shift"] * bad)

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


class PlayOut(unittest.TestCase):
    def run_on(self, song_end=27.0, tail=4.0, gap=0.95, dip=None, last=None, n=60.0, taken=None,
               drop=None):
        """The pieces left of a 20 s song with a hole at 20 s, the song sounding until song_end
        in the source (offset 0 before the hole)."""
        x = np.random.default_rng(0).standard_normal(int(n * ANA_SR)).astype(np.float32) * 0.1
        x[int(song_end * ANA_SR):int((song_end + 1) * ANA_SR)] = 0
        if drop:
            x[int(drop * ANA_SR):] *= 0.04
        if dip:
            x[int(dip * ANA_SR):int((dip + 0.3) * ANA_SR)] = 0
        segs = [Segment([], offset=0.0, ref_start=0.0, ref_end=20.0),
                Segment([], offset=gap, ref_start=20.0 + gap, ref_end=20.0 + gap + tail)]
        if last:
            segs.append(Segment([], offset=last - 28.0, ref_start=last, ref_end=last + 20))
        out, closed = gaps.play_out(segs, x, 60.0, taken)
        self.assertEqual(len(closed), len(segs) - len(out))
        return [(round(s.ref_start, 2), round(s.ref_end, 2)) for s in out]

    def test_last_note_is_not_interrupted(self):
        self.assertEqual(self.run_on(), [(0, 27)])
        self.assertEqual(self.run_on(last=30.0), [(0, 27), (30, 50)])
        self.assertEqual(self.run_on(song_end=25.0, n=25.0), [(0, 25)])     # the recording ends there
        self.assertEqual(self.run_on(song_end=24.0, tail=4.5), [(0, 24.5)])   # the tail ends in its quiet

    def test_left_alone(self):
        two = [(0, 20), (20.95, 24.95)]
        self.assertEqual(self.run_on(song_end=40.0), two)           # never over
        self.assertEqual(self.run_on(dip=22.0), two)                # a pause, then more
        self.assertEqual(self.run_on(drop=20.0), two)               # a quiet line after a loud moment
        self.assertEqual(self.run_on(song_end=21.0), two)           # over at once
        self.assertEqual(self.run_on(last=26.0), two + [(26, 46)])  # no room before the next part
        self.assertEqual(self.run_on(taken=[26.0]), two)
        self.assertEqual(self.run_on(tail=20.0), [(0, 20), (20.95, 40.95)])     # the episode goes on
        self.assertEqual(self.run_on(gap=0.1), [(0, 20), (20.1, 24.1)])

    def test_speech_is_not_a_dying_note(self):
        x = np.random.default_rng(0).standard_normal(60 * ANA_SR).astype(np.float32) * 0.1
        x *= np.where(np.arange(len(x)) / ANA_SR % 0.5 < 0.35, 1.0, 0.2)
        x[26 * ANA_SR:] = 0
        segs = [Segment([], offset=0.0, ref_start=0.0, ref_end=20.0),
                Segment([], offset=0.95, ref_start=20.95, ref_end=26.95)]
        self.assertEqual(gaps.play_out(segs, x, 60.0), (segs, []))


class PlayThrough(unittest.TestCase):
    """A hole of 10 s where nothing matches, and the source beside it."""
    def setUp(self):
        rng = np.random.default_rng(0)
        beat = np.repeat(rng.uniform(0.1, 1, 60 * 10), ANA_SR // 10)
        self.ref, self.src = (rng.standard_normal((2, 60 * ANA_SR)) * 0.1 * beat).astype(np.float32)

    def run_through(self, *segs):
        segs = [Segment([], offset=o, ref_start=a, ref_end=b, method=m) for a, b, o, m in segs]
        out, closed = gaps.play_through(segs, self.ref, self.src)
        return out, closed, segs

    def test_source_runs_on(self):
        self.src[25 * ANA_SR:int(25.2 * ANA_SR)] = 0
        for jump in (0.0, -0.09, 0.03):
            (a, b), closed, _ = self.run_through((1, 20, 0.0, "phat"), (30, 50, jump, "flux"))
            self.assertEqual(closed, [(20, 30, jump)])
            self.assertAlmostEqual(a.ref_end, 25.1, delta=0.11)       # met in the quiet
            self.assertAlmostEqual(b.ref_start - a.ref_end, max(jump, 0))
            self.assertEqual((a.ref_start, b.ref_end, b.offset), (1, 50, jump))

    def test_splice_stays_in_the_hole(self):
        self.src[int(30.05 * ANA_SR):int(30.2 * ANA_SR)] = 0          # the next part's own pause
        (a, b), _, _ = self.run_through((1, 20, 0.0, "phat"), (30, 50, -0.09, "phat"))
        self.assertTrue(20 <= a.ref_end == b.ref_start <= 30)

    def test_another_speed_is_looked_for_first(self):
        segs = [Segment([], offset=o, ref_start=a, ref_end=b, method="phat")
                for a, b, o in ((1, 20, 0.0), (30, 50, 0.2))]
        for taken, n in ((None, 0), ([(20.5, 29.0)], 0), ([(40.0, 45.0)], 1)):
            self.assertEqual(len(gaps.play_through(segs, self.ref, self.src, taken)[1]), n)

    def stop(self, *spans):
        for a, b in spans:
            tone = np.sin(np.arange(round((b - a) * ANA_SR) + 800))
            self.src[int(a * ANA_SR) - 400:int(b * ANA_SR) + 400] = 0.1 * tone
            self.src[int(a * ANA_SR):int(b * ANA_SR)] = 0

    def test_stall_between_two_offsets(self):
        segs = [Segment([], offset=o, ref_start=a, ref_end=b, method="phat")
                for a, b, o in ((1, 20, 0.0), (40, 50, -0.4))]
        self.assertEqual(gaps.close_stalls(segs, self.ref, self.src)[1], [])      # no stop in there
        self.stop((27, 27.4))
        (a, b), closed, left = gaps.close_stalls(segs, self.ref, self.src)
        self.assertEqual((a.ref_end, left), (b.ref_start, []))
        self.assertEqual(gaps.close_stalls(segs, self.ref, self.src, [(22, 30)])[1], [])
        self.assertAlmostEqual(a.ref_end, 27.0, delta=0.005)
        self.assertAlmostEqual(b.ref_start, 27.0, delta=0.01)
        self.assertEqual(closed, [(20, 40, -0.4)])
        self.stop((34, 34.4))                                                     # either may be the one
        _, closed, [(t0, t1)] = gaps.close_stalls(segs, self.ref, self.src)
        self.assertEqual(closed, [(20, 40, -0.4)])
        self.assertAlmostEqual(t0, 27.0, delta=0.01)
        self.assertAlmostEqual(t1, 34.0, delta=0.01)
        self.stop((38, 38.4))                                                     # too far apart to be one fault
        self.assertEqual(gaps.close_stalls(segs, self.ref, self.src)[1], [])

    def test_stop_sets_the_offset_back(self):
        """Lost audio moves the offset forward only, so a step back needs a stop as long as it between the runs."""
        runs = [[(t0 + i / 4, o, 9.0, "phat") for i in range(n)] for t0, n, o in ((15, 80, 10.0), (38, 20, 9.65),
                                                                                  (44, 60, 9.7))]
        seg = Segment([Anchor(16.0, 6.0, 1.0, 10.0)], fine=runs[0][:8], offset=10.0)

        def kept():
            with mock.patch.object(gaps, "track_offsets", return_value=sum(runs, [])):
                out = gaps.split_on_dropouts([seg], self.ref, self.src, None, None, 10.0, 6.0, 60.0)
            return [round(float(np.median([o[1] for o in s.fine])), 3) for s in out]
        ref, src = self.ref.copy(), self.src.copy()
        self.assertEqual(kept(), [10.0])
        self.stop((24.6, 24.8))                         # too short for the step
        self.assertEqual(kept(), [10.0])
        self.stop((24.6, 25.0))
        self.assertEqual(kept(), [10.0, 9.65, 9.7])
        self.ref[int(34.5 * ANA_SR):int(35.1 * ANA_SR)] = 0        # a pause of the programme
        self.assertEqual(kept(), [10.0])
        self.ref[:], self.src[:] = ref, src
        self.stop((24.3, 24.5), (27.6, 27.8))
        self.assertEqual(kept(), [10.0, 9.65, 9.7])
        with mock.patch.object(gaps, "STALL_SPAN_S", 3.0):             # too far apart to be one fault
            self.assertEqual(kept(), [10.0])

    def test_stall_too_short_for_the_jump(self):
        self.stop((27, 27.2))
        segs = [Segment([], offset=o, ref_start=a, ref_end=b, method="phat")
                for a, b, o in ((1, 20, 0.0), (40, 50, -0.4))]
        self.assertEqual(gaps.close_stalls(segs, self.ref, self.src)[1], [])

    def test_edge_inside_the_stall(self):
        self.stop((27, 27.4))
        segs = [Segment([], offset=o, ref_start=a, ref_end=b, method="phat")
                for a, b, o in ((1, 27.15, 0.0), (40, 50, -0.4))]
        self.assertAlmostEqual(gaps.close_stalls(segs, self.ref, self.src)[0][1].ref_start, 27.0, delta=0.01)

    def test_fade_to_digital_silence_is_no_stall(self):
        self.stop((27, 27.4))
        n = int(0.08 * ANA_SR)
        self.src[27 * ANA_SR - n:27 * ANA_SR] *= np.linspace(1, 0, n) ** 2
        seg = Segment([], offset=0.0, ref_start=1, ref_end=50, method="phat")
        self.assertEqual(gaps.cut_stalls([seg], self.ref, self.src)[1], [])

    def test_stall_in_a_segment_is_cut_out(self):
        self.stop((27, 27.4), (30, 30.05))
        seg = Segment([], offset=0.0, ref_start=1, ref_end=50, method="phat")
        out, cut = gaps.cut_stalls([seg], self.ref, self.src)
        self.assertEqual(len(out), 2)
        self.assertTrue(np.allclose(cut, [(27, 27.4)], atol=0.005))
        self.ref[26 * ANA_SR:28 * ANA_SR] = 0                                     # a pause of the programme
        self.assertEqual(gaps.cut_stalls([seg], self.ref, self.src), ([seg], []))

    def test_stray_piece_goes(self):
        for segs in (((1, 19, 0.0, "phat"), (19.09, 20, 0.09, "flux"), (30, 50, 0.0, "phat")),
                     ((1, 20, 0.0, "phat"), (30, 31, 0.09, "flux"), (31, 50, 0.0, "phat"))):
            out, closed, _ = self.run_through(*segs)
            self.assertEqual([s.offset for s in out], [0.0, 0.0])
            self.assertEqual(out[0].ref_end, out[1].ref_start)
            self.assertEqual(len(closed), 1)

    def test_opening_and_ending(self):
        rng = np.random.default_rng(2)
        beat = np.repeat(rng.uniform(0.02, 1, 60 * 10), ANA_SR // 10)
        music = rng.standard_normal(60 * ANA_SR) * 0.1 * beat
        ref = (music + self.ref).astype(np.float32)
        x = (music + self.src).astype(np.float32)
        seg = Segment([], offset=0.0, ref_start=20.0, ref_end=40.0, method="phat")
        out, added = gaps.play_ends([seg], ref, x)
        self.assertEqual(added, [(0, 20), (40, 60)])
        self.assertEqual((out[0].ref_start, out[0].ref_end), (0, 60))
        out, _ = gaps.play_ends([replace(seg, offset=3.0)], ref, x[3 * ANA_SR:])    # starts later
        self.assertEqual(out[0].ref_start, 3.0)
        other = x.copy()                                                          # an advert
        other[:10 * ANA_SR] = self.src[20 * ANA_SR:30 * ANA_SR]
        out, added = gaps.play_ends([seg], ref, other)
        self.assertEqual(added, [(40, 60)])
        self.assertEqual(gaps.play_ends([seg], ref, np.roll(x, 7 * ANA_SR)), ([seg], []))    # another scene

    def test_ending_at_its_own_offset(self):
        n, rng = ANA_SR, np.random.default_rng(3)
        music = rng.standard_normal(25 * n) * 0.1
        ref, x = self.ref.astype(np.float32), self.src.astype(np.float32)
        ref[35 * n:] = music
        seg = Segment([], offset=0.0, ref_start=0.0, ref_end=35.0, method="phat")
        for late in (-0.8, 0.8):                      # with the polarity turned, and a voice over it
            i = round((35 - late) * n)
            y = x.copy()
            y[35 * n:] = 0.01 * rng.standard_normal(25 * n)
            m = min(60 * n - i, 25 * n)
            y[i:i + m] = -music[:m]
            y[45 * n:50 * n] += 0.3 * rng.standard_normal(5 * n).astype(np.float32)
            out, added = gaps.play_ends([seg], ref, y)
            self.assertEqual(len(out), 2, late)
            self.assertAlmostEqual(out[1].offset, late, delta=0.001)
            self.assertAlmostEqual(out[1].ref_start, 35 + max(late, 0), delta=0.001)
            self.assertGreaterEqual(out[1].ref_start, out[0].ref_end)
            self.assertLessEqual(out[1].ref_end, 60)
            self.assertEqual(added, [(out[1].ref_start, out[1].ref_end)])
        for late in (0, 0.8):                         # an advert after the credits
            i = round((35 - late) * n)
            y[i:i + 25 * n] = music[:60 * n - i]
            y[50 * n:] = rng.standard_normal(10 * n) * 0.1
            self.assertEqual(gaps.play_ends([seg], ref, y), ([seg], []), late)
        y[35 * n:] = rng.standard_normal(25 * n) * 0.1                            # something else
        self.assertEqual(gaps.play_ends([seg], ref, y), ([seg], []))

    def test_recording_cut_off_while_they_speak(self):
        n, rng = ANA_SR, np.random.default_rng(5)
        level = np.repeat(rng.choice([0.01, 0.1], 1800), n // 10)                 # 180 s of speech
        ref, dub = (rng.standard_normal(180 * n) * np.roll(level, k) for k in (0, n // 10))  # two languages
        seg = Segment([], offset=0.0, ref_start=0.0, ref_end=40.0, method="phat")
        out, added = gaps.play_ends([seg], ref, dub[:45 * n])
        self.assertEqual((out[0].ref_end, added), (45.0, [(40.0, 45.0)]))
        other = dub[:45 * n].copy()                                               # another scene
        other[40 * n:] = dub[60 * n:65 * n]
        self.assertEqual(gaps.play_ends([seg], ref, other), ([seg], []))
        self.assertEqual(gaps.play_ends([seg], ref[:150 * n], dub[:45 * n]), ([seg], []))    # credits left

    def test_source_that_stops_with_the_reference(self):
        n = ANA_SR
        x = self.src.copy()
        x[54 * n:] = self.src[20 * n:26 * n]              # the dub's own credits
        seg = Segment([], offset=0.0, ref_start=0.0, ref_end=54.0, method="phat")
        for stop in (55, 58, 60):
            out, added = gaps.play_ends([seg], self.ref, x[:stop * n])
            self.assertEqual((out[0].ref_end, added), (stop, [(54.0, stop)]))
        for y in (np.concatenate((x, x[:20 * n])),                                # the recording goes on
                  np.concatenate((x[:54 * n], np.zeros(6 * n)))):                 # the signal is gone
            self.assertEqual(gaps.play_ends([seg], self.ref, y), ([seg], []))
        x[54 * n:] = np.random.default_rng(7).standard_normal(6 * n) * np.repeat([0.05, 0.1] * 30, n // 10)
        x[57 * n:57 * n + 2 * n // 5] *= 0.001
        self.assertAlmostEqual(gaps.play_ends([seg], self.ref, x[:58 * n + n // 2])[0][0].ref_end, 57.25, delta=0.06)
        self.assertEqual(gaps.play_ends([seg], self.ref, x)[0][0].ref_end, 60)
        late = replace(seg, offset=0.12345)                                       # goes on a little longer
        self.assertEqual(gaps.play_ends([late], self.ref, x)[0][0].ref_end, 60)
        self.assertEqual(gaps.play_ends([replace(seg, ref_end=45.0)], self.ref, x), ([replace(seg, ref_end=45.0)], []))

    def test_mute_in_a_segment_that_ends_with_the_recording(self):
        x = self.src.copy()
        x[30 * ANA_SR:30 * ANA_SR + ANA_SR // 5] = 0
        seg = Segment([], offset=0.0, ref_start=0.0, ref_end=57.0, method="phat")
        loud = np.full(60 * ANA_SR, 0.1, np.float32)
        (a, b), = gaps.muted_spans([seg], loud, x[:57 * ANA_SR])
        self.assertAlmostEqual(a, 30, delta=0.01)
        self.assertAlmostEqual(b, 30.2, delta=0.01)

    def test_real_holes_stay(self):
        def stays(*segs):
            out, closed, same = self.run_through(*segs)
            self.assertEqual((out, closed), (same, []))
        two = (1, 20, 0.0, "phat"), (30, 50, 0.0, "phat")
        stays(two[0], (30, 50, 10.0, "phat"))                 # cut out of the source
        stays(two[0], (30, 50, 5.0, "phat"))                  # something shorter in its place
        stays(two[0], (30, 50, 0.0, "coarse"))
        x = self.src.copy()
        self.src[22 * ANA_SR:24 * ANA_SR] = 0                 # the signal went away
        stays(*two)
        self.src = x
        self.src[22 * ANA_SR:24 * ANA_SR] = np.random.default_rng(1).standard_normal(2 * ANA_SR) * 0.1
        stays(*two)                                           # static
