"""A song sung again in the dub."""
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from losslesssync.sync import tune
from losslesssync.sync.features import ANA_SR, features
from losslesssync.sync.segments import Segment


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

    def test_runs_on_to_the_shared_quiet(self):
        """Mushiking 01: loud voices hid the backing's last bars, and the reference's took over.
        Where only one of the two falls quiet, the end stays where the evidence ends."""
        rng = np.random.default_rng(9)
        ref, src = self.song(self.hits(1), 2), self.song(self.hits(1), 3, at=self.LAG)
        lag = round(self.LAG * ANA_SR)
        a, b = 76 * ANA_SR, 87 * ANA_SR
        src[a + lag:b + lag] = 0.5 * rng.standard_normal(b - a)
        got = self.match(ref, src)
        self.assertEqual([s.method for s in got], ["tune"])
        self.assertAlmostEqual(got[0].ref_end, 89.0, delta=1.5)       # and up to 2 s of the quiet
        self.assertLess(got[0].agreed[1], 82.0)       # the rest stays listed to listen to
        ref[b:] += (0.5 * rng.standard_normal(len(ref) - b)).astype(np.float32)
        self.assertLess(self.match(ref, src)[0].ref_end, 82.0)

    def test_the_last_note_rings_on(self):
        """Mushiking 01: cut where it got quiet, 0.7 s before the dub's next sound."""
        rng = np.random.default_rng(4)
        ref, src = (0.1 * rng.standard_normal((2, 60 * ANA_SR))).astype(np.float32)
        for x, end in ((ref, 42.0), (src, 40.7)):
            x[40 * ANA_SR:round(end * ANA_SR)] *= 0.01
        self.assertAlmostEqual(tune._run_on(ref, src, 0.0, 10.0, 35.0, 10.0, 60.0)[1], 40.65, delta=0.051)

    def test_the_start_runs_on_to_the_quiet_before_it(self):
        """The quiet may lie just outside the hole; a neighbour's scene is not the song's."""
        def loud(x, a, b, seed):
            i, j = round(a * ANA_SR), round(b * ANA_SR)
            x[i:j] = 0.3 * np.random.default_rng(seed).standard_normal(j - i)
        hits = [(t + 40, f, v) for t, f, v in self.hits(1)]
        ref, src = self.song(hits, 2), self.song(hits, 3)
        for x, seed in ((ref, 4), (src, 5)):
            loud(x, 0, 39.3, seed)
            x[round(39.3 * ANA_SR):40 * ANA_SR] = 1e-4
            loud(x, 40, 48, seed + 2)
        for end, low, high in ((39.8, 39.7, 40.3), (25.0, 36.0, 40.3)):    # 4 s windows
            before = Segment(anchors=[], offset=0.2, method="phat", ref_start=0.0, ref_end=end)
            got = self.match(ref, src, [before])
            self.assertEqual([s.method for s in got], ["phat", "tune"])
            self.assertTrue(low <= got[1].ref_start <= high, got[1].ref_start)

    def test_joins_in_the_source_s_quiet(self):
        """Mushiking 01: 0.24 s of the reference's credits played before the dub's."""
        rng = np.random.default_rng(6)
        src = (0.1 * rng.standard_normal(60 * ANA_SR)).astype(np.float32)
        src[round(29.4 * ANA_SR):30 * ANA_SR] = 1e-4
        scene = Segment(anchors=[], offset=0.0, method="phat", ref_start=0.0, ref_end=30.1)
        song = Segment(anchors=[], offset=0.24, method="tune", ref_start=30.34, ref_end=60.0)
        a, b = tune._join([scene, song], src)
        self.assertEqual(a.ref_end, b.ref_start)
        self.assertTrue(29.4 <= b.ref_start - b.offset and a.ref_end <= 30.0)
        src[round(29.4 * ANA_SR):round(29.7 * ANA_SR)] = 0        # a pause before the last word
        src[round(29.7 * ANA_SR):30 * ANA_SR] = 0.1
        self.assertEqual(tune._join([scene, song], src), [scene, song])
        src[round(29.4 * ANA_SR):30 * ANA_SR] = 0.1       # no quiet: left as it was
        self.assertEqual(tune._join([scene, song], src), [scene, song])

    def test_a_coarse_scene_is_not_run_over(self):
        """Only the proven part of a song says that a coarse segment's chunks were wrong."""
        scene = Segment(anchors=[], offset=0.3, method="coarse", ref_start=20.0, ref_end=40.0)
        song = Segment(anchors=[], offset=1.0, method="tune", ref_start=26.7, ref_end=80.0, agreed=(36.0, 80.0))
        self.assertEqual([s.method for s in tune._without(scene, [song])], ["coarse"])
        song = replace(song, agreed=(26.7, 80.0))
        self.assertEqual(tune._without(scene, [song]), [])
        # nor does the song run on into it: its source ends at 39.7, which the song plays at 40.7
        x = np.zeros(100 * ANA_SR, np.float32)
        with (mock.patch.object(tune, "_song", side_effect=[(1.0, 45.0, 80.0), None, None]),
              mock.patch.object(tune, "_offset", return_value=(1.0, 1.0)),
              mock.patch.object(tune, "_run_on", return_value=(45.0, 80.0)) as run_on):
            tune.find([scene], x, x, x, x, 100.0)
        self.assertAlmostEqual(run_on.call_args.args[5], 40.7)

    def test_louder_sound_in_the_rest_of_the_hole(self):
        """Mushiking 01: 56 s more of the reference after the credits hid the right lag."""
        rng = np.random.default_rng(3)
        song = rng.standard_normal((9000, 32))
        A, B = 2 * rng.standard_normal((14500, 32)), 2 * rng.standard_normal((9900, 32))
        A[:9000] += song
        B[25:9025] += song
        A[9000:] += 4
        B[:5000] += 4
        self.assertIn(25, tune._lags(A, B, tune.MIN_S))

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
