"""Choosing audio tracks and their languages."""
import unittest

from losslesssync.app import tracks
from losslesssync.app.cli import tracks_lines
from losslesssync.audio.media import AudioStream

from .helpers import _st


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
