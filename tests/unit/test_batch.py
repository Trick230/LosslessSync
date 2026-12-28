"""Seasons: pairing, tracks and summaries."""
import json
import os
import tempfile
import unittest
from unittest import mock

from losslesssync.app import batch as batch_mod
from losslesssync.app import cli, console, show
from losslesssync.app.batch import _lang, episode_key, needs_check, summarize
from losslesssync.app.cli import listing_lines
from losslesssync.audio.media import MediaError
from losslesssync.sync.pipeline import Options

from .helpers import _st


class Batch(unittest.TestCase):
    def test_episode_key(self):
        self.assertEqual(episode_key("Show S01E02 PT.mkv"), "s1e2")
        self.assertEqual(episode_key("show.t1.e12.eng.flac"), "s1e12")
        self.assertEqual(episode_key("Show 2x05 dobrado.ts"), "s2e5")
        self.assertEqual(episode_key("O Filme Português.mkv"), "o filme")

    def test_lang(self):
        self.assertEqual(_lang("/x/Show S01E01 ENG.mkv"), "ref")
        self.assertEqual(_lang("/x/Show S01E01 PT.ts"), "src")
        self.assertIsNone(_lang("/x/Show S01E01.mkv"))

    def test_needs_check(self):
        self.assertEqual(needs_check({"status": "error"}, 5.0), ["failed, see log"])
        self.assertEqual(needs_check({"status": "ok", "median_ms": 0.1, "p95_ms": 1.0}, 5.0), [])
        why = needs_check({"status": "ok", "review": ["1:05 dropout"], "median_ms": 0.1, "p95_ms": 9.0}, 5.0)
        self.assertEqual(why, ["1:05 dropout", "loose timing, p95 9.00 ms"])
        self.assertEqual(needs_check({"status": "ok"}, 5.0), ["not verified"])

    def test_summarize(self):
        r = summarize({"coverage_pct": 99.5, "gaps": [1, 2], "dropouts": None,
                       "verify": {"median_abs_ms": 0.01, "p95_abs_ms": 0.5}})
        self.assertEqual((r["coverage_pct"], r["gaps"], r["dropouts"], r["median_ms"], r["p95_ms"]),
                         (99.5, 2, 0, 0.01, 0.5))
        self.assertEqual(r["review"], [])


class BatchTracks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = self.dir.name
        self.streams = {}
        for n in (1, 2, 3):
            for lang in ("EN", "PT"):
                p = os.path.join(self.d, f"Show S01E0{n} {lang}.mkv")
                open(p, "wb").close()
                self.streams[os.path.normcase(p)] = (
                    [_st(0, "eng"), _st(1, "jpn")] if lang == "EN" else
                    [_st(0, "por", "ac3", 6)] if n == 1 else
                    [_st(0, "por", "aac", 2, "Commentary"), _st(1, "por", "eac3", 6)] if n == 2 else
                    [_st(0, "eng")])
        patch = mock.patch.object(batch_mod.media, "audio_streams", side_effect=self.probe)
        patch.start()
        self.addCleanup(patch.stop)

    def probe(self, p):
        ss = self.streams[os.path.normcase(p)]
        if ss is None:   # what ffprobe says about a corrupt file
            raise MediaError(f"command failed (1): ffprobe -show_streams {p}\n{p}: Invalid data found "
                             f"when processing input")
        return ss

    def path(self, name):
        return os.path.join(self.d, name)

    def break_file(self, name):
        self.streams[os.path.normcase(self.path(name))] = None

    def run_whole(self, **kw):
        """batch() with the sync itself replaced: writes a report and the output."""
        ran = []

        def sync(ref, src, out, opt, log_fn=print, progress=None, split=None):
            ran.append((episode_key(os.path.basename(src)), opt.src_track))
            for f in (0.0, 0.5):
                progress("decode", f)
            open(out, "wb").close()
            late = 40.0 if "E02" in src else 0.1
            rep = {"reference": ref, "source": src, "output": out, "coverage_pct": 100.0, "gaps": [], "dropouts": [],
                   "verify": {"median_abs_ms": 0.1, "p95_abs_ms": 0.1, "max_abs_ms": late,
                              "points": [[3.0 + 5 * i, -late if i in (4, 5) else 0.1] for i in range(12)]}}
            with open(opt.report, "w", encoding="utf-8") as f:
                json.dump(rep, f)
            return rep
        out = os.path.join(self.d, "out")
        with mock.patch.object(batch_mod, "sync", side_effect=sync):
            batch_mod.batch(self.d, self.d, out, Options(ext_python="x"), log_fn=lambda m: None, **kw)
        return ran, out

    def test_only(self):
        self.assertEqual(self.run_whole(only=batch_mod.only("S01E01, 1x03"))[0], [("s1e1", None), ("s1e3", None)])
        keys = ["s1e1", "s1e2", "s1e3", "s2e1", "special"]
        self.assertEqual(batch_mod.only("S01E02-S02E01")(keys), {"s1e2", "s1e3", "s2e1"})
        self.assertEqual(batch_mod.only("S01E01-E02,special")(keys), {"s1e1", "s1e2", "special"})
        with self.assertRaises(MediaError):
            batch_mod.only("S01E09")(keys)

    def test_track_by_words(self):
        m = {"ref": {"kind": None, "files": {}}, "src": {"kind": None, "files": {}, "words": "pt 6ch"}}
        ran, _ = self.run_whole(track_map=m)
        self.assertEqual(ran, [("s1e1", 0), ("s1e2", 1)])        # E03 has no such track: it fails alone
        self.assertEqual([(e["key"], bool(e["error"])) for e in show.results(os.path.join(self.d, "out"))],
                         [("s1e1", False), ("s1e2", False), ("s1e3", True)])

    def test_skip(self):
        w = console.Watch()
        w.draw = lambda: None
        w.progress = lambda f, label: w.key("s") if label.startswith("s1e2 ") else None
        ran, out = self.run_whole(skip=w.skip, progress=w.progress)
        self.assertEqual([k for k, _ in ran], ["s1e1", "s1e2", "s1e3"])
        self.assertEqual([e["key"] for e in show.results(out)], ["s1e1", "s1e3"])

    def test_review(self):
        _, out = self.run_whole()
        eps = show.results(out)
        text = "\n".join(show.review_text(out, eps))
        self.assertIn("S01E02  Show S01E02 PT.mkv\n   1  0:20-0:31  plays 40 ms late\n", text)
        self.assertIn("2 OK, 1 to review, 0 failed", text)
        with mock.patch("builtins.print"):
            cli.main(["review", out, "S01E02", "--ok"])
        self.assertIn("3 OK, 0 to review, 0 failed", "\n".join(show.review_text(out, show.results(out))))
        with self.assertRaises(MediaError):
            show.choose(eps, ["S01E09"])

    def test_folder_tracks(self):
        text = show.folder_tracks(self.d, self.d, ("eng", "jpn"))
        self.assertEqual(text[:3], ["S01E01", "  reference  Show S01E01 EN.mkv  a:0 ENG, AC3, 6 ch",
                                    "  dub        Show S01E01 PT.mkv  a:0 POR, AC3, 6 ch"])

    def test_listing(self):
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))
        self.assertEqual([e["key"] for e in got["episodes"]], ["s1e1", "s1e2", "s1e3"])
        c = got["src"]["choices"][0]
        self.assertEqual((c["language"], c["codec"], c["count"]), ("por", "ac3", 1))
        picks = {(x["language"], x["codec"]): x["picks"] for x in got["src"]["choices"]}
        self.assertEqual(picks[("por", "ac3")], [[0, True], [1, False], [0, False]])
        self.assertEqual(got["ref"]["choices"][0]["picks"], [[0, True]] * 3)
        text = listing_lines(got)
        self.assertEqual(sum(x.startswith("E\t") for x in text), 3)
        self.assertTrue(any(x.startswith("C\tsrc\t1\tpor\tac3\t6\t") and x.endswith("0:1,1:0,0:0")
                            for x in text))

    def test_unreadable_file_does_not_fail_the_listing(self):
        self.break_file("Show S01E02 PT.mkv")
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))
        ep = got["episodes"][1]
        # the short reason only: no path, no command line
        self.assertEqual((ep["ref_error"], ep["src_error"]), ("", "Invalid data found when processing input"))
        self.assertEqual(ep["src_tracks"], [])
        self.assertEqual(got["src"]["choices"][0]["picks"][1], [-1, False])
        # both files of a pair bad: each role has its own error
        self.break_file("Show S01E02 EN.mkv")
        ep = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))["episodes"][1]
        self.assertTrue(ep["ref_error"] and ep["src_error"])
        line = [x for x in listing_lines(batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn")))
                if x.startswith("E\t1\t")][0]
        self.assertEqual(line.split("\t")[5:], [ep["ref_error"], ep["src_error"]])

    def test_listing_adds_a_chosen_kind_nobody_has(self):
        m = self.map_file(self.src_map(["por", "ac3", 2, "x"]))
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"), track_map=m)
        c = got["src"]["choices"][-1]
        self.assertEqual((c["language"], c["codec"], c["channels"], c["title"], c["count"]), ("por", "ac3", 2, "x", 0))
        self.assertEqual([p[0] for p in c["picks"]], [0, 1, 0])
        # a kind that is there is not added twice; no map: nothing added
        m = self.map_file(self.src_map(self.POR_AC3))
        n = len(batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))["src"]["choices"])
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"), track_map=m)
        self.assertEqual(len(got["src"]["choices"]), n)

    def run_batch(self, data, **kw):
        """Runs the batch with the map `data` (None: no map); the episodes are faked."""
        seen, logs = {}, []

        def fake(ref, src, out, rep, lp, opt, *a):
            seen[os.path.basename(src)] = (opt.ref_track, opt.src_track)
            return {"status": "ok", "seconds": 0.0, "coverage_pct": 100.0, "median_ms": 0.1,
                    "p95_ms": 0.2, "dropouts": 0}
        track_map = self.map_file(data) if data is not None else None
        with mock.patch.object(batch_mod, "run_episode", side_effect=fake), \
                mock.patch.object(batch_mod, "episode_html", return_value=None):
            summary = batch_mod.batch(self.d, self.d, os.path.join(self.d, "out"),
                                      Options(pitch="resample", src_track=kw.pop("src_track", None)),
                                      track_map=track_map, log_fn=logs.append, **kw)
        return seen, logs, summary

    def map_file(self, data):
        p = self.path("map.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return batch_mod.load_track_map(p)

    POR_AC3 = ["por", "ac3", 6, ""]
    POR_EAC3 = ["por", "eac3", 6, ""]

    def src_map(self, kind=None, files=None):
        return {"ref": {"kind": None, "files": {}}, "src": {"kind": kind, "files": files or {}}}

    def test_hand_pick_is_kept(self):
        # Windows paths compare without case
        name = "show s01e02 pt.MKV" if os.name == "nt" else "Show S01E02 PT.mkv"
        pick = {self.path(name): {"aidx": 1, "kind": self.POR_EAC3}}
        seen, logs, _ = self.run_batch(self.src_map(None, pick), src_track=0)
        self.assertEqual(seen["Show S01E02 PT.mkv"], (None, 1))
        self.assertEqual(seen["Show S01E01 PT.mkv"], (None, 0))     # the option for the rest
        self.assertFalse([x for x in logs if "warning" in x])

    def test_stale_hand_pick_is_found_by_kind(self):
        # the pick said a:0, but a:0 is the commentary now: the eac3 one is found
        pick = {self.path("Show S01E02 PT.mkv"): {"aidx": 0, "kind": self.POR_EAC3}}
        seen, logs, _ = self.run_batch(self.src_map(None, pick))
        self.assertEqual(seen["Show S01E02 PT.mkv"], (None, 1))
        self.assertEqual([x for x in logs if "by hand" in x][0][:34], "warning: s1e2: the src track picke")

    def test_kind_reaches_every_file_and_warns_when_not_exact(self):
        seen, logs, _ = self.run_batch(self.src_map(self.POR_AC3))
        self.assertEqual([seen[f"Show S01E0{n} PT.mkv"][1] for n in (1, 2, 3)], [0, 1, 0])
        warns = [x for x in logs if "no exact match" in x]
        self.assertEqual(len(warns), 2)
        self.assertTrue(warns[0].startswith("warning: s1e2: no exact match for the chosen src track, using a:1"))

    def test_unprobeable_file_fails_alone(self):
        self.break_file("Show S01E02 PT.mkv")
        seen, logs, summary = self.run_batch(self.src_map(self.POR_AC3))
        self.assertTrue([x for x in logs if x.startswith("[") and "/3] s1e2 error" in x])
        self.assertEqual(sorted(seen), ["Show S01E01 PT.mkv", "Show S01E03 PT.mkv"])
        status = {e["episode"]: e["status"] for e in summary["episodes"]}
        self.assertEqual(status, {"s1e1": "ok", "s1e2": "error", "s1e3": "ok"})
        # a file the map asks nothing of is not probed, so it does not fail
        seen, _, _ = self.run_batch(self.src_map(None, {}))
        self.assertEqual(len(seen), 3)

    def test_hand_pick_of_a_file_not_in_the_batch_warns(self):
        pick = {self.path("Show S09E09 PT.mkv"): {"aidx": 0, "kind": self.POR_AC3}}
        _, logs, _ = self.run_batch(self.src_map(None, pick))
        self.assertIn("warning: Show S09E09 PT.mkv: hand-picked track ignored, the file is not in this batch", logs)

    def test_no_map_probes_nothing(self):
        self.streams.clear()
        seen, _, _ = self.run_batch(None)
        self.assertEqual(set(seen.values()), {(None, None)})

    def pairs(self, *rows):
        p = self.path("pairs.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump([{"key": k, "ref": self.path(r), "src": self.path(s), "redo": redo}
                       for k, r, s, redo in rows], f)
        return batch_mod.load_pairs(p)

    def test_files_without_a_pair_are_listed(self):
        os.remove(self.path("Show S01E02 PT.mkv"))
        for name in ("Show S01E10 EN.mkv", "Show S01E03 PT v2.mkv"):
            open(self.path(name), "wb").close()
            self.streams[os.path.normcase(self.path(name))] = [_st(0, "eng")]
        got = batch_mod.list_tracks(self.d, self.d, None, None, ("eng", "jpn"))
        name = os.path.basename
        self.assertEqual([(e["key"], name(e["ref"]), name(e["src"])) for e in got["episodes"]], [
            ("s1e1", "Show S01E01 EN.mkv", "Show S01E01 PT.mkv"), ("s1e2", "Show S01E02 EN.mkv", ""),
            ("s1e3", "Show S01E03 EN.mkv", ""), ("s1e3", "", "Show S01E03 PT v2.mkv"),
            ("s1e3", "", "Show S01E03 PT.mkv"), ("s1e10", "Show S01E10 EN.mkv", "")])
        self.assertEqual(got["episodes"][1]["src_error"], "")
        self.assertEqual(got["src"]["choices"][0]["picks"][1], [-1, False])
        # the run takes the pairs alone
        seen, _, _ = self.run_batch(None)
        self.assertEqual(list(seen), ["Show S01E01 PT.mkv"])

    def test_given_pairs_and_events(self):
        out = self.path("out")
        os.makedirs(out)
        for n in (1, 2):
            base = os.path.join(out, f"Show S01E0{n} PT_synced")
            open(base + ".flac", "wb").close()
            with open(base + ".json", "w") as f:
                json.dump({}, f)
        given = self.pairs(("s1e3", "Show S01E03 EN.mkv", "Show S01E02 PT.mkv", True),
                           ("s1e1", "Show S01E01 EN.mkv", "Show S01E01 PT.mkv", False))
        events = []
        seen, _, summary = self.run_batch(None, given=given, event=lambda *a: events.append(a),
                                          progress=lambda *a: None)
        self.assertEqual(list(seen), ["Show S01E02 PT.mkv"])     # the done one is left alone
        self.assertEqual([e["episode"] for e in summary["episodes"]], ["s1e3", "s1e1"])
        self.assertIn((0, "ok"), events)
        self.assertEqual([e[1] for e in events if e[0] == 1], ["ok"])

    def test_stop_file(self):
        stop = self.path("stop")

        def event(n, state, *more):
            open(stop, "w").close()
        seen, _, summary = self.run_batch(None, event=event, progress=lambda *a: None, stop_file=stop)
        self.assertEqual(list(seen), ["Show S01E01 PT.mkv"])
        self.assertEqual([e["episode"] for e in summary["episodes"]], ["s1e1"])

    def test_accepted_episode_is_ok(self):
        from losslesssync.app.listen import accept
        rep = self.path("a.json")
        with open(rep, "w") as f:
            json.dump({"reference": "r", "source": "s", "gaps": [], "segments": [], "speed": 1.0,
                       "coverage_pct": 50.0, "verify": {"median_abs_ms": 9.0, "p95_abs_ms": 9.0}}, f)
        with open(self.path("batch_summary.json"), "w") as f:
            json.dump({"episodes": [{"episode": "s1e1", "status": "ok", "report": rep, "check": ["x"]}]}, f)
        accept(rep)
        with open(rep) as f:
            r = {"status": "ok", **summarize(json.load(f))}
        self.assertEqual(needs_check(r, 2.0), [])
        with open(self.path("index.html")) as f:
            self.assertNotIn("REVIEW", f.read())

    def test_bad_pairs(self):
        one = ("Show S01E01 EN.mkv", "Show S01E01 PT.mkv", False)
        with self.assertRaises(MediaError):     # both would write one output
            self.pairs(("a", *one), ("b", *one))
        got = self.pairs(("a", *one), ("a", "Show S01E02 EN.mkv", "Show S01E02 PT.mkv", False))
        self.assertEqual([g[0] for g in got], ["a", "a (2)"])

    def test_invalid_map_stops(self):
        for bad in ({"src": {"kind": ["por", "ac3"], "files": {}}},
                    {"src": {"kind": None, "files": {"x": {"aidx": "1", "kind": self.POR_AC3}}}},
                    {"src": {"kind": None, "files": {"x": {"aidx": 1}}}}):
            with self.subTest(bad), self.assertRaises(MediaError):
                self.map_file(bad)
        bad = self.path("bad.json")
        with open(bad, "w") as f:
            f.write("{nope")
        with self.assertRaises(MediaError):
            batch_mod.load_track_map(bad)
        with self.assertRaises(MediaError):
            batch_mod.load_track_map(self.path("missing.json"))

    def test_skipped_episode_made_with_another_track_warns(self):
        out = os.path.join(self.d, "out")
        os.makedirs(out)
        for n in (1, 2, 3):
            base = os.path.join(out, f"Show S01E0{n} PT_synced")
            open(base + ".flac", "wb").close()
            with open(base + ".json", "w") as f:
                json.dump({"reference_track": 0, "source_track": 0}, f)
        _, logs, _ = self.run_batch(self.src_map(self.POR_AC3))
        warns = [x for x in logs if "another track" in x]
        self.assertEqual(warns, ["warning: s1e2 was made with another track (a:0); "
                                 "use --overwrite to redo it"])
        self.assertTrue(os.path.exists(os.path.join(out, "Show S01E02 PT_synced.flac")))
        # nothing asked: nothing probed, nothing said
        self.streams.clear()
        _, logs, _ = self.run_batch(None)
        self.assertFalse([x for x in logs if "another track" in x])
        # asked for, but the file cannot be probed: ignored
        _, logs, _ = self.run_batch(self.src_map(self.POR_AC3))
        self.assertFalse([x for x in logs if "another track" in x])
