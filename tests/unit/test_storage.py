"""Remote folders."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from unittest import mock

from losslesssync.app import batch as batch_mod
from losslesssync.app import cli, remote, storage, worker
from losslesssync.audio import media
from losslesssync.audio.media import AudioStream
from losslesssync.sync.pipeline import Options


@unittest.skipUnless(shutil.which("rclone"), "no rclone (lls test brings it)")
class Storage(unittest.TestCase):
    """A folder somewhere else (rclone's alias of a local one): the batch, claims and the worker."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = d.name
        for n in ("refs/Show S01E01 EN.mkv", "refs/Show S01E02 EN.mkv", "dubs/Show S01E01 PT.mkv",
                  "dubs/Show S01E02 PT.mkv"):
            p = os.path.join(self.d, "there", *n.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(n)
        conf = os.path.join(self.d, "rclone.conf")
        with open(conf, "w", encoding="utf-8") as f:
            f.write(f"[far]\ntype = alias\nremote = {os.path.join(self.d, 'there')}\n")
        for p in (mock.patch.dict(os.environ, {"RCLONE_CONFIG": conf}), mock.patch.object(storage, "SETTLE_S", 0.0),
                  mock.patch.object(worker, "POLL_S", 0.05),
                  mock.patch.object(storage, "HELD", os.path.join(self.d, "held")),
                  mock.patch.object(remote, "CACHE", os.path.join(self.d, "cache"))):
            p.start()
            self.addCleanup(p.stop)
        self.ran = []

    def sync(self, ref, src, out, opt, log_fn=print, progress=None, split=None):
        with open(ref) as f:
            self.ran.append(f.read()[-10:-7])
        if self.bad and self.bad in src:
            raise RuntimeError("bad file")
        open(out, "wb").close()
        rep = {"reference": ref, "source": src, "output": out, "coverage_pct": 100.0, "gaps": [], "dropouts": [],
               "segments": [], "verify": {"median_abs_ms": 0.1, "p95_abs_ms": 60.0, "max_abs_ms": 60.0, "points": []}}
        with open(opt.report, "w", encoding="utf-8") as f:
            json.dump(rep, f)
        return rep

    bad = ""

    def run_far(self, **kw):
        said = []
        with mock.patch.object(batch_mod, "sync", side_effect=self.sync), \
                mock.patch.object(batch_mod, "episode_html", return_value=None):
            got = remote.run("far:refs", "far:dubs", "far:out", Options(), log_fn=said.append, **kw)
        return got, said

    def there(self, *more):
        return sorted(os.listdir(os.path.join(self.d, "there", *more)))

    def test_names(self):
        for p in ("far:refs", "s3:b/c", "my drive:x", ":sftp,host=h:x", "far:"):
            self.assertTrue(storage.is_remote(p), p)
        for p in ("C:\\refs", "c:/refs", "refs", "./a:b", "/a/bc:d", "", None, "..\\x"):
            self.assertFalse(storage.is_remote(p), p)

    def test_batch(self):
        self.bad = "E02"
        got, _ = self.run_far()
        self.assertEqual([e["status"] for e in got["episodes"]], ["ok", "error"])
        self.assertEqual(self.there("out", ".claims"), [])
        self.assertEqual(os.listdir(remote.CACHE), [])
        self.bad = ""
        got, _ = self.run_far()                         # only what is missing
        self.assertEqual(self.ran, ["E01", "E02", "E02"])
        self.assertEqual([e["status"] for e in got["episodes"]], ["ok", "ok"])
        with open(os.path.join(self.d, "there", "out", "Show S01E02 PT_synced.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["reference"], "far:refs/Show S01E02 EN.mkv")
        with mock.patch("builtins.print") as said:
            cli.main(["review", "far:out", "S01E01", "--ok"])
            cli.main(["review", "far:out"])
        self.assertIn("1 OK, 1 to review, 0 failed", said.call_args.args[0])

    def test_left_to_the_machine_that_has_it(self):
        held = storage.Claim(storage.Folder("far:out"), "Show S01E01 PT_synced")
        self.assertTrue(held.take())
        self.assertFalse(storage.Claim(storage.Folder("far:out"), "Show S01E01 PT_synced").take())
        got, said = self.run_far()
        self.assertEqual([e["episode"] for e in got["episodes"]], ["s1e2"])
        self.assertIn("s1e1 is being done by another machine", said)
        with mock.patch.object(storage, "STALE_S", -1.0):      # that machine is gone
            self.assertEqual(len(self.run_far()[0]["episodes"]), 2)
        held.drop()

    def test_one_of_many_claims_it(self):
        with mock.patch.object(storage, "SETTLE_S", 3.0):
            claims = [storage.Claim(storage.Folder("far:out"), "x") for _ in range(4)]
            won = []
            ts = [threading.Thread(target=lambda c=c: won.append(c.take())) for c in claims]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(sorted(won), [False, False, False, True])
            for c in claims:
                c.drop()

    def test_one_of_two_claims_it_where_writing_is_slow(self):
        write = storage.Folder.write

        def slow(folder, name, text):
            time.sleep(0.3)
            write(folder, name, text)
        with mock.patch.object(storage, "SETTLE_S", 0.4), mock.patch.object(storage.Folder, "write", slow):
            alone = storage.Claim(storage.Folder("far:out"), "y")
            self.assertTrue(alone.take())
            alone.drop()
            claims = [storage.Claim(storage.Folder("far:out"), "x") for _ in range(2)]
            won = []
            ts = [threading.Thread(target=lambda c=c: won.append(c.take())) for c in claims]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(sorted(won), [False, True])
            for c in claims:
                c.drop()

    def test_a_claim_of_a_killed_process_ends_at_once(self):
        code = ("import os, sys; from losslesssync.app import storage; storage.SETTLE_S = 0; "
                f"storage.HELD = {storage.HELD!r}; "
                "c = storage.Claim(storage.Folder('far:out'), 'x'); print(c.take(), flush=True); os._exit(1)")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(p.stdout.strip(), "True", p.stderr)
        self.assertEqual(len(self.there("out", ".claims")), 1)
        c = storage.Claim(storage.Folder("far:out"), "x")
        self.assertTrue(c.take())
        self.assertEqual(self.there("out", ".claims"), [c.name])
        c.drop()

    def test_a_folder_there_as_the_window_runs_it(self):
        fake = [AudioStream(1, 0, "ac3", 6, 48000, "5.1", "eng", "", 60.0, 0.0)]
        opened = []
        with mock.patch.object(media, "audio_streams", side_effect=lambda p: opened.append(p) or fake), \
                mock.patch("builtins.print") as said:
            cli.main(["batch", "--ref-dir", "far:refs", "--src-dir", "far:dubs", "--out-dir", "far:out",
                      "--list-tracks"])
        lines = said.call_args.args[0].split("\n")
        self.assertIn("E\t0\ts1e1\tfar:refs/Show S01E01 EN.mkv\tfar:dubs/Show S01E01 PT.mkv\t\t", lines)
        self.assertEqual(len(opened), 4)
        self.assertTrue(all(p.startswith("http://127.0.0.1:") for p in opened), opened)
        events = []
        given = [("b", "far:refs/Show S01E02 EN.mkv", "far:dubs/Show S01E02 PT.mkv", False),
                 ("a", "far:refs/Show S01E01 EN.mkv", "far:dubs/Show S01E01 PT.mkv", False)]
        self.bad = "E01"
        got, _ = self.run_far(given=given, event=lambda *a: events.append(a))
        self.assertEqual([e["episode"] for e in got["episodes"]], ["a", "b"])
        self.assertEqual([e[:2] for e in events if e[1] != "run"], [(0, "review"), (1, "failed")])
        events.clear()
        self.run_far(given=given[:1], event=lambda *a: events.append(a))      # done before
        self.assertEqual([e[:2] for e in events], [(0, "review")])
        self.assertEqual(self.ran, ["E02", "E01"])
        self.run_far(given=[(*given[0][:3], True)])
        self.assertEqual(self.ran, ["E02", "E01", "E02"])

    def test_files_there(self):
        with storage.Reach() as at:
            self.assertEqual(at("here.mkv"), "here.mkv")
            url = at("far:dubs/Show S01E01 PT.mkv")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url) as f:
                self.assertEqual(f.read(), b"dubs/Show S01E01 PT.mkv")
        self.assertEqual(storage.split("far:a/b\\c.mkv"), ("far:a/b", "c.mkv"))
        self.assertEqual(storage.split("far:c.mkv"), ("far:", "c.mkv"))

    def test_a_claim_that_does_not_show_is_no_claim(self):
        with mock.patch.object(storage.Folder, "list", return_value={}):
            with self.assertRaisesRegex(storage.StorageError, "does not keep"):
                storage.Claim(storage.Folder("far:out"), "x").take()

    def ask(self, separate, model="m.ckpt"):
        src, out = os.path.join(self.d, "in.flac"), os.path.join(self.d, "voice.flac")
        with open(src, "wb") as f:
            f.write(b"audio")
        with mock.patch.object(worker, "separate", side_effect=separate), mock.patch.object(worker, "note"), \
                mock.patch.dict(os.environ):
            t = threading.Thread(target=worker.serve, args=("far:queue", 0.1))
            t.start()
            try:
                worker.ask("far:queue", src, out, model)
            finally:
                t.join()
        with open(out, "rb") as f:
            return f.read()

    def test_worker(self):
        def separate(src, out, model, models):
            with open(src, "rb") as f, open(out, "wb") as g:
                g.write(f.read() + model.encode())
        self.assertEqual(self.ask(separate), b"audiom.ckpt")
        self.assertEqual(self.there("queue"), [".claims"])

    def test_an_older_worker_is_refused(self):
        def separate(src, out, model, models):
            with open(out, "wb") as f:
                f.write(b"music")
        write = storage.Folder.write
        def older(folder, name, text):
            write(folder, name, text.replace(', "stem": "vocals"', ""))
        with mock.patch.object(storage.Folder, "write", older):
            with self.assertRaisesRegex(storage.StorageError, "older LosslessSync"):
                self.ask(separate)

    def test_queue_named_from_another_folder(self):
        ns = types.SimpleNamespace(separate_at="queue")
        with mock.patch.dict(os.environ):
            cli.separate_there(ns)
            self.assertEqual(os.environ["LLS_SEPARATE_AT"], os.path.abspath("queue"))
            ns.separate_at = "far:queue"
            cli.separate_there(ns)
            self.assertEqual(os.environ["LLS_SEPARATE_AT"], "far:queue")

    def test_worker_failure(self):
        with self.assertRaisesRegex(storage.StorageError, "no memory"):
            self.ask(RuntimeError("no memory"))
        with self.assertRaisesRegex(storage.StorageError, "not a model"):
            self.ask(None, "../../x.ckpt")
        self.assertEqual(self.there("queue"), [".claims"])
