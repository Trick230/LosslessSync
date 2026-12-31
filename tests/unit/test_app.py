"""Saved options and console keys."""
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

from losslesssync.app import batch as batch_mod
from losslesssync.app import cli, config, console
from losslesssync.audio.media import MediaError

from . import ROOT


class SavedOptions(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = os.path.join(d.name, "sub", "ui-settings.txt")
        p = mock.patch.dict(os.environ, {"LLS_UI_SETTINGS": self.path, "LLS_CONFIG": "1"})
        p.start()
        self.addCleanup(p.stop)

    def write(self, text):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_round_trip_keeps_the_rest(self):
        self.write("ref-dir=/a=b\nmissing=0\nsettings=4\n")
        config.save({"fill": "silence", "loudness": "off", "stem-cache": "0", "jobs": "2", "dub-speed": "25",
                     "ref-speed": "23.976", "pitch": "KEEP"})
        got = config.load()
        self.assertEqual({k: got[k] for k in ("fill", "loudness", "stem-cache", "jobs", "pitch")},
                         {"fill": "silence", "loudness": "off", "stem-cache": "0", "jobs": "2", "pitch": "keep"})
        with open(self.path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("ref-dir=/a=b\n", text)
        self.assertIn("missing=2\n", text)
        d = config.defaults(got)
        self.assertEqual((d["speed"], d["jobs"], d["match_loudness"], d["stem_cache"]), ("1001/960", 2, False, 0.0))

    def test_rubberband_becomes_signalsmith(self):
        self.write("engine=3\nsettings=4\n")      # it was in the list
        self.assertEqual(config.load(), {"engine": "signalsmith"})

    def test_refusals(self):
        for bad in ({"fill": "loud"}, {"nope": "1"}, {"jobs": "0"}, {"stem-cache": "-1"}):
            with self.assertRaises(MediaError):
                config.save(bad)
        self.assertFalse(os.path.exists(self.path))
        self.write("fill=0\nsettings=3\n")          # an older window's: neither read nor written
        self.assertEqual(config.load(), {})
        with self.assertRaises(MediaError):
            config.save({"fill": "ref"})

    def run_batch(self, *argv):
        with mock.patch.object(batch_mod, "batch", return_value={"episodes": []}) as b, \
                mock.patch("builtins.print"), mock.patch.object(cli, "voices_ready"):
            cli.main(["batch", "--ref-dir", "r", "--out-dir", "o", *argv])
        return b.call_args

    def test_nothing_saved(self):
        for ready, want in ((True, ("me", "stems")), (False, ("silence", "signalsmith"))):
            with mock.patch.object(config, "stems_ready", return_value=ready):
                o = self.run_batch().args[3]
            self.assertEqual((o.fill, o.keep_engine, o.pitch, o.speed), (*want, "auto", "auto"))

    def test_command_line_wins(self):
        self.write("missing=0\njobs=3\nformat=0\nbit-depth=2\nsettings=4\n")
        c = self.run_batch()
        self.assertEqual((c.args[3].fill, c.kwargs["jobs"], c.args[3].bit_depth), ("me", 3, None))
        c = self.run_batch("--fill", "ref", "-j", "1", "--format", "wav")
        self.assertEqual((c.args[3].fill, c.kwargs["jobs"], c.args[3].bit_depth), ("ref", 1, "32f"))
        self.assertEqual(self.run_batch("--progress").args[3].fill, "silence")   # the window's own runs


class ConsoleKeys(unittest.TestCase):
    """A key pressed in a real console (Windows) or terminal (Linux), without Enter."""

    def wait_for(self, press):
        got, came = [], threading.Event()
        with console.Keys(lambda c: (got.append(c), came.set())):
            press()
            came.wait(5)
        self.assertEqual(got, ["s"])

    @unittest.skipUnless(sys.platform == "win32", "Windows")
    def test_windows(self):
        import subprocess
        # a console of its own, and a key event as the keyboard's (ungetwch is not seen by kbhit)
        code = """
import ctypes, struct, threading
from ctypes import wintypes
from losslesssync.app.console import Keys
k = ctypes.WinDLL("kernel32", use_last_error=True)
k.CreateFileW.restype = wintypes.HANDLE
h = wintypes.HANDLE(k.CreateFileW("CONIN$", 0xC0000000, 3, None, 3, 0, None))
got, came, n = [], threading.Event(), wintypes.DWORD()
with Keys(lambda c: (got.append(c), came.set())):
    key = struct.pack("<HHiHHHHI", 1, 0, 1, 1, 0x53, 0x1F, ord("S"), 0)
    if not k.WriteConsoleInputW(h, key, 1, ctypes.byref(n)):
        raise ctypes.WinError(ctypes.get_last_error())
    came.wait(10)
raise SystemExit(0 if got == ["s"] else f"got {got}")
"""
        r = subprocess.run([sys.executable, "-c", code], stderr=subprocess.PIPE, text=True, check=False, cwd=ROOT,
                           env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")},
                           creationflags=0x10)   # CREATE_NEW_CONSOLE
        self.assertEqual(r.returncode, 0, r.stderr)

    @unittest.skipIf(sys.platform == "win32", "Linux")
    def test_linux(self):
        import pty
        import termios
        ours, theirs = pty.openpty()
        with os.fdopen(theirs, "r") as term, mock.patch.object(sys, "stdin", term):
            was = termios.tcgetattr(theirs)
            self.wait_for(lambda: os.write(ours, b"S"))
            now = termios.tcgetattr(theirs)
            now[3] &= ~getattr(termios, "PENDIN", 0x20000000 if sys.platform == "darwin" else 0)   # set by macOS itself
            self.assertEqual(now, was)
        os.close(ours)
