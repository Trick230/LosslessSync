"""A run watched in a terminal: one line that keeps up with it, and keys to steer it."""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time

from .progress import stage_text


def interactive() -> bool:
    return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty())


class Keys:
    """Single key presses while it is open, without Enter; Ctrl+C still interrupts."""

    def __init__(self, on_key):
        self.on_key = on_key
        self.over = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.old = None

    def __enter__(self):
        if sys.platform != "win32":
            import termios
            import tty
            try:
                self.old = termios.tcgetattr(sys.stdin.fileno())
                tty.setcbreak(sys.stdin.fileno())
            except (termios.error, OSError, ValueError):
                return self
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        if self.thread.is_alive():
            self.thread.join(1.0)
        if sys.platform != "win32" and self.old is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old)

    def _read(self):
        if sys.platform == "win32":
            import msvcrt
            while not self.over.wait(0.1):
                while msvcrt.kbhit():
                    self.on_key(msvcrt.getwch().lower())
        else:
            import select
            fd = sys.stdin.fileno()
            while not self.over.is_set():
                if select.select([fd], [], [], 0.2)[0]:
                    got = os.read(fd, 64)
                    if not got:
                        return
                    for c in got.decode(errors="ignore"):
                        self.on_key(c.lower())


def duration(s: float) -> str:
    s = round(s)
    return f"{s} s" if s < 60 else f"{s // 60} min" if s < 3600 else f"{s // 3600} h {s % 3600 // 60} min"


class Watch:
    """The line of a batch: the episode at work, its stage, what is left and the keys. `skip()` and
    `stop()` are what the batch asks; log() prints above the line."""

    def __init__(self, jobs: int = 1):
        self.jobs = jobs
        self.lock = threading.RLock()
        self.text = ""
        self.where = ""
        self.fraction = 0.0
        self.t0 = time.monotonic()
        self.skipping = self.stopping = False
        self.keys = Keys(self.key)

    def __enter__(self):
        self.keys.__enter__()
        return self

    def __exit__(self, *a):
        self.keys.__exit__(*a)
        with self.lock:
            self._line("")

    def key(self, c: str) -> None:
        if c == "s" and self.jobs == 1:
            self.skipping = True
        elif c == "q":
            self.stopping = not self.stopping
        self.draw()

    def skip(self) -> bool:
        """Whether the episode at work is to be left; asked for once, true once."""
        was, self.skipping = self.skipping, False
        return was

    def stop(self) -> bool:
        return self.stopping

    def progress(self, fraction: float, label: str) -> None:
        self.fraction = fraction
        name, _, stage = label.rpartition(" ")
        self.where = f"{name}  {stage_text(stage)}"
        self.draw()

    def log(self, msg: str) -> None:
        with self.lock:
            old = self.text
            self._line("")
            print(msg, flush=True)
            self._line(old)

    def draw(self) -> None:
        spent = time.monotonic() - self.t0
        left = f"  about {duration(spent / self.fraction * (1 - self.fraction))} left" if (
            self.fraction > 0.03 and spent > 5) else ""
        keys = ("  skipping it" if self.skipping else "  [s] skip" if self.jobs == 1 else "") + (
            "  stopping after this one, [q] go on" if self.stopping else "  [q] stop after this one")
        with self.lock:
            self._line(f"{self.where}  {self.fraction:.0%}{left} {keys}")

    def _line(self, text: str) -> None:
        text = text[:max(10, shutil.get_terminal_size().columns - 1)]
        sys.stdout.write("\r" + text.ljust(len(self.text)) + ("\r" if not text else ""))
        sys.stdout.flush()
        self.text = text
