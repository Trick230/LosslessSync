"""Overall progress from the pipeline's stage callbacks, for the front ends (Tk GUI, the
`--progress` lines the native UI reads)."""
from __future__ import annotations

import sys

# weight of each pipeline stage in the overall progress bar (start fraction, span)
STAGES = {"decode": (0.00, 0.10), "speed": (0.10, 0.05), "anchors": (0.15, 0.30),
          "correct": (0.45, 0.10), "fine": (0.55, 0.08), "dropouts": (0.63, 0.07), "render": (0.70, 0.10),
          "verify": (0.80, 0.10), "encode": (0.90, 0.10), "done": (1.0, 0.0)}


STAGE_TEXT = {"start": "Starting", "decode": "Decoding", "speed": "Detecting the speed",
              "anchors": "Finding matches", "correct": "Correcting the speed", "fine": "Fine-tuning the sync",
              "dropouts": "Looking for dropouts", "render": "Building the track",
              "verify": "Checking the result", "encode": "Encoding", "fetch": "Downloading",
              "send": "Uploading", "done": "Done", "ok": "Done",
              "error": "Failed"}   # the window's words


def stage_text(stage: str) -> str:
    return STAGE_TEXT.get(stage, stage)


def overall(stage: str, frac: float) -> float:
    """0..1 for the whole sync from one stage's own fraction."""
    start, span = STAGES.get(stage, (0.0, 0.0))
    return min(1.0, start + span * max(0.0, min(1.0, frac)))


def emit(frac: float, label: str) -> None:
    """One machine-readable progress line on stdout: `@progress FRACTION LABEL`."""
    sys.stdout.write(f"@progress {frac:.4f} {label}\n")
    sys.stdout.flush()


def event(n: int, state: str, *more: str) -> None:
    """One line about episode n of a batch: `@episode N STATE ...`, separated by TABs."""
    fields = [" ".join(str(x).split()) for x in (n, state, *more)]
    sys.stdout.write("\t".join(["@episode", *fields]) + "\n")
    sys.stdout.flush()
