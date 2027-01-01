"""What the window's review of a batch needs: a short clip to judge the sync by, and taking an
episode's flags back once it was listened to."""
from __future__ import annotations

import json
import os

from ..audio import media
from ..sync.review import HEARD_MS
from . import report_html
from .batch import episode_html

MARGIN_S = 3.0      # before and after the stretch
MAX_S = 90.0        # a longer stretch: its start


def clip(ref: str, dub: str, start: float, end: float, out_base: str) -> str:
    """The stretch of the reference with the synced dub, to play in any player. With a picture:
    OUT_BASE.mkv, the reference's video, the dub and, as a second track, the reference's audio.
    Without one: OUT_BASE.wav, the reference in the left ear and the dub in the right. Returns the path."""
    a = max(0.0, start - MARGIN_S)
    n = min(end + MARGIN_S - a, MAX_S)
    video = any(s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
                for s in media.probe(ref).get("streams", []))
    streams = media.audio_streams(ref)
    cmd = [media.tool("ffmpeg"), "-y", "-v", "error"]
    for path in (ref, dub):
        cmd += ["-ss", f"{a:.3f}", "-t", f"{n:.3f}", "-i", path]
    if video:
        # encoded again: a copied picture could only start at a key frame
        out = out_base + ".mkv"
        cmd += ["-map", "0:v:0", "-map", "1:a:0", *(["-map", "0:a:0"] if streams else []),
                "-vf", "scale=-2:'min(720,ih)',format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
                "-crf", "24", "-c:a", "flac", "-metadata:s:a:0", "title=Dub",
                *(["-metadata:s:a:1", "title=Reference"] if streams else []), "-disposition:a:0", "default"]
    else:
        out = out_base + ".wav"
        mono = "aresample=48000,aformat=channel_layouts=mono"
        cmd += ["-filter_complex", f"[0:a:0]{mono}[l];[1:a:0]{mono}[r];[l][r]join=inputs=2:channel_layout=stereo"]
    media.run([*cmd, out])
    return out


def accept(report: str, p95_ms: float = HEARD_MS) -> None:
    """Marks the episode of a JSON report as listened to: nothing of it is to review any more, in
    its report, its page and the batch's index."""
    try:
        with open(report, encoding="utf-8") as f:
            data = json.load(f)
        data["accepted"] = True
        _write(report, data)
    except (OSError, ValueError, TypeError) as e:
        raise media.MediaError(f"cannot mark {report}: {e}") from e
    episode_html(report, p95_ms)
    out_dir = os.path.dirname(os.path.abspath(report))
    path = os.path.join(out_dir, "batch_summary.json")
    try:
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        for ep in summary["episodes"]:
            if os.path.basename(ep["report"]) == os.path.basename(report):
                ep["check"] = []
        _write(path, summary)
        with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
            f.write(report_html.batch_index(summary, out_dir))
    except (OSError, ValueError, KeyError, TypeError):
        pass    # no batch here, or not one of ours: the report itself is marked


def _write(path: str, data: dict) -> None:
    """The whole file or the old one, never half of it."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
