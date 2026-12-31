"""The saved options (`lls config`): the window's settings file, read as the command line's defaults."""
from __future__ import annotations

import os
from collections.abc import Callable
from fractions import Fraction

from .. import CMD, LLS, dotenv, venv_python
from ..audio.media import MediaError

VERSION = "4"   # of the file's format (crates/lls-ui/src/core.rs); an older one is the window's to migrate
RATES = {"23.976": Fraction(24000, 1001), "24": Fraction(24), "25": Fraction(25)}
ONOFF = ("off", "on")

# name: (key in the file, its values in the file's order, what it is)
CHOICES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "pitch": ("pitch", ("keep", "auto"), "the dub's pitch: as broadcast, or restored (auto)"),
    "engine": ("engine", ("stems", "signalsmith", "wsola"), "what stretches a kept pitch"),
    "fill": ("missing", ("me", "ref", "silence"), "missing parts: the reference's music and effects, all, silence"),
    "ref-speed": ("ref-speed", ("auto", *RATES), "the reference's frame rate"),
    "dub-speed": ("dub-speed", ("auto", *RATES), "the dub's frame rate"),
    "format": ("format", ("flac", "wav"), "batch: the output's format"),
    "bit-depth": ("bit-depth", ("16", "24", "32f"), "32f is WAV only"),
    "sample-rate": ("sample-rate", ("dub", "44100", "48000", "96000"), "Hz; dub: the dub's own"),
    "loudness": ("loudness", ONOFF, "match the reference's loudness"),
    "enhance": ("enhance", ONOFF, "bring the dub's sound closer to the reference's"),
    "verify-deep": ("verify-deep", ONOFF, "engine stems: check more of the result"),
    "jobs": ("jobs", tuple(str(n) for n in range(1, 9)), "batch: episodes at once"),
    "stem-cache": ("stem-cache-gb", (), "GB of separated voices to keep, 0 to keep none"),
    "theme": ("theme", ("system", "light", "dark"), "the window's"),
}
DEFAULTS = {"pitch": "auto", "engine": "stems", "fill": "me", "ref-speed": "auto", "dub-speed": "auto",
            "format": "flac", "bit-depth": "24", "sample-rate": "dub", "loudness": "on", "enhance": "off",
            "verify-deep": "off", "jobs": "1", "stem-cache": "10", "theme": "system"}
_BY_NAME = {"jobs", "loudness", "enhance", "verify-deep"}   # the file has the value itself, not its place


def stems_ready() -> bool:
    """Whether the voices can be separated: here (`lls setup --stems`), or elsewhere."""
    ready = os.path.isfile(venv_python("venv-sep")) or bool(os.environ.get("LOSSLESSSYNC_EXT_PYTHON"))
    if os.environ.get("LLS_ENV") == "cloud":
        env = {**dotenv(), **os.environ}
        return ready and bool(env.get("LLS_SEPARATE_AT") or env.get("LLS_SEPARATE_CMD"))
    return ready


def standard(ready: bool) -> dict[str, str]:
    """What applies when nothing is saved, in the window too: the voices separated only where they can be."""
    return DEFAULTS if ready else {**DEFAULTS, "engine": "signalsmith", "fill": "silence"}


def path() -> str:
    return os.environ.get("LLS_UI_SETTINGS") or os.path.join(LLS, "ui-settings.txt")


def _raw() -> dict[str, str]:
    try:
        with open(path(), encoding="utf-8") as f:
            return dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise MediaError(f"cannot read the saved options {path()}: {e}") from e


def _word(name: str, v: str) -> str:
    return {"true": "on", "false": "off"}.get(v, v) if CHOICES[name][1] == ONOFF else v


def load() -> dict[str, str]:
    """{name: value} of what is saved, invalid values left out."""
    raw = _raw()
    if raw and raw.get("settings") != VERSION:
        return {}
    out = {}
    for name, (key, values, _) in CHOICES.items():
        v = raw.get(key)
        if name == "engine" and v == "3":   # Rubber Band, no longer listed
            v = "1"
        if name == "stem-cache" and raw.get("stem-cache") == "false":
            v = "0"
        if v is None:
            continue
        if name == "stem-cache":
            if v.isdigit() and int(v) <= 1000:
                out[name] = v
        elif name in _BY_NAME:
            if _word(name, v) in values:
                out[name] = _word(name, v)
        elif v.isdigit() and int(v) < len(values):
            out[name] = values[int(v)]
    return out


def save(changes: dict[str, str]) -> None:
    """Writes these values into the file, the rest of it untouched."""
    raw = _raw()
    if raw and raw.get("settings") != VERSION:
        raise MediaError(f"the saved options are from an older version: open the window once ({CMD} gui)")
    for name, v in changes.items():
        if name not in CHOICES:
            raise MediaError(f"no option {name!r}: {', '.join(CHOICES)}")
        key, values, _ = CHOICES[name]
        v = v.strip().lower()
        if name == "stem-cache":
            if not v.isdigit() or int(v) > 1000:
                raise MediaError("stem-cache is a whole number of GB, 0 to 1000")
            raw["stem-cache"] = "false" if v == "0" else "true"
            if v != "0":
                raw[key] = v
            continue
        if v not in values:
            raise MediaError(f"{name} is one of: {', '.join(values)}")
        raw[key] = {"on": "true", "off": "false"}.get(v, v) if name in _BY_NAME else str(values.index(v))
    raw.pop("settings", None)
    raw["settings"] = VERSION
    file = os.path.realpath(path())   # a linked file is written through
    try:
        os.makedirs(os.path.dirname(file), exist_ok=True)
        with open(file + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(f"{k}={v}\n" for k, v in raw.items())
        os.replace(file + ".tmp", file)
    except OSError as e:
        raise MediaError(f"cannot save the options: {e}") from e


def _speed(saved: dict[str, str]) -> str:
    r, d = (RATES.get(saved.get(k, "auto")) for k in ("ref-speed", "dub-speed"))
    if r is None or d is None:
        return "auto"
    x = d / r
    return f"{x.numerator}/{x.denominator}"


def defaults(saved: dict[str, str]) -> dict[str, object]:
    """The command line's defaults (argparse names) for the saved options."""
    out: dict[str, object] = {}
    to: dict[str, tuple[str, Callable[[str], object]]] = {
        "pitch": ("pitch", str), "engine": ("keep_engine", str), "fill": ("fill", str),
        "format": ("format", str), "bit-depth": ("bit_depth", lambda v: None if v == "24" else v),
        "sample-rate": ("sample_rate", lambda v: None if v == "dub" else int(v)),
        "loudness": ("match_loudness", lambda v: v == "on"), "enhance": ("enhance", lambda v: v == "on"),
        "verify-deep": ("verify_deep", lambda v: v == "on"), "jobs": ("jobs", int),
        "stem-cache": ("stem_cache", float)}
    for name, v in saved.items():
        if name in to:
            out[to[name][0]] = to[name][1](v)
    if "ref-speed" in saved or "dub-speed" in saved:
        out["speed"] = _speed(saved)
    return out


def show() -> str:
    now = {**standard(stems_ready()), **load()}
    w = max(map(len, CHOICES))
    out = []
    for name, (_, values, what) in CHOICES.items():
        out.append(f"{name:<{w}}  {now[name]:<11}  {what}")
        if values and values != ONOFF and name != "jobs":
            out.append(f"{'':<{w}}  {'':<11}  {', '.join(values)}")
    return "\n".join(out)
