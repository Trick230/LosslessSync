"""Which audio track of each file a folder run uses: the user names a KIND of track (its
signature) once and every file gets its best match. Pure functions over AudioStream lists."""
from __future__ import annotations

from collections import Counter

from ..audio.media import AudioStream

# words of a title that mark an extra track (commentary, audio description, karaoke ...)
EXTRA_WORDS = ("comment", "coment", "komment", "descri", "narra", "karaoke")


# language tags that name one language: two-letter, bibliographic and terminological codes -> one
_LANG = {"pt": "por", "en": "eng", "ja": "jpn", "de": "deu", "ger": "deu", "fr": "fra", "fre": "fra",
         "es": "spa", "it": "ita", "nl": "nld", "dut": "nld", "ru": "rus", "zh": "zho", "chi": "zho",
         "ko": "kor", "cs": "ces", "cze": "ces", "el": "ell", "gre": "ell", "ro": "ron", "rum": "ron",
         "sv": "swe", "pl": "pol", "tr": "tur", "ar": "ara", "hi": "hin", "hu": "hun", "id": "ind",
         "uk": "ukr", "vi": "vie"}


def lang_base(lang: str) -> str:
    """A language tag without its region (pt-BR), the same code for the same language (pt, por);
    untagged and "und" are ""."""
    base = lang.strip().lower().replace("_", "-").split("-")[0]
    return "" if base == "und" else _LANG.get(base, base)


def _clean(text: str) -> str:
    return " ".join(text.split())


def signature(s: AudioStream) -> tuple[str, str, int, str]:
    """(language, codec, channels, title): an undetermined language counts as untagged."""
    lang = s.language.strip().lower()
    return ("" if lang == "und" else lang, s.codec, s.channels, _clean(s.title).casefold())


def info(s: AudioStream, auto: bool) -> dict:
    """The track as the window lists it (one line of `probe --tracks`)."""
    return {"aidx": s.aidx, "auto": auto, "language": _clean(s.language), "codec": _clean(s.codec),
            "channels": s.channels, "layout": _clean(s.layout), "title": _clean(s.title)}


def _extra(title: str) -> bool:
    return any(w in title for w in EXTRA_WORDS)


def find(streams: list[AudioStream], words: str, auto: AudioStream) -> int | None:
    """The track whose language, codec, channels and title hold all these words ("por ac3 5.1"); of
    several, the automatic pick when it is one of them, else the first. None: no track has them."""
    def has(s: AudioStream, w: str) -> bool:
        text = f"{s.codec} {s.channels}ch {s.layout} {s.title}".casefold()
        return w in text or lang_base(w) == lang_base(s.language) != ""
    got = [s for s in streams if all(has(s, w) for w in words.casefold().replace(",", " ").split())]
    if not got:
        return None
    return (auto if any(s is auto for s in got) else got[0]).aidx


def match(streams: list[AudioStream], sig: tuple, fallback: AudioStream) -> tuple[int, bool]:
    """(aidx, exact): the track of a file that best fits `sig`. exact only for the one track
    with that very signature; `fallback` (the role's automatic pick) when no track has the
    wanted language."""
    same = [s for s in streams if signature(s) == sig]
    if same:
        return same[0].aidx, len(same) == 1
    lang, codec, channels, title = sig
    cands = [s for s in streams if lang_base(s.language) == lang_base(lang)]
    if not cands:
        return fallback.aidx, False

    def rank(s: AudioStream):
        t = signature(s)[3]
        return (t != title, _extra(t) != _extra(title), signature(s)[0] != lang,
                s.channels != channels, s.codec != codec, s.aidx)
    return min(cands, key=rank).aidx, False


def choices(files: list[list[AudioStream]]) -> list[tuple[tuple, int, AudioStream]]:
    """Distinct signatures over the files: (signature, files having it, an example track),
    most frequent first (equal counts: first seen first)."""
    count: Counter = Counter()
    example: dict[tuple, AudioStream] = {}
    for streams in files:
        sigs = {signature(s) for s in streams}
        count.update(sigs)
        for s in streams:
            example.setdefault(signature(s), s)
    order = {sig: i for i, sig in enumerate(example)}
    return [(sig, n, example[sig]) for sig, n in sorted(count.items(), key=lambda x: (-x[1], order[x[0]]))]
