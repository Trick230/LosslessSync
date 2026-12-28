"""Shared by the unit tests."""
from losslesssync.audio.media import AudioStream


def _st(i, lang, codec="ac3", ch=6, title=""):
    return AudioStream(index=i + 1, aidx=i, codec=codec, channels=ch, sample_rate=48000,
                       layout="", language=lang, title=title, duration=60.0, start_time=0.0)
