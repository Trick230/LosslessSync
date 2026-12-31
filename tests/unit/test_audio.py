"""WAV files, encoder arguments and rendering."""
import os
import struct
import tempfile
import unittest

import numpy as np

from losslesssync.audio.media import MediaError, audio_streams, encode_args, loudness
from losslesssync.audio.render import render
from losslesssync.audio.wavio import WavWriter, read_info
from losslesssync.stretch import signalsmith


class WavIO(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "a.wav")

    def tearDown(self):
        self.dir.cleanup()

    def test_loudness_mono_as_two_speakers(self):
        x = 0.1 * np.random.default_rng(0).standard_normal((48000 * 3, 1)).astype(np.float32)
        got = []
        for ch in (1, 2):
            w = WavWriter(self.path, len(x), ch, 48000)
            w.write(np.repeat(x, ch, axis=1))
            w.close()
            got.append(loudness(self.path, audio_streams(self.path)[0], [(0.0, 3.0)])[0])
        self.assertAlmostEqual(got[0], got[1], delta=0.11)

    def test_round_trip(self):
        x = np.random.default_rng(0).standard_normal((1000, 2)).astype(np.float32)
        w = WavWriter(self.path, 1000, 2, 48000, mask=3)
        w.write(x[:600])
        w.write(x[600:])
        w.close()
        info = read_info(self.path)
        self.assertEqual((info.frames, info.channels, info.sr, info.mask), (1000, 2, 48000, 3))
        m = info.memmap()
        np.testing.assert_array_equal(m, x)
        del m                                # Windows: the map holds the file open

    def test_close_pads_with_silence(self):
        w = WavWriter(self.path, 500, 1, 8000)
        w.write(np.ones((100, 1), np.float32))
        w.close()
        info = read_info(self.path)
        m = info.memmap()
        self.assertEqual(info.frames, 500)
        self.assertEqual(float(m[:100].sum()), 100.0)
        self.assertEqual(float(np.abs(m[100:]).sum()), 0.0)
        del m

    def test_write_past_length(self):
        w = WavWriter(self.path, 10, 1, 8000)
        with self.assertRaises(ValueError):
            w.write(np.zeros((11, 1), np.float32))
        w.close()

    def test_rejects_int_pcm(self):
        fmt = struct.pack("<HHIIHH", 1, 1, 8000, 16000, 2, 16)
        data = b"\0" * 20
        body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
        with open(self.path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", len(body)) + body)
        with self.assertRaises(ValueError):
            read_info(self.path)

    def test_rejects_non_wav(self):
        with open(self.path, "wb") as f:
            f.write(b"not a wav file at all")
        with self.assertRaises(ValueError):
            read_info(self.path)


class Render(unittest.TestCase):
    def test_butt_splice_keeps_continuous_sound(self):
        # two pieces of one source with the same offset: the splice's cross-fade must give
        # the source back exactly (no dip to silence)
        with tempfile.TemporaryDirectory() as d:
            sr, n = 8000, 8000
            x = np.random.default_rng(1).standard_normal((n, 2)).astype(np.float32)
            src, out = os.path.join(d, "src.wav"), os.path.join(d, "out.wav")
            w = WavWriter(src, n, 2, sr)
            w.write(x)
            w.close()
            pieces = [{"start": 0.0, "end": 0.5, "offset": 0.0},
                      {"start": 0.5, "end": 1.0, "offset": 0.0}]
            render(read_info(src), pieces, n, out)
            m = read_info(out).memmap()
            np.testing.assert_allclose(m, x, atol=1e-6)
            del m
            # an offset jump at the splice: each side reads its own source mapping
            pieces[1]["offset"] = -0.1           # the second piece reads 800 frames later
            render(read_info(src), pieces, n, out)
            m = read_info(out).memmap()
            s, h = 4000, 16                      # splice frame, splice_ms / 2 at 8 kHz
            np.testing.assert_allclose(m[:s - h], x[:s - h], atol=1e-6)
            np.testing.assert_allclose(m[s + h:n - 800], x[s + h + 800:], atol=1e-6)
            t = (np.arange(2 * h) + 0.5) / (2 * h)
            up = (0.5 - 0.5 * np.cos(np.pi * t))[:, None]
            np.testing.assert_allclose(m[s - h:s + h], x[s - h:s + h] * (1 - up)
                                       + x[s - h + 800:s + h + 800] * up, atol=1e-5)
            del m
            # a gap filled with the same signal: the pieces' fades cross-fade into the fill,
            # so the source comes back exactly
            pieces = [{"start": 0.0, "end": 0.4, "offset": 0.0},
                      {"start": 0.6, "end": 1.0, "offset": 0.0}]
            render(read_info(src), pieces, n, out, fill=read_info(src), fade_ms=50.0)
            m = read_info(out).memmap()
            np.testing.assert_allclose(m, x, atol=1e-6)
            del m


class EncodeArgs(unittest.TestCase):
    def test_defaults_unchanged(self):
        self.assertEqual(encode_args("flac"), (
            ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24",
             "-compression_level", "8"], []))
        self.assertEqual(encode_args("wav"), (["-c:a", "pcm_s24le", "-rf64", "auto"], []))
        self.assertEqual(encode_args("flac", "24"), encode_args("flac"))

    def test_16_bit_is_dithered(self):
        args, flt = encode_args("flac", "16")
        self.assertIn("s16", args)
        self.assertEqual(flt, ["-af", "aresample=osf=s16:dither_method=triangular"])
        args, flt = encode_args("wav", "16")
        self.assertEqual(args, ["-c:a", "pcm_s16le", "-rf64", "auto"])
        self.assertEqual(len(flt), 2)

    def test_float_wav_only(self):
        self.assertEqual(encode_args("wav", "32f")[0], ["-c:a", "pcm_f32le", "-rf64", "auto"])
        with self.assertRaises(MediaError):
            encode_args("flac", "32f")

    def test_sample_rate(self):
        _, flt = encode_args("ac3", None, 48000)
        self.assertEqual(flt, ["-af", "aresample=48000:resampler=soxr:precision=28"])
        _, flt = encode_args("flac", "16", 44100)
        self.assertEqual(flt[1], "aresample=44100:resampler=soxr:precision=28,"
                                 "aresample=osf=s16:dither_method=triangular")


class PitchShift(unittest.TestCase):
    def test_signalsmith_shift(self):
        """Same length and place, the pitch moved, both channels, no temporary file left."""
        if not signalsmith.available():
            self.skipTest("lls-dsp without Signalsmith")
        sr, n, ratio = 48000, 48000 * 4 + 137, 1.0427083
        t = np.arange(n) / sr
        x = np.stack([0.2 * np.sin(2 * np.pi * f * t) * (t > 1.5) for f in (440, 660)], 1)
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.wav"), os.path.join(d, "b.wav")
            w = WavWriter(a, n, 2, sr)
            w.write(x.astype(np.float32))
            w.close()
            signalsmith.pitch_shift(a, b, ratio)
            y = np.array(read_info(b).memmap())
            self.assertEqual(sorted(os.listdir(d)), ["a.wav", "b.wav"])
        self.assertEqual(y.shape, x.shape)
        for c, f in enumerate((440, 660)):
            z = np.abs(np.fft.rfft(y[2 * sr:3 * sr, c] * np.hanning(sr)))
            self.assertAlmostEqual(z.argmax(), f * ratio, delta=1.0)
        self.assertLess(np.abs(y[:int(1.35 * sr)]).max(), 0.02)
        self.assertGreater(np.abs(y[int(1.6 * sr):int(1.7 * sr)]).max(), 0.1)
