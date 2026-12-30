<div align="center">

# LosslessSync

**Automatic, sample-accurate sync of a dubbed audio track onto another release's timeline.**

[![ci](https://github.com/Trick230/LosslessSync/actions/workflows/ci.yml/badge.svg)](https://github.com/Trick230/LosslessSync/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-0078d4)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

Take a dub from a TV recording, and LosslessSync lines it up with a Blu-ray: it corrects
the speed, works around commercial breaks and edits, and writes the result losslessly. It matches
on the music and effects both versions share, so the dialogue language does not matter.

<p align="center">
  <img src="docs/images/window-folder.png" width="720" alt="The window with a folder of episodes ready to sync">
</p>

The same is there as a window and as a command line:

```console
$ lls sync --ref episode.mkv --src tv.ts -o dub.flac
  reference: flac 6ch 48000 Hz lang=eng dur=7.0 min
  source   : mp2 2ch 48000 Hz lang=por dur=7.7 min
  speed refined to x1.0427083 (exact ratio)
  pitch: speed-up with pitch shift -> resample
  speed x1.0427083 (1001/960), mode resample, coverage 94.3%
  #  ref start    ref end      src start    src end      offset(ms)  method
  0  0:00:00.000  0:02:30.000  0:00:07.682  0:02:31.538   -8010.467  phat
  1  0:02:30.000  0:04:10.001  0:03:43.466  0:05:19.372  -83010.442  phat
  2  0:04:14.001  0:06:39.999  0:05:19.372  0:07:39.389  -79010.445  phat
  gap 0:04:10.001 - 0:04:14.001 (4.00 s, no source)
  76/76 windows measured: median 0.027 ms, p95 0.029 ms, 100.0% within 1 ms
  encoding flac -> dub.flac
done in 18 s
```

<sub>Abridged output on the synthetic PAL test case: a 25 fps broadcast with an ad break and a
cut scene, found and synced automatically.</sub>

## Highlights

- **Sub-millisecond accuracy.** Each segment is aligned with GCC-PHAT and the result is measured
  against the reference before it is written.
- **Hands-off.** Speed (PAL 25 vs 23.976 fps and other ratios), ad breaks, cut scenes, sped-up
  credits and signal dropouts are detected automatically.
- **Lossless.** Keeps the source's channels and sample rate; FLAC 24-bit by default, or mux
  straight into an MKV.
- **Original pitch, if you want it.** Can render on the new timing while keeping the
  broadcaster's pitch (Signalsmith Stretch), optionally with GPU source separation.
- **Whole seasons.** Batch mode pairs episodes by name, writes an HTML report per episode and says
  which stretches are worth a listen.
- **Any machine.** The files can be in any storage rclone reaches, several machines can share a
  season, and the GPU can be on another one.
- **Self-contained.** One command sets everything up inside the project folder. Nothing is
  installed on the system.

## Accuracy

| Material | Timing error against the reference |
| --- | --- |
| Synthetic PAL case with ad break and edits (CI) | median 0.03 ms, max 0.03 ms |
| Real TV episode, resampled | median 0.01 ms, max 0.09 ms |
| Synthetic PAL case, original pitch kept (Signalsmith) | median 0.58 ms, p95 1.15 ms |
| Real TV episode, original pitch kept (separated stems) | p95 1.3 ms |

CI runs 17 synthetic cases with known ground truth on every push, plus a real-episode
regression check.

| Speed, one real TV episode on a desktop PC | Wall time |
| --- | --- |
| Resampled (`--pitch resample`) | 33-36 s |
| Original pitch kept (`--pitch keep`, Signalsmith) | 40 s |

## Installation

```sh
git clone https://github.com/Trick230/LosslessSync.git
cd LosslessSync
./lls setup        # Windows: lls setup
./lls gui          # the window; or the command line, below
```

`lls setup` downloads pinned, checksummed tools (Python, ffmpeg with Rubber Band, native DSP
kernels) into `.lls/`. The folder can be moved or copied. Windows and Linux, x64 and ARM64; macOS 12 or
later, Apple Silicon and Intel.

Optional: `./lls setup --stems` adds GPU source separation (NVIDIA, AMD, Intel Arc or Apple Silicon, 3-5 GB).

On a server or in the cloud, the same commands work, or use the `Dockerfile` or the Modal example:
[Servers and clouds](docs/GUIDE.md#servers-and-clouds).

## Usage

```sh
lls tracks episode.mkv tv.ts                                   # list the audio tracks
lls sync --ref episode.mkv --src tv.ts -o dub.flac --report dub.html
lls sync --ref episode.mkv --src tv.ts -o dub.flac --mux episode_dub.mkv
lls sync --ref episode.mkv --src tv.ts --pitch keep -o dub.flac   # keep the original pitch
lls batch --ref-dir season5 --out-dir synced -j 2              # a whole season
lls review synced                                              # what to listen to
lls batch --ref-dir cloud:refs --src-dir cloud:dubs --out-dir cloud:synced   # folders in a storage
lls config                                                     # the options you want every time
lls gui                                                        # graphical interface
```

| Option | Default | Description |
| --- | --- | --- |
| `--speed` | `auto` | `auto`, `pal`, `1`, or a ratio such as `1001/960`: a starting point refined from the audio; detection takes over when the audio does not follow it |
| `--pitch` | `auto` | `resample`, `tempo`, or `keep` (original pitch on the new timing) |
| `--keep-engine` | `stems` with `--stems` set up, else `signalsmith` | stretcher for `keep`: also `wsola` or `rubberband` |
| `--fill` | `me` with `--stems` set up, else `silence` | gaps: `silence`, `ref`, or `me` (the reference without its vocals) |
| `--codec`, `--bitrate` | from extension | `.flac`, `.wav`, `.ac3`, `.eac3`, `.m4a`, `.mka` |
| `--ref-track`, `--src-track` | auto | pick tracks: a number or words (see `lls tracks`) |

All options, batch pairing rules, the report format and the pipeline in detail:
**[docs/GUIDE.md](docs/GUIDE.md)**, or `lls sync --help`.

## How it works

1. **Speed:** candidate frame-rate ratios are scored and refined to an exact fraction.
2. **Anchors:** short chunks of the source are matched across the reference and grouped
   into segments of constant offset.
3. **Fine offsets:** each segment is refined with GCC-PHAT, or onset flux for time-stretched
   sources.
4. **Cuts and dropouts:** cut points go where similarity to the reference changes; lost or
   muted spans are found on a fine grid.
5. **Render:** pieces are copied from the original-quality source, verified against the
   reference, and encoded.

## Data and privacy

- Everything runs locally by default; no audio leaves the machine unless a cloud feature is
  configured, and then only through private storage, never public logs or artifacts.
- The repository holds no audio or video: tests generate synthetic material with known ground
  truth (`tools/make_synth.py`).
- Tokens and local paths live in `.env`, which is never committed.

## Development

```sh
lls test           # unit tests + quick end-to-end cases
lls test all       # all 17 synthetic cases
lls lint           # ruff + mypy
```

| Path | Contents |
| --- | --- |
| `src/losslesssync/sync/` | the analysis pipeline |
| `src/losslesssync/audio/`, `src/losslesssync/stretch/` | decoding, rendering, pitch-keeping stretchers |
| `src/losslesssync/app/` | CLI, batch, reports, storages |
| `crates/lls-dsp/` | native kernels in Rust (`lls-dsp`) |
| `crates/lls-ui/` | the window, in Rust + [GPUI](https://gpui.rs) |
| `launcher/` | what `lls` runs: setup, updates, the window, developer commands |
| `deploy/`, `Dockerfile` | running on Modal and in containers |
| `tools/`, `tests/` | synthetic test material, checks, tests |
| `packaging/linux/` | Linux packages (deb, rpm, pacman, AppImage, Flatpak), not published yet |

`lls gui` downloads the window ready to use. On Windows x64, building it yourself needs `lls setup --dev`, which downloads about 600 MB of
Microsoft's C runtime and Windows SDK into `.lls/` and accepts the
[Microsoft Software License Terms](https://go.microsoft.com/fwlink/?LinkId=2086102) for you;
details in [docs/GUIDE.md](docs/GUIDE.md).

Cloud features (folders in a storage, voice separation on another machine) are optional.

## Limitations

- Sources time-stretched with the pitch kept have no phase coherence, so their timing is
  limited to about 1 ms; unstretched sources sync sample-exact.
- In those sources, a dropout's position is approximate; its length is still correct.

## Acknowledgements

[FFmpeg](https://ffmpeg.org), [Rubber Band](https://breakfastquay.com/rubberband/),
[Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch),
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) with the
Mel-Band RoFormer separation model, NumPy, SciPy, [uv](https://github.com/astral-sh/uv),
[GPUI](https://gpui.rs) and [xwin](https://github.com/Jake-Shadle/xwin).

## License

Released under the [MIT License](LICENSE).
