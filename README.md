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
  <br><sub>The window with a folder of episodes; the command line does the same.</sub>
</p>

## Highlights

- **Sub-millisecond typical error.** Each segment is aligned with GCC-PHAT and the result is measured
  against the reference before it is written.
- **Hands-off.** Speed (PAL 25 vs 23.976 fps and other ratios), ad breaks, cut scenes, sped-up
  credits and signal dropouts are detected automatically.
- **Lossless.** Keeps the source's channels and sample rate; FLAC 24-bit by default, or mux
  straight into an MKV.
- **Original pitch, if you want it.** Can keep the broadcaster's pitch on the new timing; with the
  optional voice separation, voices and music are each stretched by the method that suits them.
- **Closer to the reference's sound.** Gaps can be filled with its music and effects, and `--enhance`
  gives back highs and dynamics that the TV broadcast took away.
- **Whole seasons.** Batch mode pairs episodes by name, writes an HTML report per episode and says
  which stretches are worth a listen.
- **Self-contained.** One command sets everything up inside the project folder. Files can also be in
  any storage rclone reaches, and the GPU on another machine.

## Accuracy

| Material | Timing error against the reference |
| --- | --- |
| Synthetic PAL case with ad break and edits (CI) | median 0.03 ms, max 0.03 ms |
| Real TV episode A, resampled | median 0.01 ms, max 0.09 ms |
| Real TV episode B, resampled | median 0.08 ms, p95 3.8 ms |
| Synthetic PAL case, original pitch kept (Signalsmith) | median 0.58 ms, p95 1.15 ms |
| Real TV episode B, original pitch kept (separated voices) | median 0.54 ms, p95 3.3 ms |

Measured by the check after each render, where the two versions share sound (real dubs also wander by a few
ms against their reference). CI runs 17 synthetic cases and a real-episode regression check.

| Episode B, 22 min (Core i7-13700F, RTX 4060) | Wall time |
| --- | --- |
| Resampled (`--pitch resample`) | 31-34 s |
| Original pitch kept (`--keep-engine signalsmith`) | 42 s |
| Original pitch kept, voices separated on the GPU | 69-84 s |
| The same with `--enhance` and `--verify-deep` | 110-123 s |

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

Optional: `./lls setup --stems` adds the voice separation (3-5 GB), for a GPU from NVIDIA, AMD, Intel or Apple; only
NVIDIA has been measured.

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
```

| Option | Default | Description |
| --- | --- | --- |
| `--speed` | `auto` | `auto`, `pal`, `1`, or a ratio such as `1001/960`, refined from the audio |
| `--pitch` | `auto` | `auto`, `resample`, `tempo`, or `keep` (original pitch on the new timing) |
| `--keep-engine` | `stems` with `--stems` set up, else `signalsmith` | stretcher for `keep`: `stems` (voices with WSOLA, the rest with Signalsmith), `signalsmith` or `wsola` |
| `--fill` | `me` with `--stems` set up, else `silence` | gaps: `silence`, `ref`, or `me` (the reference without its vocals) |
| `--enhance` | off | bring the dub's sound closer to the reference's (needs `--stems` set up) |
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

- Everything runs locally by default; no audio leaves the machine unless you give it a storage or
  another machine to separate the voices on.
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
| `src/losslesssync/` | the analysis (`sync/`), decoding and stretching (`audio/`, `stretch/`), command line (`app/`) |
| `crates/lls-dsp/`, `crates/lls-ui/` | native kernels and the window, in Rust |
| `launcher/` | what `lls` runs: setup, updates, the window |
| `tools/`, `tests/` | synthetic test material, checks, tests |
| `deploy/`, `Dockerfile`, `packaging/linux/` | Modal, containers and Linux packages (not published yet) |

Building the kernels or the window yourself: [Setup details](docs/GUIDE.md#setup-details).

## Limitations

- Sources time-stretched with the pitch kept have no phase coherence, so their timing is
  limited to about 1 ms; unstretched sources sync sample-exact.
- In those sources, a dropout's position is approximate; its length is still correct.

## Acknowledgements

[FFmpeg](https://ffmpeg.org), [Rubber Band](https://breakfastquay.com/rubberband/) (analysis and fallback),
[Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch),
[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) with the
Mel-Band RoFormer separation model, NumPy, SciPy, [uv](https://github.com/astral-sh/uv),
[GPUI](https://gpui.rs) and [xwin](https://github.com/Jake-Shadle/xwin).

The voices are stretched by this project's own implementation of WSOLA, the method of
W. Verhelst and M. Roelands, [*An overlap-add technique based on waveform similarity (WSOLA)
for high quality time-scale modification of speech*](https://doi.org/10.1109/ICASSP.1993.319366)
(ICASSP 1993).

## License

Released under the [MIT License](LICENSE).
