# LosslessSync guide

The full reference behind the [README](../README.md): setup details, every option, the
pipeline step by step, the report and the test suite.

- [Setup details](#setup-details)
- [Servers and clouds](#servers-and-clouds)
- [Command line](#command-line)
- [Graphical interface](#graphical-interface)
- [Batch mode](#batch-mode)
- [Options](#options)
- [How it works](#how-it-works)
- [Output and report](#output-and-report)
- [Testing](#testing)

## Setup details

Nothing to install by hand. `lls` (Linux, macOS) and `lls.cmd` (Windows) at the repo root
download everything into `.lls/` inside the project, with pinned versions and checksums:
uv, Python, the venv (`uv.lock`), a static ffmpeg with `librubberband` and `lls-dsp` (the
native kernels, prebuilt by CI for each version of `crates/lls-dsp/` and downloaded from this
repository's releases; for changed sources, built with `cargo` after `lls setup --dev`). Nothing goes outside the folder, and no system variable or `PATH` is changed, so a
copied or moved folder works as it is (the venvs are rebuilt from the cache on the next
`lls`). Windows x64 and ARM64, Linux x64 and arm64, macOS 12 or later (Apple Silicon and
Intel; its ffmpeg is built by this repository's CI).

- Optional, `lls setup --stems`: a second Python (3.11) with torch for this machine's GPU,
  `audio-separator` and `python-stretch` in `.lls/<platform>/venv-sep`, plus the separation
  model in `.lls/models` (3-5 GB), for `--keep-engine stems`, `--fill me`, `--enhance` and `--verify-deep`. The torch build follows the GPU:
  NVIDIA (CUDA), AMD (ROCm: Linux, or AMD's Windows wheels for Radeon RX 6000/7000/9000 and
  Ryzen AI iGPUs), Intel Arc and Core Ultra iGPUs (XPU), Apple Silicon's GPU (MPS; macOS 14
  or later). Intel Macs cannot separate here (there is no torch for them). Without one of these the
  separation runs on the CPU: 4 to 10 times the length of the audio on 4 cores (Windows
  ARM64 is the slow end). It can also run elsewhere
  ([Servers and clouds](#servers-and-clouds)). Only NVIDIA has been measured.

  With Triton the model's repeated blocks are compiled
  (`torch.compile`): separation chunks run 2.15x faster on an RTX 4060 (2-episode batch
  200 s -> 168-186 s), for ~15 s of compiling the first time and ~5 s after that (cached next
  to the models). Triton comes with `--stems` for NVIDIA on Windows (`triton-windows`) and
  with the torch build itself on Linux (CUDA, ROCm, XPU); AMD's Windows wheels and Intel XPU
  on Windows run the model uncompiled. A batch keeps one helper process for all its
  separations, so the model loads and compiles once (2 real episodes 203/179 s -> 132/112 s).

  `lls-dsp` (built with the `signalsmith` feature) stretches the rest while the GPU is still
  separating the vocals, instead of afterwards (T05E01: 151 s -> 115-139 s; a 2-episode
  batch: 250 s -> 200 s, and it no longer holds the whole residual in memory).
- Optional, `lls setup --dev`: Rust in `.lls/` to rebuild `lls-dsp` (`lls cargo build
  --release --features signalsmith`). The `signalsmith` feature compiles C++, so it needs a
  C++ compiler and libclang: on Windows x64 `--dev` downloads a WinLibs GCC with LLVM into
  `.lls/` too (`LLS_MINGW` points to another one; CI builds the Windows x64 `lls-dsp` with
  the same GCC, whose Signalsmith code runs ~40% faster than MSVC's); on Linux, the system's GCC and
  libclang. On Windows x64 `--dev` also fetches what `lls ui-build` needs: the Microsoft C runtime
  and Windows SDK (about 600 MB, downloaded from Microsoft's servers by xwin into
  `.lls/windows-x64/xwin`) and Rust's MSVC target; running it accepts the
  [Microsoft Software License Terms](https://go.microsoft.com/fwlink/?LinkId=2086102), which setup
  prints; no Visual Studio is needed. xwin creates symbolic links, so Windows may need Developer
  Mode (Settings > System > For developers) or an administrator terminal.
  `LOSSLESSSYNC_DSP=off` forces the Python code (the WSOLA stretch is
  bit-identical, about 6x slower).

**Linux packages**: self-contained `.deb`, `.rpm`, pacman, AppImage and Flatpak (x64 and arm64; pacman x64
only), with their own Python, ffmpeg, `lls-dsp` and window. Not published yet: the `linux-packages` workflow
builds them as run artifacts. They need glibc 2.35 or later (Ubuntu 22.04, Debian 12; not RHEL 9; the Flatpak
brings its own). The command is `losslesssync`; settings, caches, models and `.env` are in
`~/.local/share/losslesssync` (`$XDG_DATA_HOME` or `LLS_HOME` move it; the Flatpak's is under `~/.var/app/`).
`losslesssync setup --stems` adds the voice separation there. Uninstalling leaves that folder.

## Servers and clouds

The command line does all that the window does, so it runs on any Linux, Windows or macOS machine, with no
account and nothing else set up. On a Linux VM (Google Cloud, AWS, your own):

```sh
git clone https://github.com/Trick230/LosslessSync.git && cd LosslessSync
./lls setup                # with an NVIDIA GPU, and to separate voices: ./lls setup --stems
./lls batch --ref-dir refs --src-dir dubs --out-dir synced
```

**Docker**, for whatever runs containers; `/data` is the folder the paths are in:

```sh
docker build -t losslesssync .
docker run --rm -v "$PWD:/data" losslesssync batch --ref-dir refs --src-dir dubs --out-dir synced
docker run --rm -v ~/.config/rclone:/root/.config/rclone losslesssync batch --ref-dir cloud:show/refs ...
docker build -t losslesssync:gpu --build-arg STEMS=1 .       # with the voice separation: run with --gpus all
```

An image is often built where there is no GPU, so it does not look for one: `--build-arg TORCH=`
names the torch build (`cu126` by default; `cu130` for the RTX 20 series and later with driver
580+). Outside Docker, `LLS_TORCH` does the same for `lls setup --stems`.

**Modal**: `deploy/modal_app.py` runs any `lls` command on a Modal GPU, with the files in a volume;
the steps are at its top.

### Files in a storage

Every file and folder of `sync`, `batch`, `tracks` and `review`, and those in the window's boxes,
can be anywhere [rclone](https://rclone.org) reaches (S3, R2, Google Drive, OneDrive, SFTP and many
more), written `REMOTE:path`:

```sh
lls rclone config                                  # add a storage, once; here it was called "cloud"
lls batch --ref-dir cloud:show/refs --src-dir cloud:show/dubs --out-dir cloud:show/synced
lls review cloud:show/synced
```

rclone comes by itself the first time a command names one. Each episode is downloaded, synced,
uploaded and deleted here before the next, so the disk only needs room for one. Listing the audio
tracks and making the clips to listen to read only the parts they need, without downloading the files.
The options, `--only` and the keys are those of any batch, one episode at a time.

**Several machines** can run that same command at once: each takes an episode that no other has, and
the last to end writes the page of them all. For a folder they all see (a network drive, a cloud
volume), add `--shared`. A machine holds an episode through a small file in `.claims`, inside the
output folder; when one dies in the middle, its episode is free again after 30 minutes (at once
for the same machine).

### The GPU on another machine

Only the voice separation needs a GPU, and it can be on a machine of its own. The two only need a
folder in common, `REMOTE:path` or one that both see:

```sh
lls worker cloud:queue                             # the machine with the GPU, after lls setup --stems
lls batch ... --separate-at cloud:queue            # the other one, after lls setup --cloud (no torch)
```

The audio to separate goes to that folder, its voice comes back, and both are deleted from it. Several
workers share the work, and `--idle 10` ends one after 10 minutes without any, for a machine paid by
the hour. A job no worker takes in an hour fails that episode. `LLS_SEPARATE_AT` in the environment, or
in `.env` at the repo root, is the same as the option on a machine set up with `--cloud`.

A cloud that runs one job at a time instead, with its own way of sending files, goes in
`LLS_SEPARATE_CMD` (same places): the command that separates. `{in}` is a 24-bit FLAC, `{out}` the FLAC
of its vocals to write, with the same rate and length, and `{model}` the model's name:

```
LLS_SEPARATE_CMD=modal run deploy/modal_app.py::separate --src {in} --out {out} --model {model}
```

On the other side `src/losslesssync/stretch/separate.py IN_DIR OUT_DIR` does it with the same model and settings.
`lls setup --pc` goes back to separating on this machine.

## Command line

The same on Windows (`lls`, from the folder), Linux and macOS (`./lls`), and all that the window does:

| Command | What it does |
| --- | --- |
| `lls sync` | one episode |
| `lls batch` | a folder ([Batch mode](#batch-mode)) |
| `lls tracks PATH` | the audio tracks of files; of a folder, the pairs, the track each side would use and how many episodes have each kind |
| `lls review DIR` | what to listen to in a batch's output folder, by episode |
| `lls review DIR S01E02 --listen` | a clip of each of its stretches, opened when there is a desktop (`--clips-dir DIR` keeps them) |
| `lls review DIR S01E02 --ok` | listened to: nothing left to review (`all` for every episode) |
| `lls config` | the saved options; `lls config fill=silence jobs=2` changes some, `lls config reset` goes back to the window's defaults |
| `lls cache` | the separated voices on disk; `lls cache clear` deletes them |
| `lls worker DIR` | separates the voices for other machines ([The GPU on another machine](#the-gpu-on-another-machine)) |
| `lls rclone ...` | any rclone command; `lls rclone config` adds a storage ([Files in a storage](#files-in-a-storage)) |

What one episode prints:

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

Abridged output on the synthetic PAL test case: a 25 fps broadcast with an ad break and a cut
scene, found and synced automatically.

**Saved options** are the window's own (`.lls/ui-settings.txt`): `sync` and `batch` start from them and
say so, and an option on the command line wins. Without the file both start the same: the defaults of
the [Options](#options) table. Close the window before changing them here: it saves its own over them.

**In a terminal**, a batch keeps one line with the episode's stage and what is left. `s` skips the
episode at work, `q` stops after it (again: goes on), Ctrl+C stops at once. The same command later does
what is missing: the skipped, the failed and the rest.

## Graphical interface

`lls gui` opens the window (`crates/lls-ui/`, Rust + GPUI), downloading the first time the one CI built for
this version of `crates/lls-ui/`. The window holds no sync logic: it turns
its choices into an `lls sync` or `lls batch` command line with `--progress` and shows the
`@progress FRACTION LABEL` lines it prints, the log, and the report at the end. The window is
black on a near white or white on a near black (as the system asks, or as chosen in Settings),
with one solid button, Sync. The first time, the options that need the voice separated are off
when `lls setup --stems` was not run. A switch at the top picks one episode or a folder. Under it are the
rows of the files: Reference and Dub (a path box you can type or paste into, and Browse...) and
Output (the format, FLAC or WAV, and the path box, empty = next to the dub). Then the options:
Pitch, Restore or Keep; the engine beside it, shown only when the pitch is kept (voice separation
(stems, the default), Signalsmith or WSOLA); the missing parts: the reference's music
and effects (the default), the reference's audio with dialogue, or silence; loudness matching;
and enhancing the dub's sound (`--enhance`).
**Advanced** opens the rest; while it is closed, what is changed there is listed beside it. It has
the frame rate of the reference and of the dub (Automatic, NTSC / film 23.976, 24 or PAL 25 fps;
the window turns the pair into one `--speed` ratio, a starting point refined from the audio, and
with only one of the two set the speed is detected automatically), the bit depth (16, 24 or 32-bit
float, the last for WAV only), the sample rate (the dub's, 44.1, 48 or 96 kHz), the deep check
(enabled only with the stems engine) and, for a folder, the number of episodes at the same time.
Files can be dropped on the window (folders, in folder mode): on the Reference or Dub row they go
there, elsewhere they fill the ones of the two that are still empty, the reference first.
Ctrl+Enter (Cmd+Enter on macOS) is Sync; it never cancels.
Video files work directly: when the reference or the dub has two or more audio tracks, an
Audio track list appears under its path (one episode only); Automatic, the default, names the
track the sync will pick, or choose another (`--ref-track` / `--src-track`). 

**A folder** shows its episodes under the paths, one row each, ticked when ready. A row says what
needs a look: no dub or no reference found, two dubs to choose from, a file that cannot be read, or
another audio track than the rest. Click it to see its two files and their audio tracks, and choose
others; a file that another episode had is traded for this one's. An episode that is done (its track
and its report are in the output folder) is not ticked; tick it to sync it again. The options are
behind one line, the same for every episode, with what is set beside it. There, Reference track and
Dub track name a KIND of track (language, codec, channels, title, with the number of episodes that
have it) and every episode gets its best match; a chosen kind stays chosen until you change it, even
in a folder where no file has exactly that kind. The window passes the list as `--pairs` and the
tracks as `--track-map`; the run itself finds each episode's track.

![The window during a run](images/window-running.png)

During a run the list shows each episode's stage. **Skip this one** ends the episode at work and goes
on with the next, **Stop after this one** ends the run when it is done, Cancel ends it at once. After
it, the list opens on what is to review (see the batch's OK / REVIEW below). **Listen** plays a short
clip of a stretch: the reference's picture with the synced dub (and the reference's audio as a second
track), or, without a picture, the reference in the left ear and the dub in the right. **Mark as OK**
takes the episode off the list, in the reports too, and **Retry failed** runs the failed ones again.
**Back** returns to the files; Results shows the last run again.

The status is at the bottom left, with the progress bar while a run goes; Show log, Open folder
and Open report (once there is one) sit next to Sync at the bottom right, and Sync becomes Cancel
while a run goes.
Cancel stops the whole process tree and removes the run's temporary folder; the last choices are
kept in `.lls/ui-settings.txt`.
The gear button at the top right opens a full-window Settings page (Esc or Back closes
it): the theme (system, light or dark), the voice separation cache (on or off, its
size limit in GB, the space in use and Clear cache, which deletes only the cache's own files and
is disabled while a run goes) and About, which shows the program and its MIT license.

On Linux the window needs the system's libxkbcommon, libxkbcommon-x11 and libxcb, there on nearly
every desktop, and a glibc of 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36).

`lls ui-build` (after `lls setup --dev`) builds it here, for changed sources, and `lls ui-build test`
runs its tests. That needs a C compiler (`cc`) on Linux, Xcode on macOS and Visual Studio's build tools on Windows ARM64.

## Batch mode

```
lls batch --ref-dir season5 --out-dir synced -j 2
```

Pairs reference and source files by episode code in the name (`S05E01`, `T05E01`,
`5x01`). When both are in the same folder, the language word in the name (`EN` / `PT`)
tells them apart; otherwise use `--src-dir`, or `--ref-glob` / `--src-glob`. Each episode
gets `<source>_synced.flac`, a JSON and an HTML report and a log in the output folder,
plus `batch_summary.json` and `index.html` (all episodes, linking their pages) for the run. Episodes already done are skipped (`--overwrite` redoes
them) and a failing episode does not stop the rest. Each episode ends as `OK` or `REVIEW`, with the
times to listen to (see [Output and report](#output-and-report)). `--dry-run` shows the pairing only, and
`--only S01E03,S01E05-E08` does only those. `-j 2` runs
two episodes at once (about 0.9 GB RAM each); the sync options above apply to every
episode. With `--keep-engine stems` and one job, the next episode's vocals separation
starts on the GPU as soon as the current episode's is done, so it runs while the current
one finishes on the CPU.

`--list-tracks` only lists the audio tracks of every pair, and for each kind of track the
track each episode would use (one TAB line per record; the window's source) and writes
nothing. `--pairs FILE` takes JSON
`[{"key": NAME, "ref": PATH, "src": PATH, "redo": BOOL}]`, the episodes to sync instead of the
folders' (`redo` syncs again one that is done), and `--stop-file FILE` starts no other episode once
that file exists. `lls accept REPORT.json` marks an episode as listened to, so that it is `OK` from
then on, and `lls clip --ref REF --dub SYNCED --start S --end S -o NAME` makes a clip to judge a
stretch by. `--track-map FILE` takes JSON
`{"ref": {"kind": KIND|null, "files": {PATH: {"aidx": N, "kind": KIND}}}, "src": ...}` with
`KIND` = `[language, codec, channels, title]`: `kind` is the kind of track chosen for the
folder, `files` only the hand picks. Each episode that runs is probed and gets, in this order,
its hand pick (the track at `aidx` while it still is that kind, else the best match of that
kind, with a warning), the best match of the folder's kind (a warning when no track is exactly
that kind), or `--ref-track` / `--src-track` / the automatic pick. An episode whose file cannot
be probed fails alone, never falling back to automatic; an invalid map stops the run before any
episode starts. An episode skipped because its output exists is never redone alone: when it
was made with another track than the one asked for (with a map, the one it would pick, if its
file can be probed), a warning says so (`--overwrite` redoes it). Going back to Automatic asks
for nothing, so it does not redo finished episodes either.

## Options

| Option | Default | Description |
| --- | --- | --- |
| `--ref` | required | Reference file (Blu-ray mkv/m2ts, or audio) |
| `--src` | required | File with the audio to sync (TV recording) |
| `-o`, `--output` | | Output audio: `.flac`, `.wav`, `.ac3`, `.eac3`, `.m4a`, `.mka` |
| `--ref-track` | auto | Reference audio track: its number (`a:N`, see `lls tracks`), or words that its language, codec, channels or title hold (`"eng 5.1"`), in a batch looked up in each episode |
| `--ref-lang` | `eng,jpn` | Preferred reference languages |
| `--src-track` | auto | Source audio track, the same way |
| `--speed` | `auto` | `auto`, `pal`, `1`, or a ratio such as `1001/960`: a starting point refined from the audio; detection takes over when the audio does not follow it |
| `--pitch` | `auto` | `auto`, `resample`, `tempo` or `keep` (cut on the resampled source, render it time-stretched so the original PAL pitch is kept on the film timing) |
| `--keep-engine` | `stems` after `lls setup --stems`, else `signalsmith` | stretcher when the pitch is kept (`auto`: `signalsmith` when lls-dsp has it, else `wsola`): `signalsmith` (Signalsmith Stretch on the whole mix, through lls-dsp; the least added roughness in `tools/ground_truth.py`), `wsola` (built in; no phase-vocoder smearing, timing error bounded by `--wsola-max-ms`), or `stems`: the vocals are separated (RoFormer, GPU) and stretched with WSOLA, the rest with Signalsmith Stretch, then summed; the two always add back to the source. `stems` also applies to parts at another speed, to `--pitch auto` on a source whose pitch was already corrected and to `--fill ref` when the reference's pitch has to be shifted; there, if the separation fails, the whole mix goes through Signalsmith |
| `--ext-python` | `$LOSSLESSSYNC_EXT_PYTHON`, else `.lls/<platform>/venv-sep`, else this Python | Python with `audio-separator` and `python-stretch`, for `stems` |
| `--sep-model` | `melband_roformer_inst_v1e_plus.ckpt` | Separation model for `stems`: one that returns the vocals, or the music and effects |
| `--vocal-engine` | `wsola` | `stems`: stretcher for the vocals, `wsola` or `psola` (`lls-dsp psola`: repeats or drops whole pitch periods; lower latency, but a worse p95 sync error on the test episode) |
| `--hpss` | off | `stems`: split the rest into tonal parts (Signalsmith) and attacks (short-frame WSOLA, keeps them sharp); needs `lls-dsp` built with `signalsmith`. With `--vocal-engine psola`: p95 1.20 vs 1.30 ms, but a 2-episode batch takes ~10 s longer |
| `--rest-block-ms`, `--rest-interval-ms` | `120`, `30` | `stems`: Signalsmith block and hop for the rest |
| `--sep-model-dir` | `.lls/models` | Where separation models are stored (downloaded on first use) |
| `--stem-cache` | `10` | `stems`: size limit in GB of the separated vocal stems (every separation made on this machine: `--keep-engine stems`, `--enhance`, `--verify-deep`, `--fill me`) kept as 24-bit FLAC in `.lls/stem-cache`, so repeating an episode with other options skips the GPU; the least recently used are deleted above it. `0` turns it off but leaves the files until the folder is deleted. A set of episodes bigger than the limit gets no hits; not used with a cloud environment |
| `--wsola-tol-ms` | `5` | WSOLA search tolerance: events stay within this of their exact place |
| `--wsola-max-ms` | `10` | WSOLA widens its search up to this only for a clearly better splice (fewer artefacts; set it equal to `--wsola-tol-ms` for a hard bound) |
| `--no-match-loudness` | off | Keep the source's level. By default one constant gain gives the synced track the reference's integrated loudness (EBU R128, measured over the synced parts only); no compression or limiting, and capped so the peaks stay below -0.1 dBFS (-1 dBFS for lossy codecs) |
| `--verify-deep` | off | `stems`: also separate the reference's vocals, so the check after rendering can measure windows where both dialogues hide the shared sound (S01E01: 184 instead of 171 of 251 windows); about a minute more on the GPU, nothing extra with `--enhance` on a mono or stereo source |
| `--enhance` | off | Bring a TV dub's sound closer to the reference's: an EQ against the TV chain, the highs it cut, and its compression undone on the music and effects; the voices keep their timbre. Separates both tracks (about a minute of GPU per episode), each part shrinking to nothing where the reference does not support it |
| `--separate-at` | | Separate the voices on another machine ([The GPU on another machine](#the-gpu-on-another-machine)) |
| `--fill` | `me` after `lls setup --stems`, else `silence` | What fills gaps: `silence`, `ref` (the reference), or `me` (the reference with its vocals separated out around the gaps; needs the separation model, falls back to silence). When the dub keeps its own pitch the fill is shifted to it, except at the start or the end past a pause, where nothing of the dub is near: there it keeps the reference's own. The fill cross-fades under the pieces' edge fades |
| `--fade-ms` | `300` | Fade at the edges of gaps |
| `--fade-opening` | off | Also fade into the opening titles |
| `--bit-depth` | `24` | `16`, `24` or `32f` for FLAC and WAV (16 gets triangular dither; `32f`, float, is WAV only and refused for FLAC) |
| `--sample-rate` | the dub's | Resample the output to this rate in Hz, for example `48000` |
| `--codec` | from extension | Override the output codec |
| `--bitrate` | | Bitrate for lossy codecs, for example `448k` |
| `--language` | `por` | Language tag of the output track |
| `--mux` | | Also write an MKV: the reference file plus the synced track |
| `--report` | | Write a report: JSON, or an HTML page if the name ends in `.html` |
| `--analyze-only` | off | Only print the edit list |
| `--keep-temp` | off | Keep intermediate files |
| `--tmp` | next to output | Directory for temporary files |

## How it works

1. **Decode.** Both tracks are decoded to mono 16 kHz for analysis. The original audio is
   only used for the final render.
2. **Speed.** Candidate frame-rate ratios are scored (or the chosen `--speed` is tried first,
   and dropped when the audio does not follow it), and the result is refined from the anchors,
   snapping to a standard ratio when it is that close. The source is then speed-corrected, either by resampling or by time-stretching.
3. **Anchors.** Short chunks of the source are matched over the whole reference. Confident
   matches are grouped into segments of constant offset.
4. **Fine offsets.** Each segment's offset is refined with GCC-PHAT. Time-stretched sources
   have no phase coherence, so they use onset flux at 1 ms resolution instead.
5. **Dropouts.** The offset is tracked on a fine grid between segments. Small forward jumps
   (lost audio) become cuts of their own, and offsets that step back are rejected as false
   matches. Spans where the source is digital silence but the reference is not are reported
   as muted.
6. **Cut points.** Cuts between segments are placed where the similarity to the reference
   changes. Where the source runs on across a cut, the edit is located in the source itself.
   Around a cut inside speech alone nothing is shared: when both files have a picture, it shows where the cut is.
   Where voices hide what the two tracks share but the source beside a hole is as long as the
   hole, the source plays on. Its unused opening or ending is taken too when it lines up;
   so are the last seconds (up to 8) of a recording that stops when the reference does (within 5 s),
   but for the start of a phrase it cuts off.
   The track is silent after such a recording, without the scrap of the reference that is left.
7. **Songs with other voices.** A title or credits song sung again over the same backing has
   no short chunk in common, so holes of 40 s or more are matched as one piece, by the onsets
   of the backing. A match runs on to the quiet both tracks share, so the song keeps its end.
   Another song, or one whose bar is in doubt, stays a gap.
8. **Parts at another speed.** Holes of 4 s or more left in the reference are searched again
   at relative speeds from x0.75 to x1.34 against the source the neighbours leave unused;
   a match gets its own speed (refined with GCC-PHAT) and its own sped-up copy of the source.
9. **Render.** Pieces are copied from the speed-corrected source at their offsets, with fades
   at gaps. The result is then measured against the reference and encoded. A
   source whose pitch was already corrected is analysed on Rubber Band's stretch and rendered
   from Signalsmith's. With the `stems` engine every stretch, here and in step 8, is WSOLA for
   the voices and Signalsmith for the rest. Rubber Band's own render is only the fallback when
   `lls-dsp` is missing or fails. With Signalsmith the time-stretch starts in the background as soon as
   the speed is final, so it runs while the cut points are placed.

## Output and report

The log lists:

- the detected speed and pitch mode
- every segment (reference range, source range, offset, method)
- every gap
- every signal dropout
- the opening titles
- a final timing check against the reference
- the stretches to listen to, with their times

What it asks you to listen to, which also makes a batch episode `REVIEW`:

- **out of place**: more than 45 ms off, the least anybody hears, where at least two measurements
  agree. A window the timing check cannot measure is searched again up to 10 s away, and 4 s
  windows every second look for shorter faults (not on a dub stretched in time)
- **no dub**: a hole of 5 s or more in the middle of a sound of the dub, or any gap of 5 s or more
  when less than 95% of the reference is covered
- **cut**: a shorter hole, or a jump, of 0.25 s or more in the middle of a sound of the dub (a voice, a
  sung note): the recording has the same sound on both sides of the cut
- **missing** and **foreign sound** of 0.25 s or more, or shorter ones that add up to 0.5 s: the
  finished track compared with the dub itself, every 10 ms. Another sound of the same loudness may
  not show. The fades at the edges of a segment and the parts played at another speed are not compared
- dropouts of 100 ms or more (and shorter ones when those add up to 0.5 s), a p95 error above 45 ms, or
  no window measured at all

Four or more of a kind share one line; `lls review` lists and plays each of them.

The rest of what the checks say is one grey line per episode, with nothing to do about it:

- **not checked**: 30 s or more with no shared sound to check by (60 s when the same segment is in
  place before and after it), the end of a song that runs on for 3 s or more with nothing to
  measure it by, or a hole of 15 s or more closed with the dub's own sound (3 s or more when the dub
  is not in step on both sides of it). A song with another voice is checked by its rhythm, which
  does not show less than about 100 ms
- **one measurement alone** says it is out of place: mostly chance
- **start or end unlike the reference**: a cut under 10 s at the end, or at the start where the
  recording has nothing before it
- **too short** or **too little to hear**: what is under the limits above, and 15 to 45 ms out of place

`OK` means nothing suspicious was found, not proof. With stretches of eight TV recordings
displaced on purpose by 60 ms to 2 s, it listed 74% of those that lasted 30 s, 41% of 12 s and
15% of 6 s (288 of each); the others were mostly where the dialogue hides the shared sound.

`--report` writes the same information as JSON (segments, gaps, `dropouts`,
`opening_segment` and the per-window timing check). A name ending in `.html` writes a
self-contained page instead: what to review (the list above), a timeline of segments, cuts, gaps and dropouts, a plot of the timing error per
window (deviations too small to hear show only there), and the tables.

## Testing

`tools/make_synth.py` builds synthetic material with known ground truth. `tools/check.py`
compares a result against it. The variants are `pal`, `tempo` and `none`; `--dropouts` adds
a series of lost and muted dropouts, and `--ad`, `--recap`, `--intro`, `--credits` and
`--channels` add an ad break, a recap, a different intro, sped-up credits and other TV
layouts. `tools/run_synth.py` runs all seventeen cases end to end and prints PASS/FAIL per
case; `tests/synth/` runs the same cases as unit tests, after the fast unit tests of the building
blocks (`tests/unit/`, a file per theme). `lls lint` runs ruff and mypy (pinned versions, fetched by uv
into `.lls/`; settings in `pyproject.toml`); CI runs both.

```
lls test                      # unit tests + quick cases: pal, tempo, drop_pal
lls test all                  # all seventeen
lls test pal,drop_pal         # these
lls lint                      # ruff + mypy
lls py tools/run_synth.py [test_out] [--cases pal,drop_pal]
```

One case by hand:

```
lls py tools/make_synth.py test_out/pal --variant pal
lls sync --ref test_out/pal/ref.mka --src test_out/pal/tv.ts -o test_out/pal/out.flac --report test_out/pal/report.json
lls py tools/check.py test_out/pal
```

`tools/stretch_quality.py SOURCE [engine ...]` scores the artefacts of the pitch-keeping
stretchers (`wsola[:tol[:frame_ms[:key=value...]]]`, `rubberband`, `signalsmith`, `atempo`): four
excerpts are stretched and stretched back, and the round trip is compared with the
original on a log-mel spectrogram, forgiving +-10 ms of displacement. Lower is better.

`tools/ground_truth.py SOURCE [--engines ...] [--broadcast E1,E2,...] [--vocals VOC]` scores
them against a real ground truth instead: excerpts of a film-timing recording are sped up
to PAL with the pitch corrected, as a broadcaster would (by several engines), each tested
engine slows them back down keeping the pitch, and the result is compared with the
original itself. Besides the log-mel scores it measures tonal smearing (8192-point
spectrum) and added roughness (30-150 Hz amplitude modulation per band); each engine's
score on its own broadcast is left out of the summary. With `--vocals` (the separated
vocals of SOURCE) it also scores the `stems` render.
