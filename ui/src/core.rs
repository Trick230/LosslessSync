// The window's state and rules without any GUI: the options, their settings file, the `lls`
// command line they make and the path helpers.
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::i18n::{self, LANGUAGES};

pub const PITCH: [&str; 2] = ["keep", "resample"];
// engines by name (no silent fallback), so the window says what runs; index 0 is the default
pub const ENGINE: [&str; 4] = ["stems", "signalsmith", "wsola", "rubberband"];
/// Frame rates of the speed choices as exact fractions; index 0 is 23.976 (the window's 0 is Automatic).
pub const RATES: [(u64, u64); 3] = [(24000, 1001), (24, 1), (25, 1)];
pub const BIT_DEPTH: [&str; 3] = ["16", "24", "32f"];
/// Hz of the sample rate choices; index 0 keeps the dub's.
pub const SAMPLE_RATE: [u32; 4] = [0, 44100, 48000, 96000];
// the default first; saved as `missing` (the older `fill` key had silence, ref, me)
pub const FILL: [&str; 3] = ["me", "ref", "silence"];
pub const FORMAT: [&str; 2] = ["flac", "wav"];

/// Everything the window saves; the choices are indices into the tables above.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub language: i32, // index into LANGUAGES
    pub mode: i32,     // 0: one episode, 1: a folder (batch)
    pub ref_file: String,
    pub src_file: String,
    pub out_file: String, // empty: next to the dub
    pub ref_track: Option<u32>, // audio track of the reference file, None: automatic
    pub src_track: Option<u32>, // audio track of the dub file, None: automatic
    pub ref_dir: String,
    pub src_dir: String,
    pub out_dir: String,
    pub jobs: i32,
    pub pitch: i32,
    pub engine: i32,
    pub ref_speed: i32,
    pub dub_speed: i32,
    pub fill: i32,
    pub format: i32,
    pub bit_depth: i32,
    pub sample_rate: i32,
    pub loudness: bool,
    pub verify_deep: bool,
    pub enhance: bool,
    pub stem_cache: bool,
    pub stem_cache_gb: i32,
    pub theme: i32, // 0 system, 1 light, 2 dark
}

impl Default for Options {
    fn default() -> Self {
        Options {
            language: 0,
            mode: 0,
            ref_file: String::new(),
            src_file: String::new(),
            out_file: String::new(),
            ref_track: None,
            src_track: None,
            ref_dir: String::new(),
            src_dir: String::new(),
            out_dir: String::new(),
            jobs: 1,
            pitch: 1,
            engine: 0,
            ref_speed: 0,
            dub_speed: 0,
            fill: 0,
            format: 0,
            bit_depth: 1,
            sample_rate: 0,
            loudness: true,
            verify_deep: false,
            enhance: false,
            stem_cache: true,
            stem_cache_gb: 10,
            theme: 0,
        }
    }
}

impl Options {
    /// The options a settings file holds, older versions migrated; what is missing or invalid
    /// keeps its default.
    pub fn from_map(s: &HashMap<String, String>) -> Options {
        let mut o = Options::default();
        let int = |k: &str, max: i32| s.get(k).and_then(|v| v.parse::<i32>().ok()).filter(|v| (0..max).contains(v));
        let boolean = |k: &str| s.get(k).map(|v| v == "true");
        let text = |k: &str| s.get(k).cloned();
        let version = s.get("settings").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0);
        o.language = s.get("language").and_then(|v| LANGUAGES.iter().position(|(c, _)| c == v)).unwrap_or(0) as i32;
        if let Some(v) = int("mode", 2) { o.mode = v }
        if let Some(v) = text("ref-file") { o.ref_file = v }
        if let Some(v) = text("src-file") { o.src_file = v }
        if let Some(v) = text("out-file") { o.out_file = v }
        let track = |k: &str| s.get(k).and_then(|v| v.parse::<u32>().ok());
        o.ref_track = track("ref-track");
        o.src_track = track("src-track");
        if let Some(v) = text("ref-dir") { o.ref_dir = v }
        if let Some(v) = text("src-dir") { o.src_dir = v }
        if let Some(v) = text("out-dir") { o.out_dir = v }
        if let Some(v) = int("jobs", 9).filter(|v| *v >= 1) { o.jobs = v }
        // before `settings=3`: more formats, a speed list, an automatic pitch and an MKV switch
        if version < 3 {
            let old = |k: &str| s.get(k).and_then(|v| v.parse::<i32>().ok());
            if let Some(f) = old("format") {
                o.format = if f >= 2 { 0 } else { f.max(0) };
                if f >= 2 && !o.out_file.trim().is_empty() {
                    o.out_file = Path::new(&o.out_file).with_extension(o.ext()).to_string_lossy().into_owned();
                }
            }
            if let Some(p) = old("pitch") {
                o.pitch = i32::from(p != 1);
            }
            // old speeds: auto, pal, pal24, ntsc, 1 -> (reference, dub); 1 is the first rate, 2 the second...
            let (r, d) = match old("speed") {
                Some(1) => (1, 3),
                Some(2) => (2, 3),
                Some(3) => (3, 1),
                Some(4) => (3, 3),
                _ => (0, 0),
            };
            if old("speed").is_some() {
                o.ref_speed = r;
                o.dub_speed = d;
            }
        } else {
            if let Some(v) = int("pitch", PITCH.len() as i32) { o.pitch = v }
            if let Some(v) = int("format", FORMAT.len() as i32) { o.format = v }
        }
        if let Some(v) = int("engine", ENGINE.len() as i32) {
            // before `settings=4` the list was signalsmith, stems, ...: both now start on stems
            o.engine = if version < 4 { [0, 0, 2, 3][v as usize] } else { v };
        }
        if let Some(v) = int("ref-speed", RATES.len() as i32 + 1) { o.ref_speed = v }
        if let Some(v) = int("dub-speed", RATES.len() as i32 + 1) { o.dub_speed = v }
        if let Some(v) = int("missing", FILL.len() as i32) {
            o.fill = v;
        } else if let Some(v) = int("fill", FILL.len() as i32) {
            o.fill = [2, 1, 0][v as usize];
        }
        if let Some(v) = int("bit-depth", BIT_DEPTH.len() as i32) { o.bit_depth = v }
        if let Some(v) = int("sample-rate", SAMPLE_RATE.len() as i32) { o.sample_rate = v }
        if let Some(v) = boolean("loudness") { o.loudness = v }
        if let Some(v) = boolean("verify-deep") { o.verify_deep = v }
        if let Some(v) = boolean("enhance") { o.enhance = v }
        if let Some(v) = boolean("stem-cache") { o.stem_cache = v }
        if let Some(v) = int("stem-cache-gb", 1001).filter(|v| *v >= 1) { o.stem_cache_gb = v }
        if let Some(v) = int("theme", 3) { o.theme = v }
        // settings from before `settings=2` stored the default output path (of a dub that may be
        // gone since); empty now means "next to the dub": clear a "_synced" one, once
        if !s.contains_key("settings") {
            let stem = Path::new(o.out_file.trim()).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
            if stem.ends_with("_synced") {
                o.out_file.clear();
            }
        }
        o
    }

    /// Combinations the window cannot produce: 32-bit float is WAV only, so FLAC has no bit
    /// depth 2 (a saved file may say otherwise).
    pub fn clamp(&mut self) {
        if self.format == 0 && self.bit_depth > 1 {
            self.bit_depth = 1;
        }
    }

    /// The settings file's lines, in file order.
    fn to_text(&self) -> String {
        let s = [
            ("language", i18n::code(self.language).to_string()),
            ("mode", self.mode.to_string()),
            ("ref-file", self.ref_file.clone()),
            ("src-file", self.src_file.clone()),
            ("out-file", self.out_file.clone()),
            ("ref-track", self.ref_track.map_or("auto".to_string(), |v| v.to_string())),
            ("src-track", self.src_track.map_or("auto".to_string(), |v| v.to_string())),
            ("ref-dir", self.ref_dir.clone()),
            ("src-dir", self.src_dir.clone()),
            ("out-dir", self.out_dir.clone()),
            ("jobs", self.jobs.to_string()),
            ("pitch", self.pitch.to_string()),
            ("engine", self.engine.to_string()),
            ("ref-speed", self.ref_speed.to_string()),
            ("dub-speed", self.dub_speed.to_string()),
            ("missing", self.fill.to_string()),
            ("format", self.format.to_string()),
            ("bit-depth", self.bit_depth.to_string()),
            ("sample-rate", self.sample_rate.to_string()),
            ("loudness", self.loudness.to_string()),
            ("verify-deep", self.verify_deep.to_string()),
            ("enhance", self.enhance.to_string()),
            ("stem-cache", self.stem_cache.to_string()),
            ("stem-cache-gb", self.stem_cache_gb.to_string()),
            ("theme", self.theme.to_string()),
            ("settings", "4".to_string()),
        ];
        s.iter().map(|(k, v)| format!("{k}={}\n", v.replace('\n', " "))).collect()
    }

    /// The output's extension, from the format choice.
    pub fn ext(&self) -> &'static str {
        pick(&FORMAT, self.format)
    }
}

/// The settings file. One that exists but cannot be read is never written over: it may hold
/// settings a later run could read.
pub struct SettingsFile {
    path: PathBuf,
    writable: bool,
}

impl SettingsFile {
    /// Reads the file at `path`; none yet is fine (defaults). The options come back clamped.
    pub fn load(path: PathBuf) -> (SettingsFile, Options) {
        // a symlinked file is written through, not replaced by a plain one
        let path = std::fs::canonicalize(&path).unwrap_or(path);
        let (text, writable) = match std::fs::read_to_string(&path) {
            Ok(t) => (t, true),
            Err(e) if e.kind() == io::ErrorKind::NotFound => (String::new(), true),
            Err(e) => {
                eprintln!("settings: cannot read {}: {e}", path.display());
                (String::new(), false)
            }
        };
        let map: HashMap<String, String> = text
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
            .collect();
        let mut o = Options::from_map(&map);
        o.clamp();
        (SettingsFile { path, writable }, o)
    }

    /// Writes the options through a temporary file and a rename, so a crash leaves the old
    /// file whole. Ok(false): not written, the file could not be read at load.
    pub fn save(&self, o: &Options) -> io::Result<bool> {
        if !self.writable {
            return Ok(false);
        }
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let mut tmp = self.path.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        std::fs::write(&tmp, o.to_text()).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        std::fs::rename(&tmp, &self.path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })?;
        Ok(true)
    }
}

/// The repo: LLS_ROOT, else the first folder above this executable (or the current one) that
/// holds tools/lls.py.
pub fn repo_root() -> PathBuf {
    if let Some(r) = std::env::var("LLS_ROOT").ok().filter(|r| !r.is_empty()) {
        return PathBuf::from(r);
    }
    let mut starts = vec![];
    if let Ok(exe) = std::env::current_exe() {
        starts.push(exe);
    }
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    for s in starts {
        for dir in s.ancestors() {
            if dir.join("tools").join("lls.py").is_file() {
                return dir.to_path_buf();
            }
        }
    }
    std::env::current_dir().unwrap_or_default()
}

pub fn platform() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "aarch64") => "windows-arm64",
        ("windows", _) => "windows-x64",
        (_, "aarch64") => "linux-arm64",
        _ => "linux-x64",
    }
}

pub fn local(root: &Path) -> PathBuf {
    root.join(".lls").join(platform())
}

pub fn stems_ready(root: &Path) -> bool {
    let sep = local(root).join("venv-sep");
    sep.join("Scripts").join("python.exe").is_file() || sep.join("bin").join("python").is_file()
}

/// .lls/ui-settings.txt; LLS_UI_SETTINGS names another file (automated checks).
pub fn settings_path(root: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("LLS_UI_SETTINGS") {
        return PathBuf::from(p);
    }
    root.join(".lls").join("ui-settings.txt")
}

/// The stem cache folder (see losslesssync/stretch/stems.py).
pub fn cache_dir(root: &Path) -> PathBuf {
    root.join(".lls").join("stem-cache")
}

/// `<64 lowercase hex>.flac`: what the stem cache stores (losslesssync/stretch/stem_cache.py).
pub fn is_cache_file(name: &str) -> bool {
    name.strip_suffix(".flac")
        .is_some_and(|k| k.len() == 64 && k.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

pub fn abs(p: &str) -> String {
    std::path::absolute(p.trim()).map(|a| a.to_string_lossy().into_owned()).unwrap_or_else(|_| p.trim().to_string())
}

fn pick(table: &[&'static str], i: i32) -> &'static str {
    table[i.clamp(0, table.len() as i32 - 1) as usize]
}

/// A pasted "Copy as path" value without its quotes; anything else unchanged.
pub fn clean_path(p: &str) -> &str {
    let t = p.trim();
    if t.chars().count() >= 2 && t.starts_with('"') && t.ends_with('"') {
        t[1..t.len() - 1].trim()
    } else {
        p
    }
}

/// `name_synced.EXT` next to the source.
pub fn default_output(src: &str, ext: &str) -> String {
    let p = Path::new(src);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    p.with_file_name(format!("{stem}_synced.{ext}")).to_string_lossy().into_owned()
}

/// `..` and `.` folded away without touching the disk.
pub fn lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::ParentDir => {
                if !out.pop() {
                    out.push(c);
                }
            }
            std::path::Component::CurDir => {}
            _ => out.push(c),
        }
    }
    out
}

/// A path as the disk spells it: canonical when it exists, else its parent canonical plus the
/// file name, else folded lexically.
pub fn resolved(p: &str) -> PathBuf {
    let path = Path::new(p);
    if let Ok(c) = std::fs::canonicalize(path) {
        return c;
    }
    let l = lexical(path);
    if let (Some(parent), Some(name)) = (l.parent(), l.file_name()) {
        if let Ok(c) = std::fs::canonicalize(parent) {
            return c.join(name);
        }
    }
    l
}

/// Two paths name the same file (on Windows without regard to case or slash direction).
pub fn same_path(a: &str, b: &str) -> bool {
    let (a, b) = (resolved(a).to_string_lossy().into_owned(), resolved(b).to_string_lossy().into_owned());
    if cfg!(windows) {
        a.replace('/', "\\").to_lowercase() == b.replace('/', "\\").to_lowercase()
    } else {
        a == b
    }
}

/// What a one-episode run writes, from the absolute reference, dub and output: the output and
/// the report. Neither may be the reference or the dub (Err: the state that says so).
pub fn plan_outputs(r: &str, s: &str, o: &str) -> Result<(String, PathBuf), &'static str> {
    let input = |p: &str| same_path(p, r) || same_path(p, s);
    if input(o) {
        return Err("same-file");
    }
    let report = format!("{}.html", Path::new(o).with_extension("").display());
    if input(&report) || same_path(&report, o) {
        return Err("same-file");
    }
    Ok((o.to_string(), PathBuf::from(report)))
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `--speed` from the reference's and the dub's frame rate (0: Automatic, then 1..=3 index
/// RATES): auto, 1 when equal, else the exact reduced fraction dub / reference.
pub fn speed_arg(r: i32, d: i32) -> String {
    if r <= 0 || d <= 0 {
        return "auto".into();
    }
    if r == d {
        return "1".into();
    }
    let (rn, rd) = RATES[(r as usize - 1).min(RATES.len() - 1)];
    let (dn, dd) = RATES[(d as usize - 1).min(RATES.len() - 1)];
    let (n, m) = (dn * rd, dd * rn);
    let g = gcd(n, m);
    format!("{}/{}", n / g, m / g)
}

/// The lls arguments for the options, the report it will write and the output folder;
/// Err: the state that says what is missing.
pub fn build_args(o: &Options) -> Result<(Vec<String>, PathBuf, PathBuf), &'static str> {
    let mut a: Vec<String> = vec![];
    let (report, out_dir);
    let flac;
    if o.mode == 0 {
        let (r, s) = (&o.ref_file, &o.src_file);
        if r.trim().is_empty() || s.trim().is_empty() {
            return Err("need-files");
        }
        let (r, s) = (abs(r), abs(s));
        let out = if o.out_file.trim().is_empty() { default_output(&s, o.ext()) } else { abs(&o.out_file) };
        let (out, rep) = plan_outputs(&r, &s, &out)?;
        report = rep;
        out_dir = Path::new(&out).parent().map(Path::to_path_buf).unwrap_or_default();
        flac = Path::new(&out).extension().is_some_and(|e| e.eq_ignore_ascii_case("flac") || e.eq_ignore_ascii_case("mka"));
        a.extend(["sync".into(), "--ref".into(), r, "--src".into(), s, "-o".into(), out]);
        a.extend(["--report".into(), report.to_string_lossy().into_owned()]);
        if let Some(t) = o.ref_track {
            a.extend(["--ref-track".into(), t.to_string()]);
        }
        if let Some(t) = o.src_track {
            a.extend(["--src-track".into(), t.to_string()]);
        }
    } else {
        let (r, s, out) = (&o.ref_dir, &o.src_dir, &o.out_dir);
        if r.trim().is_empty() || out.trim().is_empty() {
            return Err("need-folders");
        }
        let (r, out) = (abs(r), abs(out));
        let s = if s.trim().is_empty() { s.clone() } else { abs(s) };
        out_dir = PathBuf::from(&out);
        report = out_dir.join("index.html");
        flac = o.format == 0;
        a.extend(["batch".into(), "--ref-dir".into(), r]);
        if !s.trim().is_empty() {
            a.extend(["--src-dir".into(), s]);
        }
        a.extend(["--out-dir".into(), out, "--format".into(), o.ext().into(), "-j".into(), o.jobs.max(1).to_string()]);
    }
    a.extend(["--progress".into(), "--pitch".into(), pick(&PITCH, o.pitch).into()]);
    let keep = o.pitch == 0; // the engine only matters when the pitch is kept
    let engine = pick(&ENGINE, o.engine);
    if keep {
        a.extend(["--keep-engine".into(), engine.into()]);
    }
    a.extend(["--speed".into(), speed_arg(o.ref_speed, o.dub_speed)]);
    // 32-bit float is WAV only: FLAC gets 24
    let depth = if flac && o.bit_depth > 1 { 1 } else { o.bit_depth };
    if depth != 1 {
        a.extend(["--bit-depth".into(), pick(&BIT_DEPTH, depth).into()]);
    }
    if o.sample_rate > 0 {
        a.extend(["--sample-rate".into(), SAMPLE_RATE[(o.sample_rate as usize).min(SAMPLE_RATE.len() - 1)].to_string()]);
    }
    a.extend(["--fill".into(), pick(&FILL, o.fill).into()]);
    if !o.loudness {
        a.push("--no-match-loudness".into());
    }
    if keep && engine == "stems" && o.verify_deep {
        a.push("--verify-deep".into());
    }
    if o.enhance {
        a.push("--enhance".into());
    }
    if !o.stem_cache {
        a.extend(["--stem-cache".into(), "0".into()]);
    } else if o.stem_cache_gb != 10 {
        a.extend(["--stem-cache".into(), o.stem_cache_gb.to_string()]);
    }
    Ok((a, report, out_dir))
}

/// The six path boxes (the first three in one-episode mode, the others in folder mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    RefFile,
    SrcFile,
    OutFile,
    RefDir,
    SrcDir,
    OutDir,
}

impl Field {
    pub const ALL: [Field; 6] = [Field::RefFile, Field::SrcFile, Field::OutFile, Field::RefDir, Field::SrcDir, Field::OutDir];

    pub fn get(self, o: &Options) -> &str {
        match self {
            Field::RefFile => &o.ref_file,
            Field::SrcFile => &o.src_file,
            Field::OutFile => &o.out_file,
            Field::RefDir => &o.ref_dir,
            Field::SrcDir => &o.src_dir,
            Field::OutDir => &o.out_dir,
        }
    }

    pub fn set(self, o: &mut Options, v: String) {
        match self {
            Field::RefFile => o.ref_file = v,
            Field::SrcFile => o.src_file = v,
            Field::OutFile => o.out_file = v,
            Field::RefDir => o.ref_dir = v,
            Field::SrcDir => o.src_dir = v,
            Field::OutDir => o.out_dir = v,
        }
    }
}

/// Whether a file's Audio track row is shown: its file has 2 or more tracks, or a track is chosen
/// but no list is known (file unavailable, probe failed; not while a probe is pending).
pub fn show_track_row(listed: usize, chosen: Option<u32>, pending: bool) -> bool {
    listed >= 2 || (listed == 0 && chosen.is_some() && !pending)
}

/// The extensions of the "Audio or video" filter of the file dialogs.
pub const MEDIA: [&str; 27] = [
    "mkv", "m2ts", "mka", "mp4", "ts", "flac", "wav", "ac3", "eac3", "dts", "thd", "aac", "m4a", "mp3", "opus", "m4v", "mov", "avi",
    "webm", "mts", "vob", "mpg", "mpeg", "wmv", "mp2", "ogg", "w64",
];

/// One audio track of a file, as `lls probe --tracks` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Track {
    pub aidx: u32,
    pub auto: bool, // the one a sync would pick for the role
    pub language: String,
    pub codec: String,
    pub channels: u32,
    pub layout: String,
    pub title: String,
}

impl Track {
    /// "1: ENG, AC3, 5.1, Title": the number is the index + 1, the language and codec upper-case,
    /// the layout without "(side)" (else "N ch"); what is empty is left out.
    pub fn label(&self) -> String {
        let mut parts: Vec<String> = vec![];
        let lang = self.language.trim().to_uppercase();
        if !lang.is_empty() && lang != "UND" {
            parts.push(lang);
        }
        if !self.codec.trim().is_empty() {
            parts.push(self.codec.trim().to_uppercase());
        }
        let layout = self.layout.replace("(side)", "");
        if !layout.trim().is_empty() {
            parts.push(layout.trim().to_string());
        } else if self.channels > 0 {
            parts.push(format!("{} ch", self.channels));
        }
        if !self.title.trim().is_empty() {
            parts.push(self.title.trim().to_string());
        }
        format!("{}: {}", self.aidx + 1, parts.join(", "))
    }
}

/// The tracks in the output of `lls probe --tracks`; lines that are not a track are skipped.
pub fn parse_tracks(out: &str) -> Vec<Track> {
    out.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.trim_end_matches('\r').split('\t').collect();
            let field = |i: usize| f.get(i).map(|s| s.trim().to_string()).unwrap_or_default();
            Some(Track {
                aidx: f.first()?.trim().parse().ok()?,
                auto: field(1) == "1",
                language: field(2),
                codec: field(3),
                channels: field(4).parse().unwrap_or(0),
                layout: field(5),
                title: field(6),
            })
        })
        .collect()
}

/// What a browse dialog is: pick a file, save one (with the output's extension and a first name),
/// or pick a folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DialogKind {
    Open,
    Save { ext: &'static str, name: String },
    Folder,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dialog {
    pub start_dir: Option<PathBuf>,
    pub kind: DialogKind,
}

impl Options {
    /// The dialog Browse opens for `field`: where it starts and what it picks.
    pub fn dialog(&self, field: Field) -> Dialog {
        let mut current = field.get(self).to_string();
        // an empty output starts where the default one would go: next to the dub
        if field == Field::OutFile && current.trim().is_empty() && !self.src_file.trim().is_empty() {
            current = default_output(&abs(&self.src_file), self.ext());
        }
        let cur = Path::new(&current);
        let start_dir = if cur.is_dir() { Some(cur) } else { cur.parent().filter(|p| p.is_dir()) }.map(Path::to_path_buf);
        let kind = match field {
            Field::RefFile | Field::SrcFile => DialogKind::Open,
            Field::OutFile => {
                let ext = self.ext();
                let name = cur.file_name().map_or_else(|| format!("synced.{ext}"), |n| n.to_string_lossy().into_owned());
                DialogKind::Save { ext, name }
            }
            _ => DialogKind::Folder,
        };
        Dialog { start_dir, kind }
    }

    /// `path` was picked for `field`. Another dub clears the output (it was the old one's); the
    /// default output name stays "next to the dub": nothing stored.
    pub fn browsed(&mut self, field: Field, path: &str) {
        match field {
            Field::SrcFile => {
                if !self.src_file.trim().is_empty() && !same_path(&abs(&self.src_file), &abs(path)) {
                    self.out_file.clear();
                }
                self.src_file = path.to_string();
            }
            Field::OutFile => {
                let default =
                    !self.src_file.trim().is_empty() && same_path(&abs(path), &default_output(&abs(&self.src_file), self.ext()));
                self.out_file = if default { String::new() } else { path.to_string() };
            }
            _ => field.set(self, path.to_string()),
        }
    }

    /// The reference or dub path of `f` was set (typed or browsed) from `old`: its audio track
    /// belonged to the old file, so another file goes back to Automatic.
    pub fn file_changed(&mut self, f: Field, old: &str) {
        let (track, new) = match f {
            Field::RefFile => (&mut self.ref_track, &self.ref_file),
            Field::SrcFile => (&mut self.src_track, &self.src_file),
            _ => return,
        };
        // lexical only (UI thread, no disk access): a false "different" just goes back to Automatic
        let key = |p: &str| {
            let s = lexical(Path::new(&abs(p))).to_string_lossy().into_owned();
            if cfg!(windows) { s.replace('/', "\\").to_lowercase() } else { s }
        };
        if track.is_some() && key(old) != key(new) {
            *track = None;
        }
    }

    /// The format was changed: FLAC has no 32-bit float, and an output path takes the new extension.
    pub fn format_changed(&mut self) {
        self.clamp();
        if !self.out_file.trim().is_empty() {
            self.out_file = Path::new(&self.out_file).with_extension(self.ext()).to_string_lossy().into_owned();
        }
    }

    /// The output was typed or browsed. While the dub's box is blank that output belongs to the
    /// next dub, so the dub it is compared with (`dub_base`) is forgotten.
    pub fn out_set(&self, dub_base: &mut String) {
        if self.src_file.trim().is_empty() {
            dub_base.clear();
        }
    }

    /// The dub's box was edited (typed or pasted); `old` is the dub it held when the editing began.
    /// Another dub clears the output too, as Browse does. Returns whether `old` is settled: false
    /// while the box is blank, so that clearing it first and filling it later still compares with
    /// the old dub.
    pub fn dub_edited(&mut self, old: &str) -> bool {
        if self.src_file.trim().is_empty() {
            return false;
        }
        if !old.trim().is_empty() && !same_path(&abs(old), &abs(&self.src_file)) {
            self.out_file.clear();
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_get_and_set() {
        let mut o = Options::default();
        for (i, f) in Field::ALL.iter().enumerate() {
            f.set(&mut o, format!("v{i}"));
        }
        assert_eq!(
            [&o.ref_file, &o.src_file, &o.out_file, &o.ref_dir, &o.src_dir, &o.out_dir],
            ["v0", "v1", "v2", "v3", "v4", "v5"]
        );
        assert_eq!(Field::ALL.map(|f| f.get(&o).to_string()), ["v0", "v1", "v2", "v3", "v4", "v5"].map(String::from));
    }

    #[test]
    fn dialogs_start_where_the_field_points() {
        let dir = std::env::temp_dir();
        let here = dir.to_string_lossy().into_owned();
        let file = dir.join("ep.mkv").to_string_lossy().into_owned();
        let o = Options { ref_file: file.clone(), ref_dir: here.clone(), ..Options::default() };
        assert_eq!(o.dialog(Field::RefFile), Dialog { start_dir: Some(dir.clone()), kind: DialogKind::Open });
        assert_eq!(o.dialog(Field::RefDir), Dialog { start_dir: Some(dir.clone()), kind: DialogKind::Folder });
        // nothing set, or a folder that is gone: no start folder
        assert_eq!(o.dialog(Field::SrcFile), Dialog { start_dir: None, kind: DialogKind::Open });
        let gone = Options { src_dir: dir.join("lls_no_such").join("x").to_string_lossy().into_owned(), ..Options::default() };
        assert_eq!(gone.dialog(Field::SrcDir).start_dir, None);
    }

    #[test]
    fn an_empty_output_starts_at_the_default_one() {
        let dir = std::env::temp_dir();
        let src = dir.join("ep1.mkv").to_string_lossy().into_owned();
        let mut o = Options { src_file: src, ..Options::default() };
        let d = o.dialog(Field::OutFile);
        assert_eq!(d.start_dir, Some(dir.clone()));
        assert_eq!(d.kind, DialogKind::Save { ext: "flac", name: "ep1_synced.flac".into() });
        o.format = 1;
        assert_eq!(o.dialog(Field::OutFile).kind, DialogKind::Save { ext: "wav", name: "ep1_synced.wav".into() });
        // no dub either: a name of its own
        let o = Options::default();
        let d = o.dialog(Field::OutFile);
        assert_eq!((d.start_dir, d.kind), (None, DialogKind::Save { ext: "flac", name: "synced.flac".into() }));
        // a chosen output keeps its own name
        let o = Options { out_file: dir.join("mine.flac").to_string_lossy().into_owned(), ..Options::default() };
        assert_eq!(o.dialog(Field::OutFile).kind, DialogKind::Save { ext: "flac", name: "mine.flac".into() });
    }

    #[test]
    fn another_dub_clears_the_output() {
        let (a, b) = (p("a.mkv"), p("b.mkv"));
        let mut o = Options { src_file: a.clone(), out_file: p("a_out.flac"), ..Options::default() };
        o.browsed(Field::SrcFile, &a);
        assert_eq!(o.out_file, p("a_out.flac"), "the same dub keeps it");
        o.browsed(Field::SrcFile, &b);
        assert_eq!((o.src_file.as_str(), o.out_file.as_str()), (b.as_str(), ""));
        // the first dub has no output to clear, and a blank old dub counts as none
        let mut o = Options { src_file: "  ".into(), out_file: p("x.flac"), ..Options::default() };
        o.browsed(Field::SrcFile, &a);
        assert_eq!(o.out_file, p("x.flac"));
    }

    #[test]
    fn the_default_output_name_is_not_stored() {
        let src = p("ep.mkv");
        let mut o = Options { src_file: src.clone(), ..Options::default() };
        o.browsed(Field::OutFile, &default_output(&src, "flac"));
        assert_eq!(o.out_file, "");
        o.browsed(Field::OutFile, &p("other.flac"));
        assert_eq!(o.out_file, p("other.flac"));
        // WAV chosen: the default is the .wav one
        o.format = 1;
        o.browsed(Field::OutFile, &default_output(&src, "wav"));
        assert_eq!(o.out_file, "");
        // without a dub whatever was picked is stored
        let mut o = Options::default();
        o.browsed(Field::OutFile, &p("ep_synced.flac"));
        assert_eq!(o.out_file, p("ep_synced.flac"));
        o.browsed(Field::OutDir, &p("dir"));
        assert_eq!(o.out_dir, p("dir"));
    }

    #[test]
    fn the_format_swaps_the_output_extension() {
        let mut o = Options { out_file: p("ep.flac"), format: 1, bit_depth: 2, ..Options::default() };
        o.format_changed();
        assert_eq!(o.out_file, p("ep.wav"));
        assert_eq!(o.bit_depth, 2, "WAV keeps 32-bit float");
        o.format = 0;
        o.format_changed();
        assert_eq!((o.out_file.as_str(), o.bit_depth), (p("ep.flac").as_str(), 1));
        // an empty output stays empty
        let mut o = Options { format: 1, ..Options::default() };
        o.format_changed();
        assert_eq!(o.out_file, "");
        // a name with a dot in it, and non-ASCII
        let mut o = Options { out_file: p("ep 1.é.flac"), format: 1, ..Options::default() };
        o.format_changed();
        assert_eq!(o.out_file, p("ep 1.é.wav"));
    }

    #[test]
    fn an_output_set_while_the_dub_is_blank_stays() {
        let (a, b) = (p("a.mkv"), p("b.mkv"));
        let mut o = Options { src_file: a.clone(), out_file: p("o.flac"), ..Options::default() };
        let mut base = a;
        // the dub's box is cleared, then an output is typed, then another dub, then the box is left
        o.src_file.clear();
        assert!(!o.dub_edited(&base));
        o.out_file = p("P.flac");
        o.out_set(&mut base);
        assert_eq!(base, "");
        o.src_file = b;
        assert!(o.dub_edited(&base));
        assert_eq!(o.out_file, p("P.flac"));
        // with a dub in the box the base is kept
        let mut base = p("b.mkv");
        o.out_set(&mut base);
        assert_eq!(base, p("b.mkv"));
    }

    #[test]
    fn a_typed_dub_settles_only_when_it_is_not_blank() {
        let (a, b) = (p("a.mkv"), p("b.mkv"));
        let mut o = Options { src_file: b.clone(), out_file: p("o.flac"), ..Options::default() };
        assert!(o.dub_edited(&a));
        assert_eq!(o.out_file, "");
        // the same dub, spelled differently: the output stays
        let mut o = Options { src_file: p("sub/../a.mkv"), out_file: p("o.flac"), ..Options::default() };
        assert!(o.dub_edited(&a));
        assert_eq!(o.out_file, p("o.flac"));
        // the box cleared: not settled, the old dub is still the one to compare with
        let mut o = Options { src_file: "  ".into(), out_file: p("o.flac"), ..Options::default() };
        assert!(!o.dub_edited(&a));
        assert_eq!(o.out_file, p("o.flac"));
        o.src_file = b;
        assert!(o.dub_edited(&a));
        assert_eq!(o.out_file, "");
        // there was no old dub
        let mut o = Options { src_file: a.clone(), out_file: p("o.flac"), ..Options::default() };
        assert!(o.dub_edited(" "));
        assert_eq!(o.out_file, p("o.flac"));
    }

    #[test]
    fn cache_file_names() {
        let k = "0123456789abcdef".repeat(4);
        assert!(is_cache_file(&format!("{k}.flac")));
        assert!(!is_cache_file(&format!("{}.flac", k.to_uppercase())));
        assert!(!is_cache_file(&format!("{}.flac", &k[1..])));
        assert!(!is_cache_file(&format!("{k}0.flac")));
        assert!(!is_cache_file(&format!("{k}.wav")));
        assert!(!is_cache_file(&format!("ab/{}.flac", &k[3..])));
        assert!(!is_cache_file(&format!("..\\{}.flac", &k[3..])));
        assert!(!is_cache_file(&format!("{k}.flac.tmp")));
    }

    fn p(name: &str) -> String {
        std::env::temp_dir().join("lls_ui_test").join(name).to_string_lossy().into_owned()
    }

    #[test]
    fn clean_path_strips_quotes_only() {
        assert_eq!(clean_path("\"C:\\a b\\x.mkv\""), "C:\\a b\\x.mkv");
        assert_eq!(clean_path("  \" x \"  "), "x");
        assert_eq!(clean_path(" C:\\x.mkv "), " C:\\x.mkv ");
        assert_eq!(clean_path("\""), "\"");
        assert_eq!(clean_path("\"x"), "\"x");
    }

    #[test]
    fn report_sits_next_to_the_output() {
        let (r, s) = (p("ref.mka"), p("ep1.mkv"));
        let (out, rep) = plan_outputs(&r, &s, &p("ep1.flac")).unwrap();
        assert_eq!(out, p("ep1.flac"));
        assert_eq!(rep, PathBuf::from(p("ep1.html")));
    }

    #[test]
    fn speed_arg_fractions() {
        assert_eq!(speed_arg(1, 3), "1001/960");
        assert_eq!(speed_arg(2, 3), "25/24");
        assert_eq!(speed_arg(3, 1), "960/1001");
        assert_eq!(speed_arg(2, 2), "1");
        assert_eq!(speed_arg(0, 3), "auto");
        assert_eq!(speed_arg(3, 0), "auto");
    }

    #[test]
    fn output_equal_to_an_input_is_refused() {
        let (r, s) = (p("ref.flac"), p("ep1.flac"));
        assert_eq!(plan_outputs(&r, &s, &s), Err("same-file"));
        assert_eq!(plan_outputs(&r, &s, &r), Err("same-file"));
        assert_eq!(plan_outputs(&p("ep1.html"), &s, &p("ep1.wav")), Err("same-file"));
        // the output is the report
        assert_eq!(plan_outputs(&r, &p("dub.ts"), &p("x.html")), Err("same-file"));
    }

    #[test]
    fn differently_spelled_paths_are_the_same_file() {
        let dir = std::env::temp_dir().join("lls_ui_test_canon");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let f = dir.join("ep1.mkv");
        std::fs::write(&f, b"x").unwrap();
        let odd = dir.join("sub").join("..").join("ep1.mkv").to_string_lossy().into_owned();
        let plain = f.to_string_lossy().into_owned();
        assert!(same_path(&odd, &plain));
        assert_eq!(plan_outputs("/nope/ref.mka", &plain, &odd), Err("same-file"));
        // an output that does not exist yet, spelled with `..`
        let new_odd = dir.join("sub").join("..").join("new.flac").to_string_lossy().into_owned();
        assert!(same_path(&new_odd, &dir.join("new.flac").to_string_lossy()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn windows_paths_compare_without_case() {
        assert!(same_path("C:\\A\\Ep1.FLAC", "c:/a/ep1.flac"));
        assert_eq!(plan_outputs(&p("ref.mka"), &p("Ep1.flac"), &p("ep1.FLAC")), Err("same-file"));
    }

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn empty_settings_are_the_defaults() {
        assert_eq!(Options::from_map(&map(&[])), Options::default());
    }

    #[test]
    fn settings_without_a_version_are_migrated() {
        let o = Options::from_map(&map(&[
            ("format", "3"),
            ("out-file", "C:\\x\\ep1_synced.ac3"),
            ("pitch", "1"),
            ("speed", "3"),
            ("engine", "1"),
            ("fill", "0"),
        ]));
        assert_eq!(o.format, 0);
        // the old default output (a "_synced" name) is cleared, once
        assert_eq!(o.out_file, "");
        assert_eq!(o.pitch, 0); // old pitch 1 was "keep"
        assert_eq!((o.ref_speed, o.dub_speed), (3, 1));
        assert_eq!(o.engine, 0); // signalsmith -> stems
        assert_eq!(o.fill, 2); // old fill 0 was silence
        let o = Options::from_map(&map(&[("out-file", "C:\\x\\mine.flac")]));
        assert_eq!(o.out_file, "C:\\x\\mine.flac");
    }

    #[test]
    fn settings_below_3_get_the_new_formats_and_pitch() {
        let o = Options::from_map(&map(&[
            ("settings", "2"),
            ("format", "2"),
            ("out-file", "C:\\x\\mine.ac3"),
            ("pitch", "0"),
            ("speed", "4"),
            ("engine", "3"),
        ]));
        assert_eq!(o.format, 0);
        assert_eq!(Path::new(&o.out_file).extension().unwrap(), "flac");
        assert_eq!(o.pitch, 1);
        assert_eq!((o.ref_speed, o.dub_speed), (3, 3));
        assert_eq!(o.engine, 3);
        let o = Options::from_map(&map(&[("settings", "2"), ("format", "1"), ("speed", "9")]));
        assert_eq!((o.format, o.ref_speed, o.dub_speed), (1, 0, 0));
    }

    #[test]
    fn settings_below_4_remap_the_engine() {
        for (old, new) in [(0, 0), (1, 0), (2, 2), (3, 3)] {
            let o = Options::from_map(&map(&[("settings", "3"), ("engine", &old.to_string())]));
            assert_eq!(o.engine, new, "engine {old}");
        }
        let o = Options::from_map(&map(&[("settings", "4"), ("engine", "1"), ("pitch", "0"), ("format", "1")]));
        assert_eq!((o.engine, o.pitch, o.format), (1, 0, 1));
        // out of range: ignored
        assert_eq!(Options::from_map(&map(&[("settings", "4"), ("engine", "9")])).engine, 0);
    }

    #[test]
    fn flac_has_no_float_bit_depth() {
        let mut o = Options { format: 0, bit_depth: 2, ..Options::default() };
        o.clamp();
        assert_eq!(o.bit_depth, 1);
        let mut o = Options { format: 1, bit_depth: 2, ..Options::default() };
        o.clamp();
        assert_eq!(o.bit_depth, 2);
        // and after load
        let dir = std::env::temp_dir().join("lls_ui_test_clamp");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.txt");
        std::fs::write(&path, "format=0\nbit-depth=2\nsettings=4\n").unwrap();
        assert_eq!(SettingsFile::load(path).1.bit_depth, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_round_trip() {
        let dir = std::env::temp_dir().join("lls_ui_test_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join("s.txt");
        let (file, first) = SettingsFile::load(path.clone());
        assert_eq!(first, Options::default());
        let o = Options {
            language: 11,
            mode: 1,
            ref_file: "C:\\a b\\ref.mka".into(),
            src_file: "dub.mkv".into(),
            out_file: "o.wav".into(),
            ref_track: Some(1),
            src_track: Some(0),
            ref_dir: "r".into(),
            src_dir: "s".into(),
            out_dir: "o".into(),
            jobs: 4,
            pitch: 0,
            engine: 3,
            ref_speed: 1,
            dub_speed: 3,
            fill: 2,
            format: 1,
            bit_depth: 2,
            sample_rate: 3,
            loudness: false,
            verify_deep: true,
            enhance: true,
            stem_cache: false,
            stem_cache_gb: 20,
            theme: 2,
        };
        assert!(file.save(&o).unwrap());
        assert_eq!(SettingsFile::load(path.clone()).1, o);
        // the temporary file is gone
        assert!(!dir.join("sub").join("s.txt.tmp").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_unreadable_settings_file_is_never_overwritten() {
        let dir = std::env::temp_dir().join("lls_ui_test_unreadable");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // not UTF-8: read_to_string refuses it
        let path = dir.join("s.txt");
        std::fs::write(&path, b"mode=1\n\xff\xfe\n").unwrap();
        let (file, o) = SettingsFile::load(path.clone());
        assert_eq!(o, Options::default());
        assert!(!file.save(&Options { mode: 1, ..Options::default() }).unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), b"mode=1\n\xff\xfe\n");
        // a folder where the file should be
        let as_dir = dir.join("d");
        std::fs::create_dir_all(&as_dir).unwrap();
        let (file, _) = SettingsFile::load(as_dir.clone());
        assert!(!file.save(&Options::default()).unwrap());
        assert!(as_dir.is_dir());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_settings_file_is_written_through() {
        let dir = std::env::temp_dir().join("lls_ui_test_symlink");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (real, link) = (dir.join("real.txt"), dir.join("link.txt"));
        std::fs::write(&real, "mode=1\nsettings=4\n").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let (file, o) = SettingsFile::load(link.clone());
        assert_eq!(o.mode, 1);
        assert!(file.save(&Options { mode: 0, ..o }).unwrap());
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert!(std::fs::read_to_string(&real).unwrap().contains("mode=0"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn args_of_one_episode() {
        assert_eq!(build_args(&Options::default()).unwrap_err(), "need-files");
        let o = Options { ref_file: p("ref.mka"), src_file: p("ep1.mkv"), ..Options::default() };
        let (a, report, out_dir) = build_args(&o).unwrap();
        let (r, s) = (abs(&p("ref.mka")), abs(&p("ep1.mkv")));
        let out = default_output(&s, "flac");
        let rep = format!("{}.html", Path::new(&out).with_extension("").display());
        let want: Vec<String> = ["sync", "--ref", &r, "--src", &s, "-o", &out, "--report", &rep, "--progress", "--pitch", "resample", "--speed", "auto", "--fill", "me"]
            .map(String::from)
            .into();
        assert_eq!(a, want);
        assert_eq!(report, PathBuf::from(rep));
        assert_eq!(out_dir, Path::new(&s).parent().unwrap());
        // the output may not be an input
        let same = Options { out_file: p("ep1.mkv"), ..o };
        assert_eq!(build_args(&same).unwrap_err(), "same-file");
    }

    #[test]
    fn args_with_every_option_changed() {
        let o = Options {
            ref_file: p("ref.mka"),
            src_file: p("ep1.mkv"),
            out_file: p("out.wav"),
            pitch: 0,
            engine: 0,
            ref_speed: 1,
            dub_speed: 3,
            fill: 2,
            format: 1,
            bit_depth: 2,
            sample_rate: 2,
            loudness: false,
            verify_deep: true,
            enhance: true,
            stem_cache_gb: 20,
            ..Options::default()
        };
        let a = build_args(&o).unwrap().0;
        let tail = &a[a.iter().position(|x| x == "--progress").unwrap()..];
        let want: Vec<String> = [
            "--progress", "--pitch", "keep", "--keep-engine", "stems", "--speed", "1001/960", "--bit-depth", "32f",
            "--sample-rate", "48000", "--fill", "silence", "--no-match-loudness", "--verify-deep", "--enhance",
            "--stem-cache", "20",
        ]
        .map(String::from)
        .into();
        assert_eq!(tail, want);
        // FLAC output: 32-bit float becomes 24 (no flag); the deep check needs the stems engine
        let flac = Options { out_file: p("out.flac"), engine: 1, stem_cache: false, ..o };
        let a = build_args(&flac).unwrap().0;
        assert!(!a.contains(&"--bit-depth".to_string()) && !a.contains(&"--verify-deep".to_string()));
        assert_eq!(&a[a.len() - 2..], ["--stem-cache", "0"]);
    }

    #[test]
    fn args_of_a_folder() {
        let o = Options { mode: 1, ref_dir: p("refs"), out_dir: p("out"), jobs: 3, format: 1, ..Options::default() };
        let (a, report, out_dir) = build_args(&o).unwrap();
        assert_eq!(&a[..2], ["batch", "--ref-dir"]);
        assert!(!a.contains(&"--src-dir".to_string()));
        let at = a.iter().position(|x| x == "--out-dir").unwrap();
        assert_eq!(&a[at + 2..at + 6], ["--format", "wav", "-j", "3"]);
        assert_eq!(report, out_dir.join("index.html"));
        assert_eq!(build_args(&Options { mode: 1, ..Options::default() }).unwrap_err(), "need-folders");
    }

    #[test]
    fn tracks_parse_and_label() {
        let out = "0\t0\tpor\taac\t2\tstereo\tDobragem\n1\t1\teng\tac3\t6\t5.1(side)\t\n2\t0\tund\tflac\t2\t\t\njunk\n\n3\t0\n";
        let t = parse_tracks(out);
        assert_eq!(t.len(), 4);
        assert_eq!(t.iter().map(|x| x.auto).collect::<Vec<_>>(), [false, true, false, false]);
        assert_eq!(t[0].label(), "1: POR, AAC, stereo, Dobragem");
        assert_eq!(t[1].label(), "2: ENG, AC3, 5.1");
        assert_eq!(t[2].label(), "3: FLAC, 2 ch");
        assert_eq!(t[3].label(), "4: ");
        assert!(parse_tracks("").is_empty());
    }

    #[test]
    fn tracks_in_args_settings_and_reset() {
        let o = Options { ref_file: p("ref.mka"), src_file: p("ep1.mkv"), ref_track: Some(2), src_track: Some(0), ..Options::default() };
        let a = build_args(&o).unwrap().0;
        let at = a.iter().position(|x| x == "--report").unwrap();
        assert_eq!(&a[at + 2..at + 6], ["--ref-track", "2", "--src-track", "0"]);
        assert!(!build_args(&Options { ref_track: None, src_track: None, ..o.clone() }).unwrap().0.iter().any(|x| x.ends_with("-track")));
        let f = Options { mode: 1, ref_dir: p("refs"), out_dir: p("out"), ref_track: Some(1), ..Options::default() };
        assert!(!build_args(&f).unwrap().0.iter().any(|x| x.ends_with("-track")));
        // a track of a number or "auto"; anything else is Automatic
        let r = Options::from_map(&map(&[("ref-track", "3"), ("src-track", "auto")]));
        assert_eq!((r.ref_track, r.src_track), (Some(3), None));
        let r = Options::from_map(&map(&[("ref-track", "-1"), ("src-track", "x")]));
        assert_eq!((r.ref_track, r.src_track), (None, None));
        assert!(o.to_text().contains("ref-track=2\nsrc-track=0\n"));
        assert!(Options::default().to_text().contains("ref-track=auto\nsrc-track=auto\n"));
        // the track belongs to its file
        let mut o = o;
        let old = o.ref_file.clone();
        o.file_changed(Field::RefFile, &old);
        assert_eq!(o.ref_track, Some(2));
        o.ref_file = p("other.mka");
        o.file_changed(Field::RefFile, &old);
        assert_eq!((o.ref_track, o.src_track), (None, Some(0)));
        // spelled differently on the page, the same file: kept (no disk access)
        let mut o2 = Options { ref_file: p("sub/../ref.mka"), ref_track: Some(1), ..Options::default() };
        o2.file_changed(Field::RefFile, &p("ref.mka"));
        assert_eq!(o2.ref_track, Some(1));
        if cfg!(windows) {
            o2.file_changed(Field::RefFile, &p("REF.MKA"));
            assert_eq!(o2.ref_track, Some(1));
        }
        assert!(show_track_row(2, None, false) && show_track_row(3, Some(1), true));
        assert!(!show_track_row(1, None, false) && !show_track_row(0, None, false));
        assert!(show_track_row(0, Some(2), false) && !show_track_row(0, Some(2), true));
        o.src_file = p("ep2.mkv");
        o.file_changed(Field::SrcFile, &p("ep1.mkv"));
        assert_eq!(o.src_track, None);
    }
}
