// The window's state and rules without any GUI: the options, their settings file, the `lls`
// command line they make and the path helpers.
use std::collections::HashMap;
use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};


pub const PITCH: [&str; 2] = ["keep", "auto"]; // auto: restored, unless the broadcast already did it
// engines by name (no silent fallback), so the window says what runs; index 0 is the default
pub const ENGINE: [&str; 3] = ["stems", "signalsmith", "wsola"];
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
    pub mode: i32,     // 0: one episode, 1: a folder (batch)
    pub ref_file: String,
    pub src_file: String,
    pub out_file: String, // empty: next to the dub
    pub ref_track: Option<u32>, // audio track of the reference file, None: automatic
    pub src_track: Option<u32>, // audio track of the dub file, None: automatic
    pub batch_track: [Option<Sig>; 2], // the kind of audio track of the reference and dub folders, None: automatic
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
            mode: 0,
            ref_file: String::new(),
            src_file: String::new(),
            out_file: String::new(),
            ref_track: None,
            src_track: None,
            batch_track: [None, None],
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
        if let Some(v) = int("mode", 2) { o.mode = v }
        if let Some(v) = text("ref-file") { o.ref_file = v }
        if let Some(v) = text("src-file") { o.src_file = v }
        if let Some(v) = text("out-file") { o.out_file = v }
        let track = |k: &str| s.get(k).and_then(|v| v.parse::<u32>().ok());
        o.ref_track = track("ref-track");
        o.src_track = track("src-track");
        o.batch_track = ["batch-ref-track", "batch-src-track"].map(|k| s.get(k).and_then(|v| Sig::from_setting(v)));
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
        if let Some(v) = int("engine", ENGINE.len() as i32 + 1) {
            // before `settings=4` the list was signalsmith, stems, ...: both now start on stems;
            // 3 was Rubber Band, no longer listed: Signalsmith
            o.engine = if version < 4 { [0, 0, 2, 1][v as usize] } else { [0, 1, 2, 1][v as usize] };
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
            ("mode", self.mode.to_string()),
            ("ref-file", self.ref_file.clone()),
            ("src-file", self.src_file.clone()),
            ("out-file", self.out_file.clone()),
            ("ref-track", self.ref_track.map_or("auto".to_string(), |v| v.to_string())),
            ("src-track", self.src_track.map_or("auto".to_string(), |v| v.to_string())),
            ("batch-ref-track", self.batch_track[0].as_ref().map_or("auto".to_string(), Sig::to_setting)),
            ("batch-src-track", self.batch_track[1].as_ref().map_or("auto".to_string(), Sig::to_setting)),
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
    /// Reads the file at `path`; none yet is fine (defaults; without `stems`, the ones that need no
    /// voice separated, as app/config.py's). The options come back clamped.
    pub fn load(path: PathBuf, stems: bool) -> (SettingsFile, Options) {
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
        if !stems && !map.contains_key("settings") {
            (o.engine, o.fill) = (1, 2);
        }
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
/// holds launcher/lls.py.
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
            if dir.join("launcher").join("lls.py").is_file() {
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
        ("macos", "aarch64") => "macos-arm64",
        ("macos", _) => "macos-x64",
        (_, "aarch64") => "linux-arm64",
        _ => "linux-x64",
    }
}

/// A Linux package (packaging/linux): everything in root/bundle, read-only.
pub fn packaged(root: &Path) -> bool {
    root.join("bundle").is_dir()
}

/// A package's writable folder, from LLS_HOME, XDG_DATA_HOME and HOME (losslesssync/__init__.py's data_dir).
fn data_home(lls: Option<OsString>, xdg: Option<OsString>, home: Option<OsString>) -> PathBuf {
    if let Some(p) = lls.filter(|p| !p.is_empty()) {
        let p = PathBuf::from(p);
        return std::path::absolute(&p).unwrap_or(p);
    }
    let shared = xdg.map(PathBuf::from).filter(|p| p.is_absolute());
    shared.unwrap_or_else(|| PathBuf::from(home.unwrap_or_default()).join(".local/share")).join("losslesssync")
}

/// Where the settings, caches and the stems Python are: root/.lls, or a package's data folder.
pub fn data(root: &Path) -> PathBuf {
    if !packaged(root) {
        return root.join(".lls");
    }
    let var = |k| std::env::var_os(k);
    data_home(var("LLS_HOME"), var("XDG_DATA_HOME"), var("HOME"))
}

pub fn local(root: &Path) -> PathBuf {
    data(root).join(platform())
}

/// The uv that lls runs with.
pub fn uv(root: &Path) -> PathBuf {
    let dir = if packaged(root) { root.join("bundle") } else { local(root) };
    dir.join("bin").join(if cfg!(windows) { "uv.exe" } else { "uv" })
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
    data(root).join("ui-settings.txt")
}

/// The stem cache folder (see losslesssync/stretch/stems.py).
pub fn cache_dir(root: &Path) -> PathBuf {
    data(root).join("stem-cache")
}

/// `<64 lowercase hex>.flac`: what the stem cache stores (losslesssync/stretch/stem_cache.py).
pub fn is_cache_file(name: &str) -> bool {
    name.strip_suffix(".flac")
        .is_some_and(|k| k.len() == 64 && k.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

/// REMOTE:path, a folder or file that rclone reaches (app/storage.py's is_remote); a drive letter is none.
pub fn is_remote(p: &str) -> bool {
    let p = p.trim();
    let (backend, p) = p.strip_prefix(':').map_or((false, p), |rest| (true, rest)); // :sftp,host=h:path
    let Some((name, _)) = p.split_once(':') else { return false };
    let name = name.split(',').next().unwrap_or("");
    let word = |c: char| c.is_alphanumeric() || c == '_';
    if backend {
        return !name.is_empty() && name.chars().all(|c| word(c) || c == '-');
    }
    let inside = |c: char| word(c) || ".+@ -".contains(c);
    name.chars().count() >= 2 && name.chars().all(inside) && !name.starts_with([' ', '-']) && !name.ends_with(' ')
}

/// A path in a folder; a remote one keeps its slashes on Windows too.
pub fn join(dir: &str, name: &str) -> PathBuf {
    if !is_remote(dir) {
        return Path::new(dir).join(name);
    }
    PathBuf::from(format!("{dir}{}{name}", if dir.ends_with([':', '/']) { "" } else { "/" }))
}

pub fn abs(p: &str) -> String {
    if is_remote(p) {
        return p.trim().replace('\\', "/");
    }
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
    let out = p.with_file_name(format!("{stem}_synced.{ext}")).to_string_lossy().into_owned();
    if is_remote(src) { out.replace('\\', "/") } else { out }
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
    if is_remote(p) {
        return lexical(path);
    }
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

/// Two paths name the same file (on Windows without regard to case or slash direction, on macOS to case).
pub fn same_path(a: &str, b: &str) -> bool {
    let (a, b) = (resolved(a).to_string_lossy().into_owned(), resolved(b).to_string_lossy().into_owned());
    if cfg!(windows) {
        a.replace('/', "\\").to_lowercase() == b.replace('/', "\\").to_lowercase()
    } else if cfg!(target_os = "macos") {
        a.to_lowercase() == b.to_lowercase()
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

/// The state that says which required paths are blank, if any.
pub fn missing(o: &Options) -> Option<&'static str> {
    let blank = |s: &str| s.trim().is_empty();
    if o.mode == 0 {
        match (blank(&o.ref_file), blank(&o.src_file)) {
            (true, true) => Some("need-files"),
            (true, false) => Some("need-ref"),
            (false, true) => Some("need-dub"),
            _ => None,
        }
    } else {
        match (blank(&o.ref_dir), blank(&o.out_dir)) {
            (true, true) => Some("need-folders"),
            (true, false) => Some("need-ref-dir"),
            (false, true) => Some("need-out-dir"),
            _ => None,
        }
    }
}

/// Whether a state of `missing` is about this path.
pub fn lacks(state: &str, f: Field) -> bool {
    match f {
        Field::RefFile => matches!(state, "need-files" | "need-ref"),
        Field::SrcFile => matches!(state, "need-files" | "need-dub"),
        Field::RefDir => matches!(state, "need-folders" | "need-ref-dir"),
        Field::OutDir => matches!(state, "need-folders" | "need-out-dir"),
        Field::OutFile | Field::SrcDir => false, // blank has a meaning there
    }
}

/// The lls arguments for the options, the report it will write and the output folder;
/// Err: the state that says what is missing.
pub fn build_args(o: &Options) -> Result<(Vec<String>, PathBuf, PathBuf), &'static str> {
    if let Some(state) = missing(o) {
        return Err(state);
    }
    let mut a: Vec<String> = vec![];
    let (report, out_dir);
    let flac;
    if o.mode == 0 {
        let (r, s) = (&o.ref_file, &o.src_file);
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
        let (r, out) = (abs(r), abs(out));
        let s = if s.trim().is_empty() { s.clone() } else { abs(s) };
        out_dir = PathBuf::from(&out);
        report = join(&out, "index.html");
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
        format!("{}: {}", self.aidx + 1, self.kind_label())
    }

    /// The label without the number: what a kind of track is called in a folder's list.
    pub fn kind_label(&self) -> String {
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
        parts.join(", ")
    }
}

/// The tracks in the output of `lls probe --tracks`; lines that are not a track are skipped.
pub fn parse_tracks(out: &str) -> Vec<Track> {
    out.lines().filter_map(parse_track_line).collect()
}

/// One TAB line of tracks: aidx, auto, language, codec, channels, layout, title.
fn parse_track_line(l: &str) -> Option<Track> {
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
}

/// A KIND of audio track (the numbers differ between a folder's files): language (lower case, empty:
/// untagged), codec, channels and title (lower case). What the folder's choice remembers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sig {
    pub language: String,
    pub codec: String,
    pub channels: u32,
    pub title: String,
}

impl Sig {
    pub fn of(t: &Track) -> Sig {
        let language = t.language.trim().to_lowercase();
        Sig {
            language: if language == "und" { String::new() } else { language },
            codec: t.codec.trim().to_string(),
            channels: t.channels,
            title: t.title.trim().to_lowercase(),
        }
    }

    /// The settings file's value: the four fields TAB-separated.
    fn to_setting(&self) -> String {
        format!("{}\t{}\t{}\t{}", self.language, self.codec, self.channels, self.title)
    }

    fn from_setting(v: &str) -> Option<Sig> {
        let mut f = v.splitn(4, '\t');
        Some(Sig { language: f.next()?.to_string(), codec: f.next()?.to_string(), channels: f.next()?.parse().ok()?, title: f.next()?.to_string() })
    }

    /// "POR, AC3, 6 ch, title": how it is named when no listing is there to take a label from.
    pub fn label(&self) -> String {
        Track { aidx: 0, auto: false, language: self.language.clone(), codec: self.codec.clone(), channels: self.channels, layout: String::new(), title: self.title.clone() }
            .kind_label()
    }
}

/// One episode of a folder listing: its two files and their tracks (reference, dub). A file without the
/// other is an episode too, the other's path empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Episode {
    pub key: String,
    pub files: [String; 2],
    pub errors: [String; 2], // per file (reference, dub): why it could not be probed, else empty
    pub tracks: [Vec<Track>; 2],
}

/// A kind of track found in a folder: in `count` of the files; `picks`: per episode the track
/// the engine would use for it (-1: none) and whether that is exactly this kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    pub track: Track, // an example (its aidx is meaningless)
    pub count: u32,
    pub picks: Vec<(i32, bool)>,
}

/// What `lls batch --list-tracks` answers (one TAB line per record: W warning; E n key ref src ref-error src-error;
/// T n role + a track line; C role count language codec channels layout title picks).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Listing {
    pub done: Vec<String>, // the dubs done already in a remote output folder
    pub warnings: Vec<String>,
    pub episodes: Vec<Episode>,
    pub choices: [Vec<Choice>; 2],
    common: [Option<Sig>; 2], // per role the kind most episodes' automatic track has (made once, when parsed)
}

/// The overrides: (role, the episode's file as the listing spells it) -> the track chosen by hand
/// and its kind (the run finds the track again by the kind if the numbers moved).
pub type Overrides = HashMap<(usize, String), (u32, Sig)>;

/// A file whose audio track is worth a look.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckRow {
    pub ep: usize,
    pub role: usize,
    pub key: String,
    pub file: String,
    pub tracks: Vec<Track>, // the file's own
    pub pick: u32,
    pub error: String, // the file could not be probed: no tracks, this is shown instead of a list
}

fn role_of(s: &str) -> Option<usize> {
    match s {
        "ref" => Some(0),
        "src" => Some(1),
        _ => None,
    }
}

pub fn parse_listing(out: &str) -> Listing {
    let mut l = Listing::default();
    for line in out.lines() {
        let f: Vec<&str> = line.trim_end_matches('\r').split('\t').collect();
        match f[0] {
            "W" if f.len() >= 2 => l.warnings.push(f[1].to_string()),
            "D" if f.len() >= 2 => l.done.push(f[1].to_string()),
            "E" if f.len() >= 5 => l.episodes.push(Episode {
                key: f[2].to_string(),
                files: [f[3].to_string(), f[4].to_string()],
                errors: [5, 6].map(|i| f.get(i).map_or(String::new(), |e| e.to_string())),
                tracks: Default::default(),
            }),
            "T" if f.len() >= 4 => {
                let ep = f[1].parse::<usize>().ok().and_then(|n| l.episodes.get_mut(n));
                if let (Some(ep), Some(role), Some(t)) = (ep, role_of(f[2]), parse_track_line(&f[3..].join("\t"))) {
                    ep.tracks[role].push(t);
                }
            }
            "C" if f.len() >= 9 => {
                let Some(role) = role_of(f[1]) else { continue };
                let picks = f[8]
                    .split(',')
                    .filter_map(|p| p.split_once(':').and_then(|(a, x)| Some((a.parse().ok()?, x == "1"))))
                    .collect();
                let track = Track {
                    aidx: 0,
                    auto: false,
                    language: f[3].to_string(),
                    codec: f[4].to_string(),
                    channels: f[5].parse().unwrap_or(0),
                    layout: f[6].to_string(),
                    title: f[7].to_string(),
                };
                l.choices[role].push(Choice { track, count: f[2].parse().unwrap_or(0), picks });
            }
            _ => {}
        }
    }
    l.common = [l.common_auto(0), l.common_auto(1)];
    l
}

impl Listing {
    /// Some episode has 2 or more tracks for the role: only then is there anything to choose.
    pub fn has_choice(&self, role: usize) -> bool {
        self.episodes.iter().any(|e| e.tracks[role].len() >= 2)
    }

    pub fn choice_of(&self, role: usize, sig: &Sig) -> Option<usize> {
        self.choices[role].iter().position(|c| Sig::of(&c.track) == *sig)
    }

    /// "POR, AC3, 5.1, Title (22/24)": the kind and the number of files that have it.
    pub fn choice_label(&self, role: usize, i: usize) -> String {
        let c = &self.choices[role][i];
        let files = self.episodes.iter().filter(|e| !e.files[role].is_empty()).count();
        format!("{} ({}/{files})", c.track.kind_label(), c.count)
    }

    /// The episodes' dubs (some empty).
    pub fn dubs(&self) -> Vec<String> {
        self.episodes.iter().map(|e| e.files[1].clone()).collect()
    }

    /// The track an episode uses for a role: picked by hand, of the chosen kind, or the automatic one.
    pub fn pick_of(&self, ep: usize, role: usize, chosen: &Option<Sig>, over: &Overrides) -> Option<u32> {
        let e = &self.episodes[ep];
        if let Some(h) = over.get(&(role, e.files[role].clone())) {
            return Some(h.0);
        }
        match chosen {
            Some(s) => self.choices[role][self.choice_of(role, s)?].picks.get(ep).and_then(|p| u32::try_from(p.0).ok()),
            None => e.tracks[role].iter().find(|t| t.auto).map(|t| t.aidx),
        }
    }

    /// Two episodes trade their file of a role, with what is known of it.
    pub fn swap(&mut self, role: usize, a: usize, b: usize) {
        let mut side = |i: usize, new: (String, String, Vec<Track>)| {
            let e = &mut self.episodes[i];
            (std::mem::replace(&mut e.files[role], new.0), std::mem::replace(&mut e.errors[role], new.1), std::mem::replace(&mut e.tracks[role], new.2))
        };
        let of_a = side(a, Default::default());
        let of_b = side(b, of_a);
        side(a, of_b);
        for c in &mut self.choices[role] {
            if a.max(b) < c.picks.len() {
                c.picks.swap(a, b);
            }
        }
    }

    /// The most common kind of the episodes' automatic tracks of a role (equal: the first seen).
    fn common_auto(&self, role: usize) -> Option<Sig> {
        let autos: Vec<Sig> = self.episodes.iter().filter_map(|e| e.tracks[role].iter().find(|t| t.auto).map(Sig::of)).collect();
        autos.iter().max_by_key(|s| (autos.iter().filter(|x| x == s).count(), std::cmp::Reverse(autos.iter().position(|x| x == *s)))).cloned()
    }

    /// The episodes where a role's track is not exactly the chosen kind (with Automatic: not the
    /// kind most episodes get), with the track each will use; a hand-picked one stays listed.
    pub fn check_rows(&self, chosen: &[Option<Sig>; 2], over: &Overrides) -> Vec<CheckRow> {
        let mut rows = vec![];
        let picked: [Option<usize>; 2] = [0, 1].map(|r| chosen[r].as_ref().and_then(|s| self.choice_of(r, s)));
        for (ep, e) in self.episodes.iter().enumerate() {
            for role in 0..2 {
                if e.tracks[role].is_empty() {
                    if !e.errors[role].is_empty() {
                        rows.push(CheckRow { ep, role, key: e.key.clone(), file: e.files[role].clone(), tracks: vec![], pick: 0, error: e.errors[role].clone() });
                    }
                    continue;
                }
                let by_hand = over.get(&(role, e.files[role].clone())).map(|h| h.0);
                let (listed, pick) = match (&chosen[role], picked[role]) {
                    (_, Some(ci)) => match self.choices[role][ci].picks.get(ep) {
                        Some(&(a, exact)) if a >= 0 => (!exact, a as u32),
                        _ => continue,
                    },
                    // a kind is chosen but this listing has no picks for it: never show automatic ones
                    (Some(_), None) => (false, 0),
                    (None, None) => {
                        let auto = e.tracks[role].iter().find(|t| t.auto);
                        (auto.map(Sig::of) != self.common[role], auto.map_or(e.tracks[role][0].aidx, |t| t.aidx))
                    }
                };
                if listed || by_hand.is_some() {
                    rows.push(CheckRow { ep, role, key: e.key.clone(), file: e.files[role].clone(), tracks: e.tracks[role].clone(), pick: by_hand.unwrap_or(pick), error: String::new() });
                }
            }
        }
        rows
    }
}

/// `--track-map`'s JSON: per role the chosen kind and the hand picks (the run resolves the tracks
/// itself); None when everything is automatic. Needs no listing.
pub fn track_map(chosen: &[Option<Sig>; 2], over: &Overrides) -> Option<String> {
    if chosen.iter().all(Option::is_none) && over.is_empty() {
        return None;
    }
    let kind = |s: &Sig| format!("[{}, {}, {}, {}]", json_str(&s.language), json_str(&s.codec), s.channels, json_str(&s.title));
    let role = |r: usize| {
        let mut files: Vec<_> = over.iter().filter(|((role, _), _)| *role == r).collect();
        files.sort_by(|a, b| a.0.cmp(b.0));
        let files: Vec<String> = files.iter().map(|((_, f), (a, k))| format!("{}: {{\"aidx\": {a}, \"kind\": {}}}", json_str(f), kind(k))).collect();
        format!("{{\"kind\": {}, \"files\": {{{}}}}}", chosen[r].as_ref().map_or("null".to_string(), kind), files.join(", "))
    };
    Some(format!("{{\"ref\": {}, \"src\": {}}}", role(0), role(1)))
}

/// Whether a folder's Audio track row is shown: some file has 2 or more tracks, or a kind is chosen
/// that cannot be listed (folder unavailable, listing failed; not while it is pending).
pub fn show_folder_row(listing: Option<&Listing>, role: usize, chosen: bool, pending: bool) -> bool {
    listing.is_some_and(|l| l.has_choice(role)) || (chosen && !pending)
}

pub fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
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
    fn a_package_keeps_its_data_outside() {
        let some = |s: &str| Some(OsString::from(s));
        let abs = std::env::temp_dir();
        let xdg = Some(abs.clone().into_os_string());
        let shared = PathBuf::from("home").join(".local/share").join("losslesssync");
        assert_eq!(data_home(some("x"), xdg.clone(), some("home")), std::path::absolute("x").unwrap());
        assert_eq!(data_home(some(""), xdg, some("home")), abs.join("losslesssync"));
        assert_eq!(data_home(None, some("relative"), some("home")), shared);
        assert_eq!(data_home(None, None, some("home")), shared);
    }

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
    fn remote_paths() {
        for p in ["cloud:refs", "s3:b/c", "my drive:x", ":sftp,host=h:x", "far:", " far:x "] {
            assert!(is_remote(p), "{p}");
        }
        for p in ["C:\\refs", "c:/refs", "refs", "./a:b", "/a/bc:d", "", "..\\x", ":", "::x"] {
            assert!(!is_remote(p), "{p}");
        }
        assert_eq!(abs("cloud:a\\b"), "cloud:a/b");
        assert_eq!(join("cloud:", "x"), PathBuf::from("cloud:x"));
        assert_eq!(join("cloud:a", "x"), PathBuf::from("cloud:a/x"));
        assert_eq!(default_output("cloud:a/ep1.ts", "flac"), "cloud:a/ep1_synced.flac");
        assert_eq!(default_output("cloud:ep1.ts", "flac"), "cloud:ep1_synced.flac");
        let o = Options { mode: 1, ref_dir: "cloud:in".into(), out_dir: "cloud:out/".into(), ..Options::default() };
        let (a, report, _) = build_args(&o).unwrap();
        assert_eq!(a[..5], ["batch", "--ref-dir", "cloud:in", "--out-dir", "cloud:out/"]);
        assert_eq!(report, PathBuf::from("cloud:out/index.html"));
        assert_eq!(parse_listing("D\tcloud:in/a.ts\n").done, ["cloud:in/a.ts"]);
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
        assert_eq!(o.engine, 1); // Rubber Band -> Signalsmith
        let o = Options::from_map(&map(&[("settings", "2"), ("format", "1"), ("speed", "9")]));
        assert_eq!((o.format, o.ref_speed, o.dub_speed), (1, 0, 0));
    }

    #[test]
    fn settings_below_4_remap_the_engine() {
        for (old, new) in [(0, 0), (1, 0), (2, 2), (3, 1)] {
            let o = Options::from_map(&map(&[("settings", "3"), ("engine", &old.to_string())]));
            assert_eq!(o.engine, new, "engine {old}");
        }
        let o = Options::from_map(&map(&[("settings", "4"), ("engine", "1"), ("pitch", "0"), ("format", "1")]));
        assert_eq!((o.engine, o.pitch, o.format), (1, 0, 1));
        // Rubber Band, no longer listed
        assert_eq!(Options::from_map(&map(&[("settings", "4"), ("engine", "3")])).engine, 1);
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
        assert_eq!(SettingsFile::load(path, true).1.bit_depth, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn settings_round_trip() {
        let dir = std::env::temp_dir().join("lls_ui_test_roundtrip");
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("sub").join("s.txt");
        let (file, first) = SettingsFile::load(path.clone(), true);
        assert_eq!(first, Options::default());
        let o = Options {
            mode: 1,
            ref_file: "C:\\a b\\ref.mka".into(),
            src_file: "dub.mkv".into(),
            out_file: "o.wav".into(),
            ref_track: Some(1),
            src_track: Some(0),
            batch_track: [None, Some(Sig { language: "por".into(), codec: "ac3".into(), channels: 6, title: "dob".into() })],
            ref_dir: "r".into(),
            src_dir: "s".into(),
            out_dir: "o".into(),
            jobs: 4,
            pitch: 0,
            engine: 2,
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
        assert_eq!(SettingsFile::load(path.clone(), true).1, o);
        assert_eq!(SettingsFile::load(path.clone(), false).1, o); // what is saved stays
        let new = SettingsFile::load(path.with_extension("none"), false).1;
        assert_eq!((new.engine, new.fill), (1, 2));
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
        let (file, o) = SettingsFile::load(path.clone(), true);
        assert_eq!(o, Options::default());
        assert!(!file.save(&Options { mode: 1, ..Options::default() }).unwrap());
        assert_eq!(std::fs::read(&path).unwrap(), b"mode=1\n\xff\xfe\n");
        // a folder where the file should be
        let as_dir = dir.join("d");
        std::fs::create_dir_all(&as_dir).unwrap();
        let (file, _) = SettingsFile::load(as_dir.clone(), true);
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
        let (file, o) = SettingsFile::load(link.clone(), true);
        assert_eq!(o.mode, 1);
        assert!(file.save(&Options { mode: 0, ..o }).unwrap());
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert!(std::fs::read_to_string(&real).unwrap().contains("mode=0"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_paths_are_named() {
        let (a, b) = (|| "a".to_string(), || " ".to_string());
        let one = |r, s| missing(&Options { ref_file: r, src_file: s, ..Options::default() });
        assert_eq!([one(b(), b()), one(b(), a()), one(a(), b()), one(a(), a())], [Some("need-files"), Some("need-ref"), Some("need-dub"), None]);
        let all = |r, o| missing(&Options { mode: 1, ref_dir: r, out_dir: o, ..Options::default() });
        assert_eq!([all(b(), b()), all(b(), a()), all(a(), b()), all(a(), a())], [Some("need-folders"), Some("need-ref-dir"), Some("need-out-dir"), None]);
        assert!(lacks("need-out-dir", Field::OutDir) && !lacks("need-out-dir", Field::RefDir) && !lacks("need-folders", Field::SrcDir));
        assert!(Field::ALL.iter().all(|f| !lacks("ready", *f)));
    }

    #[test]
    fn args_of_one_episode() {
        assert_eq!(build_args(&Options::default()).unwrap_err(), "need-files");
        let o = Options { ref_file: p("ref.mka"), src_file: p("ep1.mkv"), ..Options::default() };
        let (a, report, out_dir) = build_args(&o).unwrap();
        let (r, s) = (abs(&p("ref.mka")), abs(&p("ep1.mkv")));
        let out = default_output(&s, "flac");
        let rep = format!("{}.html", Path::new(&out).with_extension("").display());
        let want: Vec<String> = ["sync", "--ref", &r, "--src", &s, "-o", &out, "--report", &rep, "--progress", "--pitch", "auto", "--speed", "auto", "--fill", "me"]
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

    /// Four episodes: the dub is POR AC3 in 1 (alone), 2 (second, after an ENG), 3 (EAC3 instead, after
    /// a commentary) and missing in 4; the reference has its ENG first everywhere.
    fn listing() -> Listing {
        let mut out = String::from("W\twarning\n");
        let src = [
            vec!["0\t1\tpor\tac3\t6\t5.1(side)\tDobragem"],
            vec!["0\t0\teng\tac3\t6\t5.1(side)\t", "1\t1\tpor\tac3\t6\t5.1(side)\tDobragem"],
            vec!["0\t0\tpor\taac\t2\tstereo\tComentario", "1\t1\tpor\teac3\t6\t5.1(side)\tDobragem"],
            vec!["0\t1\teng\tac3\t6\t5.1(side)\t", "1\t0\tjpn\tac3\t2\tstereo\t"],
        ];
        for (n, tracks) in src.iter().enumerate() {
            out += &format!("E\t{n}\ts1e{n}\tD:\\r\\{n}.mkv\tD:\\s\\{n}.mkv\t\t{}\n", if n == 3 { "boom" } else { "" });
            out += &format!("T\t{n}\tref\t0\t1\teng\tac3\t6\t5.1(side)\tMain\n");
            for t in tracks {
                out += &format!("T\t{n}\tsrc\t{t}\n");
            }
        }
        out += "C\tref\t4\teng\tac3\t6\t5.1(side)\tMain\t0:1,0:1,0:1,0:1\n";
        out += "C\tsrc\t2\tpor\tac3\t6\t5.1(side)\tDobragem\t0:1,1:1,1:0,0:0\n";
        out += "C\tsrc\t1\teng\tac3\t6\t5.1(side)\t\t0:0,0:1,0:0,0:1\n";
        parse_listing(&out)
    }

    fn sig(l: &Listing, role: usize, i: usize) -> Option<Sig> {
        Some(Sig::of(&l.choices[role][i].track))
    }

    #[test]
    fn listing_parse_and_labels() {
        let l = listing();
        assert_eq!((l.warnings.len(), l.episodes.len(), l.choices[0].len(), l.choices[1].len()), (1, 4, 1, 2));
        assert_eq!(l.episodes[1].files[1], "D:\\s\\1.mkv");
        assert_eq!((l.episodes[3].errors[0].as_str(), l.episodes[3].errors[1].as_str()), ("", "boom"));
        assert_eq!(l.episodes[2].tracks[1].len(), 2);
        assert_eq!(l.choices[1][0].picks, vec![(0, true), (1, true), (1, false), (0, false)]);
        assert_eq!(l.choice_label(1, 0), "POR, AC3, 5.1, Dobragem (2/4)");
        assert_eq!(l.choice_label(1, 1), "ENG, AC3, 5.1 (1/4)");
        assert!(l.has_choice(1) && !l.has_choice(0));
        assert_eq!(parse_listing("garbage\nT\tx\tref\t1\n\n"), Listing::default());
    }

    #[test]
    fn folder_checks_and_map() {
        let l = listing();
        let (none, por) = ([None, None], [None, sig(&l, 1, 0)]);
        let mut over = Overrides::new();
        // POR AC3 chosen: episodes 3 and 4 are not exact (the EAC3 after a commentary / no POR: the automatic pick)
        let rows = l.check_rows(&por, &over);
        assert_eq!(rows.iter().map(|r| (r.ep, r.role, r.pick)).collect::<Vec<_>>(), [(2, 1, 1), (3, 1, 0)]);
        assert_eq!(rows[0].tracks.len(), 2);
        // a hand pick changes the row's pick, and stays listed even when exact
        let kind = Sig::of(&l.episodes[1].tracks[1][0]);
        over.insert((1, l.episodes[1].files[1].clone()), (0, kind.clone()));
        over.insert((1, l.episodes[2].files[1].clone()), (0, kind));
        let rows = l.check_rows(&por, &over);
        assert_eq!(rows.iter().map(|r| (r.ep, r.pick)).collect::<Vec<_>>(), [(1, 0), (2, 0), (3, 0)]);
        // a file that could not be probed (no tracks, an error) is listed with the error, even with Automatic
        let mut bad = l.clone();
        bad.episodes[0].tracks[1].clear();
        bad.episodes[0].errors[1] = "broken".into();
        let rows = bad.check_rows(&none, &Overrides::new());
        assert_eq!((rows[0].ep, rows[0].role, rows[0].error.as_str()), (0, 1, "broken"));
        assert!(rows[0].tracks.is_empty());
        // both files of a pair bad: each role has its own error
        bad.episodes[0].tracks[0].clear();
        bad.episodes[0].errors[0] = "other".into();
        let rows: Vec<_> = bad.check_rows(&none, &Overrides::new()).into_iter().filter(|r| r.ep == 0).map(|r| (r.role, r.error)).collect();
        assert_eq!(rows, [(0, "other".to_string()), (1, "broken".to_string())]);
        // Automatic: the most common automatic kind is POR AC3; the EAC3 one and the ENG one differ
        let rows = l.check_rows(&none, &Overrides::new());
        assert_eq!(rows.iter().map(|r| (r.ep, r.role)).collect::<Vec<_>>(), [(2, 1), (3, 1)]);
    }

    #[test]
    fn the_track_map_needs_no_listing() {
        let l = listing();
        let (none, por) = ([None, None], [None, sig(&l, 1, 0)]);
        assert!(track_map(&none, &Overrides::new()).is_none());
        // a kind alone
        assert_eq!(
            track_map(&por, &Overrides::new()).unwrap(),
            "{\"ref\": {\"kind\": null, \"files\": {}}, \"src\": {\"kind\": [\"por\", \"ac3\", 6, \"dobragem\"], \"files\": {}}}"
        );
        // hand picks alone (a path with a backslash and a quote)
        let mut over = Overrides::new();
        over.insert((0, "D:\\r\\a\"b.mkv".into()), (1, Sig::of(&l.episodes[0].tracks[0][0])));
        let m = track_map(&none, &over).unwrap();
        assert!(m.contains("\"kind\": null, \"files\": {\"D:\\\\r\\\\a\\\"b.mkv\": {\"aidx\": 1, \"kind\": [\"eng\", \"ac3\", 6, \"main\"]}}"), "{m}");
        assert!(m.ends_with("\"src\": {\"kind\": null, \"files\": {}}}"));
    }

    #[test]
    fn folder_choice_in_settings() {
        let l = listing();
        let mut o = Options { batch_track: [None, sig(&l, 1, 0)], ..Options::default() };
        assert!(o.to_text().contains("batch-ref-track=auto\nbatch-src-track=por\tac3\t6\tdobragem\n"));
        let back = Options::from_map(&map(&[("batch-src-track", "por\tac3\t6\tdobragem"), ("batch-ref-track", "x")]));
        assert_eq!(back.batch_track, o.batch_track);
        // a kind no file has exactly stays chosen and is sent; the listing shows no guessed picks for it
        let none_has = Sig { language: "fra".into(), ..o.batch_track[1].clone().unwrap() };
        o.batch_track[0] = Some(none_has.clone());
        assert!(l.choice_of(0, &none_has).is_none());
        assert!(l.check_rows(&o.batch_track, &Overrides::new()).iter().all(|r| r.role != 0));
        let m = track_map(&o.batch_track, &Overrides::new()).unwrap();
        assert!(m.starts_with("{\"ref\": {\"kind\": [\"fra\", \"ac3\", 6, \"dobragem\"]"), "{m}");
        // ... and a hand pick of that role still shows, with its own track
        let mut over = Overrides::new();
        over.insert((0, l.episodes[1].files[0].clone()), (0, Sig::of(&l.episodes[1].tracks[0][0])));
        assert_eq!(l.check_rows(&o.batch_track, &over).iter().filter(|r| r.role == 0).map(|r| r.ep).collect::<Vec<_>>(), [1]);
        assert!(show_folder_row(Some(&l), 1, false, false) && !show_folder_row(Some(&l), 0, false, false));
        assert!(show_folder_row(None, 0, true, false) && !show_folder_row(None, 0, true, true) && !show_folder_row(None, 0, false, false));
        // the command line of a folder run does not change
        let f = Options { mode: 1, ref_dir: p("refs"), out_dir: p("out"), ..Options::default() };
        let g = Options { batch_track: [None, sig(&l, 1, 0)], ..f.clone() };
        assert_eq!(build_args(&f).unwrap().0, build_args(&g).unwrap().0);
    }
}
