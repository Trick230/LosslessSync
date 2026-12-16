// LosslessSync's native window. It holds no sync logic: it turns the chosen files and options
// into an `lls sync` or `lls batch` command line with `--progress`, runs it, and shows the
// `@progress FRACTION LABEL` lines and the log. Cancel kills the whole process tree.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::cell::Cell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

slint::include_modules!();

const PITCH: [&str; 2] = ["keep", "resample"];
// engines by name (no silent fallback), so the window says what runs; index 0 is the default
const ENGINE: [&str; 4] = ["stems", "signalsmith", "wsola", "rubberband"];
/// Frame rates of the speed choices as exact fractions; index 0 is 23.976 (the window's 0 is Automatic).
const RATES: [(u64, u64); 3] = [(24000, 1001), (24, 1), (25, 1)];
const BIT_DEPTH: [&str; 3] = ["16", "24", "32f"];
/// Hz of the sample rate choices; index 0 keeps the dub's.
const SAMPLE_RATE: [u32; 4] = [0, 44100, 48000, 96000];
// the default first; saved as `missing` (the older `fill` key had silence, ref, me)
const FILL: [&str; 3] = ["me", "ref", "silence"];
const FORMAT: [&str; 2] = ["flac", "wav"];
/// The window's languages: the folder in lang/ ("en": the texts in app.slint) and its own name.
/// English is the default whatever the system's language; the choice is saved.
const LANGUAGES: [(&str, &str); 24] = [
    ("en", "English"), ("id", "Bahasa Indonesia"), ("cs", "Čeština"), ("de", "Deutsch"),
    ("es", "Español"), ("fr", "Français"), ("it", "Italiano"), ("hu", "Magyar"),
    ("nl", "Nederlands"), ("pl", "Polski"), ("pt_BR", "Português (Brasil)"),
    ("pt_PT", "Português (Portugal)"), ("ro", "Română"), ("sv", "Svenska"),
    ("vi", "Tiếng Việt"), ("tr", "Türkçe"), ("el", "Ελληνικά"), ("ru", "Русский"),
    ("uk", "Українська"), ("ar", "العربية"), ("hi", "हिन्दी"), ("ja", "日本語"),
    ("ko", "한국어"), ("zh_CN", "简体中文"),
];
const LOG_MAX: usize = 400_000; // characters of log kept (the status line reads it)
const LOG_SHOWN: usize = 300; // lines the window gets

/// What the worker threads report; the UI timer copies it into the window.
#[derive(Default)]
struct Run {
    child: Option<Child>,
    pid: Option<u32>,
    running: bool,
    cancelled: bool,
    progress: f32,
    stage: String,   // the pipeline's stage key (worded in app.slint)
    episode: String, // batch: the episode it is at
    log: String,
    dirty: bool,
    log_dirty: bool,
    finished: Option<(bool, &'static str, String, i32)>, // (report written, state, detail, seconds)
    started: Option<Instant>,
    report_before: Option<SystemTime>, // the report's time before the run, if it existed
    report: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    tmp: Option<PathBuf>, // the run's --tmp: removed when it ends (a killed run leaves GBs)
    batch: bool,
}

/// The repo: LLS_ROOT, else the first folder above this executable (or the current one) that
/// holds tools/lls.py.
fn repo_root() -> PathBuf {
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

fn platform() -> &'static str {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "aarch64") => "windows-arm64",
        ("windows", _) => "windows-x64",
        (_, "aarch64") => "linux-arm64",
        _ => "linux-x64",
    }
}

fn local(root: &Path) -> PathBuf {
    root.join(".lls").join(platform())
}

fn stems_ready(root: &Path) -> bool {
    let sep = local(root).join("venv-sep");
    sep.join("Scripts").join("python.exe").is_file() || sep.join("bin").join("python").is_file()
}

/// The command that runs `lls ARGS`: on Windows uv directly (as lls.cmd does, without cmd's
/// quoting), elsewhere the lls script. None: `lls setup` was not run here.
fn lls_command(root: &Path, args: &[String]) -> Option<Command> {
    let mut cmd;
    if cfg!(windows) {
        let l = local(root);
        let uv = l.join("bin").join("uv.exe");
        if !uv.is_file() {
            return None;
        }
        cmd = Command::new(uv);
        cmd.args(["run", "-q", "--no-project", "--python", "3.14"])
            .arg(root.join("tools").join("lls.py"))
            .env("UV_CACHE_DIR", l.join("cache").join("uv"))
            .env("UV_PYTHON_INSTALL_DIR", l.join("python"))
            .env("UV_PYTHON_PREFERENCE", "only-managed")
            .env("UV_PYTHON_INSTALL_BIN", "0")
            .env_remove("PSModulePath");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
        }
    } else {
        cmd = Command::new(root.join("lls"));
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0); // its own group, so Cancel reaches every child
        }
    }
    cmd.args(args)
        .current_dir(root)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    Some(cmd)
}

fn kill_tree(pid: u32, hard: bool) {
    let pid = pid.to_string();
    if cfg!(windows) {
        let mut k = Command::new("taskkill");
        k.args(["/T", "/F", "/PID", &pid]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            k.creation_flags(0x0800_0000);
        }
        let _ = k.status();
    } else {
        let sig = if hard { "-TERM" } else { "-INT" };
        let _ = Command::new("kill").args([sig, "--", &format!("-{pid}")]).status();
    }
}

/// Cancel: on Linux an interrupt first, so Python cleans up; the hard kill after 5 s if it
/// still runs (on Windows at once: taskkill /F; the run's tmp folder is removed anyway).
fn cancel_run(run: &Arc<Mutex<Run>>) {
    let pid = {
        let mut r = run.lock().unwrap();
        r.cancelled = true;
        r.pid
    };
    let Some(pid) = pid else { return };
    kill_tree(pid, cfg!(windows));
    if !cfg!(windows) {
        let run = run.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(5));
            if run.lock().unwrap().running {
                kill_tree(pid, true);
            }
        });
    }
}

fn abs(p: &str) -> String {
    std::path::absolute(p.trim()).map(|a| a.to_string_lossy().into_owned()).unwrap_or_else(|_| p.trim().to_string())
}

fn open_path(p: &Path) {
    let r = if cfg!(windows) {
        let mut c = Command::new("explorer");
        c.arg(p);
        c.spawn()
    } else {
        Command::new("xdg-open").arg(p).spawn()
    };
    if let Err(e) = r {
        eprintln!("cannot open {}: {e}", p.display());
    }
}

/// .lls/ui-settings.txt; LLS_UI_SETTINGS names another file (automated checks).
fn settings_path(root: &Path) -> PathBuf {
    if let Some(p) = std::env::var_os("LLS_UI_SETTINGS") {
        return PathBuf::from(p);
    }
    root.join(".lls").join("ui-settings.txt")
}

fn load_settings(root: &Path) -> HashMap<String, String> {
    std::fs::read_to_string(settings_path(root))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect()
}

fn save_settings(root: &Path, w: &AppWindow) {
    let s = [
        ("language", pick_language(w.get_language()).to_string()),
        ("mode", w.get_mode().to_string()),
        ("ref-file", w.get_ref_file().to_string()),
        ("src-file", w.get_src_file().to_string()),
        ("out-file", w.get_out_file().to_string()),
        ("ref-dir", w.get_ref_dir().to_string()),
        ("src-dir", w.get_src_dir().to_string()),
        ("out-dir", w.get_out_dir().to_string()),
        ("jobs", w.get_jobs().to_string()),
        ("pitch", w.get_pitch().to_string()),
        ("engine", w.get_engine().to_string()),
        ("ref-speed", w.get_ref_speed().to_string()),
        ("dub-speed", w.get_dub_speed().to_string()),
        ("missing", w.get_fill().to_string()),
        ("format", w.get_format().to_string()),
        ("bit-depth", w.get_bit_depth().to_string()),
        ("sample-rate", w.get_sample_rate().to_string()),
        ("loudness", w.get_loudness().to_string()),
        ("verify-deep", w.get_verify_deep().to_string()),
        ("enhance", w.get_enhance().to_string()),
        ("stem-cache", w.get_stem_cache().to_string()),
        ("stem-cache-gb", w.get_stem_cache_gb().to_string()),
        ("theme", w.get_theme().to_string()),
        ("settings", "4".to_string()),
    ];
    let text: String = s.iter().map(|(k, v)| format!("{k}={}\n", v.replace('\n', " "))).collect();
    let _ = std::fs::create_dir_all(root.join(".lls"));
    let _ = std::fs::write(settings_path(root), text);
}

fn apply_settings(w: &AppWindow, s: &HashMap<String, String>) {
    let int = |k: &str, max: i32| s.get(k).and_then(|v| v.parse::<i32>().ok()).filter(|v| (0..max).contains(v));
    let boolean = |k: &str| s.get(k).map(|v| v == "true");
    let text = |k: &str| s.get(k).map(|v| slint::SharedString::from(v.as_str()));
    let lang = s.get("language").and_then(|v| LANGUAGES.iter().position(|(c, _)| c == v)).unwrap_or(0);
    w.set_language(lang as i32);
    if let Some(v) = int("mode", 2) { w.set_mode(v) }
    if let Some(v) = text("ref-file") { w.set_ref_file(v) }
    if let Some(v) = text("src-file") { w.set_src_file(v) }
    if let Some(v) = text("out-file") { w.set_out_file(v) }
    if let Some(v) = text("ref-dir") { w.set_ref_dir(v) }
    if let Some(v) = text("src-dir") { w.set_src_dir(v) }
    if let Some(v) = text("out-dir") { w.set_out_dir(v) }
    if let Some(v) = int("jobs", 9).filter(|v| *v >= 1) { w.set_jobs(v) }
    // before `settings=3`: more formats, a speed list, an automatic pitch and an MKV switch
    if s.get("settings").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0) < 3 {
        let old = |k: &str| s.get(k).and_then(|v| v.parse::<i32>().ok());
        if let Some(f) = old("format") {
            w.set_format(if f >= 2 { 0 } else { f.max(0) });
            let o = w.get_out_file().to_string();
            if f >= 2 && !o.trim().is_empty() {
                w.set_out_file(Path::new(&o).with_extension(ext(&w)).to_string_lossy().into_owned().into());
            }
        }
        if let Some(p) = old("pitch") {
            w.set_pitch(i32::from(p != 1));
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
            w.set_ref_speed(r);
            w.set_dub_speed(d);
        }
    } else {
        if let Some(v) = int("pitch", PITCH.len() as i32) { w.set_pitch(v) }
        if let Some(v) = int("format", FORMAT.len() as i32) { w.set_format(v) }
    }
    if let Some(v) = int("engine", ENGINE.len() as i32) {
        // before `settings=4` the list was signalsmith, stems, ...: both now start on stems
        let old = s.get("settings").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0) < 4;
        w.set_engine(if old { [0, 0, 2, 3][v as usize] } else { v })
    }
    if let Some(v) = int("ref-speed", RATES.len() as i32 + 1) { w.set_ref_speed(v) }
    if let Some(v) = int("dub-speed", RATES.len() as i32 + 1) { w.set_dub_speed(v) }
    if let Some(v) = int("missing", FILL.len() as i32) {
        w.set_fill(v)
    } else if let Some(v) = int("fill", FILL.len() as i32) {
        w.set_fill([2, 1, 0][v as usize])
    }
    if let Some(v) = int("bit-depth", BIT_DEPTH.len() as i32) { w.set_bit_depth(v) }
    if let Some(v) = int("sample-rate", SAMPLE_RATE.len() as i32) { w.set_sample_rate(v) }
    if let Some(v) = boolean("loudness") { w.set_loudness(v) }
    if let Some(v) = boolean("verify-deep") { w.set_verify_deep(v) }
    if let Some(v) = boolean("enhance") { w.set_enhance(v) }
    if let Some(v) = boolean("stem-cache") { w.set_stem_cache(v) }
    if let Some(v) = int("stem-cache-gb", 1001).filter(|v| *v >= 1) { w.set_stem_cache_gb(v) }
    if let Some(v) = int("theme", 3) { w.set_theme(v) }
    // settings from before `settings=2` stored the default output path (of a dub that may be
    // gone since); empty now means "next to the dub": clear a "_synced" one, once
    if !s.contains_key("settings") {
        let o = w.get_out_file().to_string();
        let stem = Path::new(o.trim()).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
        if stem.ends_with("_synced") {
            w.set_out_file("".into());
        }
    }
}

/// True when LLS_UI_SCHEME forces light or dark (automated checks): it wins over the setting.
fn scheme_forced() -> bool {
    matches!(std::env::var("LLS_UI_SCHEME").as_deref(), Ok("light") | Ok("dark"))
}

/// Light or dark from the setting; 0 (system) follows the OS theme read from the winit window.
/// Palette is never written at startup for 0: its system binding stays live until the user
/// picks light or dark; switching back to 0 sets the live OS scheme and on_winit_window_event
/// keeps it current.
fn apply_theme(w: &AppWindow) {
    use slint::language::ColorScheme;
    use slint::winit_030::{winit::window::Theme, WinitWindowAccessor};
    if scheme_forced() {
        return;
    }
    let choice = w.get_theme();
    let want = match choice {
        1 => Some(Theme::Light),
        2 => Some(Theme::Dark),
        _ => None,
    };
    let _ = w.window().with_winit_window(|ww| ww.set_theme(want));
    let theme = want.or_else(|| w.window().with_winit_window(|ww| ww.theme()).flatten());
    if let Some(t) = theme {
        let s = if t == Theme::Dark { ColorScheme::Dark } else { ColorScheme::Light };
        w.global::<Palette>().set_color_scheme(s);
    }
}

/// The stem cache folder (see losslesssync/stretch/stems.py).
fn cache_dir(root: &Path) -> PathBuf {
    root.join(".lls").join("stem-cache")
}

/// `<64 lowercase hex>.flac`: what the stem cache stores (losslesssync/stretch/stem_cache.py).
fn is_cache_file(name: &str) -> bool {
    name.strip_suffix(".flac")
        .is_some_and(|k| k.len() == 64 && k.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

/// Sets the Settings page's cache size and whether the Clear cache button has anything to delete.
fn refresh_cache(w: &AppWindow, root: &Path) {
    let (mut total, mut any) = (0u64, false);
    if root.join("tools").join("lls.py").is_file() {
        if let Ok(rd) = std::fs::read_dir(cache_dir(root)) {
            for e in rd.flatten() {
                if !e.file_name().to_str().is_some_and(is_cache_file) {
                    continue;
                }
                if let Ok(m) = e.metadata() {
                    if m.is_file() {
                        total += m.len();
                        any = true;
                    }
                }
            }
        }
    }
    w.set_cache_used(format!("{:.1}", total as f64 / (1u64 << 30) as f64).into());
    w.set_cache_has_entries(any);
}

fn pick_language(i: i32) -> &'static str {
    LANGUAGES[i.clamp(0, LANGUAGES.len() as i32 - 1) as usize].0
}

/// Words the window in the chosen language. Always called: left alone, Slint follows the system.
fn apply_language(w: &AppWindow) {
    if let Err(e) = slint::select_bundled_translation(pick_language(w.get_language())) {
        eprintln!("language: {e}");
    }
    // one family for the whole window (elsewhere the system default); Segoe UI (Variable Text when installed) has no
    // Chinese, and the fallback would pick a Japanese font that lacks simplified characters
    #[cfg(windows)]
    w.set_ui_font(if pick_language(w.get_language()) == "zh_CN" {
        "Microsoft YaHei UI"
    } else if Path::new(&std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".into())).join("Fonts").join("SegUIVar.ttf").exists() {
        "Segoe UI Variable Text"
    } else {
        "Segoe UI"
    }.into());
}

fn modified(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

fn set_state(w: &AppWindow, state: &str, detail: &str) {
    w.set_state(state.into());
    w.set_detail(detail.into());
}

fn ext(w: &AppWindow) -> &'static str {
    FORMAT[w.get_format().clamp(0, FORMAT.len() as i32 - 1) as usize]
}

fn pick(table: &[&'static str], i: i32) -> &'static str {
    table[i.clamp(0, table.len() as i32 - 1) as usize]
}

/// A pasted "Copy as path" value without its quotes; anything else unchanged.
fn clean_path(p: &str) -> &str {
    let t = p.trim();
    if t.chars().count() >= 2 && t.starts_with('"') && t.ends_with('"') {
        t[1..t.len() - 1].trim()
    } else {
        p
    }
}

/// `name_synced.EXT` next to the source.
fn default_output(src: &str, ext: &str) -> String {
    let p = Path::new(src);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    p.with_file_name(format!("{stem}_synced.{ext}")).to_string_lossy().into_owned()
}

/// `..` and `.` folded away without touching the disk.
fn lexical(p: &Path) -> PathBuf {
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
fn resolved(p: &str) -> PathBuf {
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
fn same_path(a: &str, b: &str) -> bool {
    let (a, b) = (resolved(a).to_string_lossy().into_owned(), resolved(b).to_string_lossy().into_owned());
    if cfg!(windows) {
        a.replace('/', "\\").to_lowercase() == b.replace('/', "\\").to_lowercase()
    } else {
        a == b
    }
}

/// What a one-episode run writes, from the absolute reference, dub and output: the output and
/// the report. Neither may be the reference or the dub (Err: the state that says so).
fn plan_outputs(r: &str, s: &str, o: &str) -> Result<(String, PathBuf), &'static str> {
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
fn speed_arg(r: i32, d: i32) -> String {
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

/// The lls arguments for the window's state, the report it will write and the output folder;
/// Err: the state that says what is missing.
fn build_args(w: &AppWindow) -> Result<(Vec<String>, PathBuf, PathBuf), &'static str> {
    let mut a: Vec<String> = vec![];
    let (report, out_dir);
    let flac;
    if w.get_mode() == 0 {
        let (r, s, o) = (w.get_ref_file().to_string(), w.get_src_file().to_string(), w.get_out_file().to_string());
        if r.trim().is_empty() || s.trim().is_empty() {
            return Err("need-files");
        }
        let (r, s) = (abs(&r), abs(&s));
        let o = if o.trim().is_empty() { default_output(&s, ext(w)) } else { abs(&o) };
        let (o, rep) = plan_outputs(&r, &s, &o)?;
        report = rep;
        out_dir = Path::new(&o).parent().map(Path::to_path_buf).unwrap_or_default();
        flac = Path::new(&o).extension().is_some_and(|e| e.eq_ignore_ascii_case("flac") || e.eq_ignore_ascii_case("mka"));
        a.extend(["sync".into(), "--ref".into(), r, "--src".into(), s, "-o".into(), o]);
        a.extend(["--report".into(), report.to_string_lossy().into_owned()]);
    } else {
        let (r, s, o) = (w.get_ref_dir().to_string(), w.get_src_dir().to_string(), w.get_out_dir().to_string());
        if r.trim().is_empty() || o.trim().is_empty() {
            return Err("need-folders");
        }
        let (r, o) = (abs(&r), abs(&o));
        let s = if s.trim().is_empty() { s } else { abs(&s) };
        out_dir = PathBuf::from(&o);
        report = out_dir.join("index.html");
        flac = w.get_format() == 0;
        a.extend(["batch".into(), "--ref-dir".into(), r]);
        if !s.trim().is_empty() {
            a.extend(["--src-dir".into(), s]);
        }
        a.extend(["--out-dir".into(), o, "--format".into(), ext(w).into(), "-j".into(), w.get_jobs().max(1).to_string()]);
    }
    a.extend(["--progress".into(), "--pitch".into(), pick(&PITCH, w.get_pitch()).into()]);
    let keep = w.get_pitch() == 0; // the engine only matters when the pitch is kept
    let engine = pick(&ENGINE, w.get_engine());
    if keep {
        a.extend(["--keep-engine".into(), engine.into()]);
    }
    a.extend(["--speed".into(), speed_arg(w.get_ref_speed(), w.get_dub_speed())]);
    // 32-bit float is WAV only: FLAC gets 24
    let depth = if flac && w.get_bit_depth() > 1 { 1 } else { w.get_bit_depth() };
    if depth != 1 {
        a.extend(["--bit-depth".into(), pick(&BIT_DEPTH, depth).into()]);
    }
    if w.get_sample_rate() > 0 {
        a.extend(["--sample-rate".into(), SAMPLE_RATE[(w.get_sample_rate() as usize).min(SAMPLE_RATE.len() - 1)].to_string()]);
    }
    a.extend(["--fill".into(), pick(&FILL, w.get_fill()).into()]);
    if !w.get_loudness() {
        a.push("--no-match-loudness".into());
    }
    if keep && engine == "stems" && w.get_verify_deep() {
        a.push("--verify-deep".into());
    }
    if w.get_enhance() {
        a.push("--enhance".into());
    }
    if !w.get_stem_cache() {
        a.extend(["--stem-cache".into(), "0".into()]);
    } else if w.get_stem_cache_gb() != 10 {
        a.extend(["--stem-cache".into(), w.get_stem_cache_gb().to_string()]);
    }
    Ok((a, report, out_dir))
}

fn push_log(run: &Mutex<Run>, line: &str) {
    let mut r = run.lock().unwrap();
    r.log.push_str(line);
    r.log.push('\n');
    r.log_dirty = true;
    if r.log.len() > LOG_MAX {
        let cut = r.log.len() - LOG_MAX * 3 / 4;
        let cut = (cut..r.log.len()).find(|i| r.log.is_char_boundary(*i)).unwrap_or(cut);
        r.log.drain(..cut);
    }
    r.dirty = true;
}

fn reader<R: Read + Send + 'static>(pipe: R, run: Arc<Mutex<Run>>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut rd = BufReader::new(pipe);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match rd.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            // ffmpeg, OEM code pages: not always UTF-8; a bad byte must not stop the reading
            let line = String::from_utf8_lossy(&buf);
            let line = line.trim_end_matches(['\r', '\n']);
            if let Some(rest) = line.strip_prefix("@progress ") {
                let (f, label) = rest.split_once(' ').unwrap_or((rest, ""));
                let mut r = run.lock().unwrap();
                if let Ok(f) = f.parse::<f32>() {
                    r.progress = f.clamp(0.0, 1.0);
                }
                // "anchors", or in a batch "s1e1 anchors"
                let (episode, stage) = label.rsplit_once(' ').unwrap_or(("", label));
                (r.episode, r.stage) = (episode.to_string(), stage.to_string());
                r.dirty = true;
            } else {
                push_log(&run, line);
            }
        }
    })
}

fn start(w: &AppWindow, root: &Path, run: &Arc<Mutex<Run>>) {
    w.set_progress(0.0);
    w.set_stage("start".into());
    w.set_episode("".into());
    w.set_seconds(0);
    w.set_report_ready(false);
    let (mut args, report, out_dir) = match build_args(w) {
        Ok(x) => x,
        Err(state) => {
            set_state(w, state, "");
            return;
        }
    };
    save_settings(root, w);
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let tmp = out_dir.join(format!("losslesssync_ui_{stamp}"));
    if let Err(e) = std::fs::create_dir_all(&tmp) {
        set_state(w, "no-write", &format!("{}: {e}", out_dir.display()));
        return;
    }
    args.extend(["--tmp".into(), tmp.to_string_lossy().into_owned()]);
    let mut cmd = match lls_command(root, &args) {
        Some(c) => c,
        None => {
            let _ = std::fs::remove_dir(&tmp);
            set_state(w, "no-setup", &root.to_string_lossy());
            return;
        }
    };
    let report_before = modified(&report);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::remove_dir(&tmp);
            set_state(w, "no-start", &e.to_string());
            return;
        }
    };
    let pid = child.id();
    let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    {
        let mut r = run.lock().unwrap();
        *r = Run {
            child: Some(child),
            pid: Some(pid),
            running: true,
            progress: 0.0,
            stage: "start".into(),
            log: format!("$ lls {}\n", args.join(" ")),
            dirty: true,
            log_dirty: true,
            started: Some(Instant::now()),
            report_before,
            report: Some(report),
            out_dir: Some(out_dir),
            tmp: Some(tmp),
            batch: w.get_mode() != 0,
            ..Default::default()
        };
    }
    let t1 = reader(out, run.clone());
    let t2 = reader(err, run.clone());
    let run2 = run.clone();
    std::thread::spawn(move || {
        let _ = t1.join();
        let _ = t2.join();
        let child = run2.lock().unwrap().child.take(); // wait without holding the lock
        let status = child.map(|mut c| c.wait());
        let (tmp, secs) = {
            let mut r = run2.lock().unwrap();
            r.pid = None;
            (r.tmp.take(), r.started.map(|s| s.elapsed().as_secs() as i32).unwrap_or(0))
        };
        if let Some(tmp) = tmp {
            // a killed process may hold its files a moment longer (Windows)
            for _ in 0..50 {
                if std::fs::remove_dir_all(&tmp).is_ok() || !tmp.exists() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let mut r = run2.lock().unwrap();
        // a cancel that came after the process had already succeeded still counts as done
        let ok = matches!(status, Some(Ok(s)) if s.success());
        // written by this run: one an earlier run left there does not count
        let report_now = r.report.as_deref().and_then(modified);
        let report_exists = report_now.is_some() && report_now != r.report_before;
        // the engine's own summary or error line (English, as in the log), without its "[ 3.9s]"
        let line = |wanted: &dyn Fn(&str) -> bool| {
            let l = r.log.lines().rev().find(|l| wanted(l)).unwrap_or("").trim();
            l.strip_prefix('[').and_then(|x| x.split_once("s]")).map_or(l, |(_, x)| x.trim()).to_string()
        };
        let (state, detail) = if ok {
            ("done", line(&|l| l.contains(" ok,") || l.contains("windows measured")))
        } else if r.cancelled {
            ("cancelled", String::new())
        } else if r.batch && report_exists {
            ("errors", line(&|l| l.contains(" ok,")))
        } else {
            ("failed", line(&|l| !l.trim().is_empty()))
        };
        if ok {
            r.progress = 1.0;
        }
        r.finished = Some((report_exists, state, detail, secs));
        r.running = false;
        r.pid = None;
        r.dirty = true;
        r.log_dirty = true;
    });
    set_state(w, "running", "");
    w.set_run_batch(w.get_mode() != 0);
    w.set_running(true);
}

/// Resizes the window's height to what its content needs (wanted-height), unless the user chose
/// another height, and keeps it above the bottom of the screen. While maximized, minimized or
/// fullscreen it only notes that a fit is pending: the timer in main() retries.
fn fit_window(w: &AppWindow, fitted: &Cell<(f32, f32)>, pending: &Cell<bool>) {
    let win = w.window();
    if win.is_maximized() || win.is_minimized() || win.is_fullscreen() {
        pending.set(true);
        return;
    }
    let size = win.size();
    // not on screen yet (0x0): a size set now is lost, and the guard below would then take the
    // window's first height for one the user chose; the timer in main() retries
    if size.width == 0 || size.height == 0 {
        pending.set(true);
        return;
    }
    pending.set(false);
    let scale = win.scale_factor();
    let (width, height) = (size.width as f32 / scale, size.height as f32 / scale);
    let (last, before) = fitted.get();
    // the size may not have caught up with the last fit yet: both heights count as ours
    if last > 0.0 && (height - last).abs() > 1.5 && (height - before).abs() > 1.5 {
        return;
    }
    let mut target = w.get_wanted_height();
    // the screen's bottom (the monitor's, less a taskbar's worth): move the window up, then shrink
    use slint::winit_030::WinitWindowAccessor;
    let screen = win.with_winit_window(|ww| {
        let m = ww.current_monitor()?;
        let top = ww.outer_position().ok()?.y;
        let deco = ww.outer_size().height as i32 - ww.inner_size().height as i32;
        Some((m.position().y, m.position().y + m.size().height as i32 - (48.0 * scale) as i32, top, deco))
    });
    if let Some(Some((screen_top, bottom, top, deco))) = screen {
        let need = top + deco + (target * scale) as i32;
        if need > bottom {
            let new_top = (top - (need - bottom)).max(screen_top);
            if new_top != top {
                let x = win.position().x;
                win.set_position(slint::PhysicalPosition::new(x, new_top));
            }
            let room = (bottom - new_top - deco) as f32 / scale;
            target = target.min(room).max(300.0);
        }
    }
    fitted.set((target, height));
    win.set_size(slint::LogicalSize::new(width, target));
}

fn main() -> Result<(), slint::PlatformError> {
    let root = repo_root();
    // the software renderer: OpenGL (femtovg) showed broken frames while fit() resizes the
    // window; SLINT_BACKEND still picks another one
    if std::env::var_os("SLINT_BACKEND").is_none() {
        slint::BackendSelector::new().backend_name("winit".into()).renderer_name("software".into()).select()?;
    }
    let w = AppWindow::new()?;
    let names: Vec<slint::SharedString> = LANGUAGES.iter().map(|(_, n)| (*n).into()).collect();
    w.set_languages(slint::ModelRc::new(slint::VecModel::from(names)));
    apply_settings(&w, &load_settings(&root));
    apply_language(&w);
    if w.get_theme() != 0 {
        apply_theme(&w);
    }
    {
        use slint::language::ColorScheme;
        use slint::winit_030::{winit, EventResult, WinitWindowAccessor};
        use winit::event::WindowEvent;
        let ww = w.as_weak();
        w.window().on_winit_window_event(move |_, ev| {
            if let (WindowEvent::ThemeChanged(t), Some(w)) = (ev, ww.upgrade()) {
                if w.get_theme() == 0 && !scheme_forced() {
                    let s = if *t == winit::window::Theme::Dark { ColorScheme::Dark } else { ColorScheme::Light };
                    w.global::<Palette>().set_color_scheme(s);
                }
            }
            EventResult::Propagate
        });
    }
    // the winit window exists only once shown: set the title bar theme then
    let title_theme = slint::Timer::default();
    if w.get_theme() != 0 {
        let ww = w.as_weak();
        title_theme.start(slint::TimerMode::SingleShot, Duration::from_millis(300), move || {
            if let Some(w) = ww.upgrade() {
                apply_theme(&w);
            }
        });
    }
    w.set_stems_ready(stems_ready(&root));
    let run = Arc::new(Mutex::new(Run::default()));

    let ww = w.as_weak();
    w.on_browse(move |which| {
        let w = ww.unwrap();
        let current = match which.as_str() {
            "ref-file" => w.get_ref_file(),
            "src-file" => w.get_src_file(),
            "out-file" => w.get_out_file(),
            "ref-dir" => w.get_ref_dir(),
            "src-dir" => w.get_src_dir(),
            _ => w.get_out_dir(),
        }
        .to_string();
        let mut d = rfd::FileDialog::new();
        // an empty output starts where the default one would go: next to the dub
        let current = if which.as_str() == "out-file" && current.trim().is_empty() && !w.get_src_file().trim().is_empty() {
            default_output(&abs(&w.get_src_file()), ext(&w))
        } else {
            current
        };
        let cur = Path::new(&current);
        let start_dir = if cur.is_dir() { Some(cur) } else { cur.parent().filter(|p| p.is_dir()) };
        if let Some(sd) = start_dir {
            d = d.set_directory(sd);
        }
        let media = ["mkv", "m2ts", "mka", "mp4", "ts", "flac", "wav", "ac3", "eac3", "dts", "thd", "aac", "m4a", "mp3", "opus"];
        let picked = match which.as_str() {
            "ref-file" | "src-file" => d
                .add_filter(w.get_filter_media(), &media)
                .add_filter(w.get_filter_all(), &["*"])
                .pick_file(),
            "out-file" => {
                let e = ext(&w);
                let name = cur.file_name().map_or_else(|| format!("synced.{e}"), |n| n.to_string_lossy().into_owned());
                d.add_filter(e.to_uppercase(), &[e]).set_file_name(name).save_file()
            }
            _ => d.pick_folder(),
        };
        let Some(p) = picked else { return };
        let p = p.to_string_lossy().into_owned();
        match which.as_str() {
            "ref-file" => w.set_ref_file(p.into()),
            "src-file" => {
                // another dub: its output is not the previous one's
                let old = w.get_src_file().to_string();
                if !old.trim().is_empty() && !same_path(&abs(&old), &abs(&p)) {
                    w.set_out_file("".into());
                }
                w.set_src_file(p.into());
            }
            "out-file" => {
                // the default name stays "next to the dub": nothing stored
                let src = w.get_src_file().to_string();
                if !src.trim().is_empty() && same_path(&abs(&p), &default_output(&abs(&src), ext(&w))) {
                    w.set_out_file("".into());
                } else {
                    w.set_out_file(p.into());
                }
            }
            "ref-dir" => w.set_ref_dir(p.into()),
            "src-dir" => w.set_src_dir(p.into()),
            _ => w.set_out_dir(p.into()),
        }
    });

    let ww = w.as_weak();
    w.on_format_changed(move || {
        let w = ww.unwrap();
        let o = w.get_out_file().to_string();
        if !o.trim().is_empty() {
            w.set_out_file(Path::new(&o).with_extension(ext(&w)).to_string_lossy().into_owned().into());
        }
    });

    w.global::<Util>().on_clean_path(|p| clean_path(p.as_str()).into());

    // heights fit() set last (now, before): a height the user chose is left alone
    let fitted = Rc::new(Cell::new((0.0f32, 0.0f32)));
    let pending = Rc::new(Cell::new(true)); // a fit waits (the first one; or while maximized)
    let (ww, f, pend) = (w.as_weak(), fitted.clone(), pending.clone());
    w.on_fit(move || {
        if let Some(w) = ww.upgrade() {
            fit_window(&w, &f, &pend);
        }
    });

    let (ww, rr) = (w.as_weak(), root.clone());
    w.on_language_changed(move || {
        let w = ww.unwrap();
        apply_language(&w);
        save_settings(&rr, &w);
    });

    let (ww, rr) = (w.as_weak(), root.clone());
    w.on_theme_changed(move || {
        let w = ww.unwrap();
        apply_theme(&w);
        save_settings(&rr, &w);
    });

    let (ww, rr) = (w.as_weak(), root.clone());
    w.on_settings_opened(move || {
        let w = ww.unwrap();
        refresh_cache(&w, &rr);
    });

    let (ww, rr, run2) = (w.as_weak(), root.clone(), run.clone());
    w.on_clear_cache(move || {
        let w = ww.unwrap();
        if !run2.lock().unwrap().running && rr.join("tools").join("lls.py").is_file() {
            if let Ok(rd) = std::fs::read_dir(cache_dir(&rr)) {
                for e in rd.flatten() {
                    let is_file = e.metadata().map(|m| m.is_file()).unwrap_or(false);
                    if is_file && e.file_name().to_str().is_some_and(is_cache_file) {
                        let _ = std::fs::remove_file(e.path());
                    }
                }
            }
        }
        refresh_cache(&w, &rr);
    });

    let (ww, rr, run2) = (w.as_weak(), root.clone(), run.clone());
    w.on_start(move || start(&ww.unwrap(), &rr, &run2));

    let run2 = run.clone();
    w.on_cancel(move || cancel_run(&run2));

    let run2 = run.clone();
    w.on_open_report(move || {
        if let Some(p) = run2.lock().unwrap().report.clone().filter(|p| p.is_file()) {
            open_path(&p);
        }
    });

    let run2 = run.clone();
    w.on_open_folder(move || {
        let dir = run2.lock().unwrap().out_dir.clone();
        if let Some(d) = dir.filter(|d| d.is_dir()) {
            open_path(&d);
        }
    });

    // the worker threads write into `run`; this copies it into the window 10 times a second
    let timer = slint::Timer::default();
    let (ww, run2, rr) = (w.as_weak(), run.clone(), root.clone());
    let mut log_shown = false;
    timer.start(slint::TimerMode::Repeated, Duration::from_millis(100), move || {
        let Some(w) = ww.upgrade() else { return };
        if pending.get() {
            fit_window(&w, &fitted, &pending); // waits again while maximized
        }
        let mut r = run2.lock().unwrap();
        // the log (up to 400k characters, word-wrapped) only when it is visible and changed
        let show = w.get_show_log();
        if show && (r.log_dirty || !log_shown) {
            // the window shows the end: its last lines are plenty
            let tail: Vec<&str> = r.log.lines().rev().take(LOG_SHOWN).collect();
            let tail: String = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
            w.set_log(tail.into());
            r.log_dirty = false;
        }
        log_shown = show;
        if !r.dirty {
            return;
        }
        r.dirty = false;
        w.set_progress(r.progress);
        if let Some((report_ready, state, detail, secs)) = r.finished.take() {
            w.set_seconds(secs);
            w.set_running(false);
            refresh_cache(&w, &rr);
            set_state(&w, state, &detail);
            w.set_report_ready(report_ready);
        } else if r.running {
            w.set_stage(r.stage.as_str().into());
            w.set_episode(r.episode.as_str().into());
            w.set_seconds(r.started.map(|s| s.elapsed().as_secs() as i32).unwrap_or(0));
        }
    });

    // automated checks: LLS_UI_SCHEME=light|dark instead of the system's
    match std::env::var("LLS_UI_SCHEME").as_deref() {
        Ok("light") => w.global::<Palette>().set_color_scheme(slint::language::ColorScheme::Light),
        Ok("dark") => w.global::<Palette>().set_color_scheme(slint::language::ColorScheme::Dark),
        _ => {}
    }
    // automated checks: LLS_UI_AUTOSTART=1 starts with the saved choices once the window is up
    let autostart = slint::Timer::default();
    if std::env::var_os("LLS_UI_AUTOSTART").is_some() {
        let (ww, rr, run2) = (w.as_weak(), root.clone(), run.clone());
        autostart.start(slint::TimerMode::SingleShot, Duration::from_millis(500), move || {
            if let Some(w) = ww.upgrade() {
                w.set_show_log(true);
                start(&w, &rr, &run2);
            }
        });
    }
    // and LLS_UI_CANCEL_AFTER=SECONDS presses Cancel then
    let autocancel = slint::Timer::default();
    if let Some(s) = std::env::var("LLS_UI_CANCEL_AFTER").ok().and_then(|v| v.parse::<u64>().ok()) {
        let ww = w.as_weak();
        autocancel.start(slint::TimerMode::SingleShot, Duration::from_secs(s), move || {
            if let Some(w) = ww.upgrade() {
                w.invoke_cancel();
            }
        });
    }

    let (ww, rr) = (w.as_weak(), root.clone());
    w.window().on_close_requested(move || {
        if let Some(w) = ww.upgrade() {
            save_settings(&rr, &w);
        }
        slint::CloseRequestResponse::HideWindow
    });

    w.run()?;
    // closing the window while a sync runs stops it too, and waits for its tmp folder to go
    if run.lock().unwrap().running {
        cancel_run(&run);
        for _ in 0..100 {
            if !run.lock().unwrap().running {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
