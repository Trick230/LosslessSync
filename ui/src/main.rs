// LosslessSync's native window. It holds no sync logic: it turns the chosen files and options
// into an `lls sync` or `lls batch` command line with `--progress`, runs it, and shows the
// `@progress FRACTION LABEL` lines and the log. Cancel kills the whole process tree.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

slint::include_modules!();

const PITCH: [&str; 3] = ["auto", "keep", "resample"];
// "Automatic" is the CLI's auto: Signalsmith when lls-dsp has it, else WSOLA
const ENGINE: [&str; 4] = ["auto", "stems", "wsola", "rubberband"];
const SPEED: [&str; 5] = ["auto", "pal", "pal24", "ntsc", "1"];
const FILL: [&str; 3] = ["silence", "ref", "me"];
const FORMAT: [&str; 5] = ["flac", "wav", "ac3", "eac3", "m4a"];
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
    if let Ok(r) = std::env::var("LLS_ROOT") {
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
        ("overwrite", w.get_overwrite().to_string()),
        ("jobs", w.get_jobs().to_string()),
        ("pitch", w.get_pitch().to_string()),
        ("engine", w.get_engine().to_string()),
        ("speed", w.get_speed().to_string()),
        ("fill", w.get_fill().to_string()),
        ("format", w.get_format().to_string()),
        ("mux", w.get_mux().to_string()),
        ("loudness", w.get_loudness().to_string()),
        ("verify-deep", w.get_verify_deep().to_string()),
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
    if let Some(v) = boolean("overwrite") { w.set_overwrite(v) }
    if let Some(v) = int("jobs", 9).filter(|v| *v >= 1) { w.set_jobs(v) }
    if let Some(v) = int("pitch", PITCH.len() as i32) { w.set_pitch(v) }
    if let Some(v) = int("engine", ENGINE.len() as i32) { w.set_engine(v) }
    if let Some(v) = int("speed", SPEED.len() as i32) { w.set_speed(v) }
    if let Some(v) = int("fill", FILL.len() as i32) { w.set_fill(v) }
    if let Some(v) = int("format", FORMAT.len() as i32) { w.set_format(v) }
    if let Some(v) = boolean("mux") { w.set_mux(v) }
    if let Some(v) = boolean("loudness") { w.set_loudness(v) }
    if let Some(v) = boolean("verify-deep") { w.set_verify_deep(v) }
}

fn pick_language(i: i32) -> &'static str {
    LANGUAGES[i.clamp(0, LANGUAGES.len() as i32 - 1) as usize].0
}

/// Words the window in the chosen language. Always called: left alone, Slint follows the system.
fn apply_language(w: &AppWindow) {
    if let Err(e) = slint::select_bundled_translation(pick_language(w.get_language())) {
        eprintln!("language: {e}");
    }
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

/// `name_synced.EXT` next to the source.
fn default_output(src: &str, ext: &str) -> String {
    let p = Path::new(src);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    p.with_file_name(format!("{stem}_synced.{ext}")).to_string_lossy().into_owned()
}

/// The lls arguments for the window's state, the report it will write and the output folder;
/// Err: the state that says what is missing.
fn build_args(w: &AppWindow) -> Result<(Vec<String>, PathBuf, PathBuf), &'static str> {
    let mut a: Vec<String> = vec![];
    let (report, out_dir);
    if w.get_mode() == 0 {
        let (r, s, o) = (w.get_ref_file().to_string(), w.get_src_file().to_string(), w.get_out_file().to_string());
        if r.trim().is_empty() || s.trim().is_empty() {
            return Err("need-files");
        }
        let (r, s) = (abs(&r), abs(&s));
        let o = if o.trim().is_empty() { default_output(&s, ext(w)) } else { abs(&o) };
        w.set_out_file(o.clone().into());
        let base = Path::new(&o).with_extension("");
        report = PathBuf::from(format!("{}.html", base.display()));
        out_dir = Path::new(&o).parent().map(Path::to_path_buf).unwrap_or_default();
        a.extend(["sync".into(), "--ref".into(), r, "--src".into(), s, "-o".into(), o]);
        a.extend(["--report".into(), report.to_string_lossy().into_owned()]);
        if w.get_mux() {
            a.extend(["--mux".into(), format!("{}.mkv", base.display())]);
        }
    } else {
        let (r, s, o) = (w.get_ref_dir().to_string(), w.get_src_dir().to_string(), w.get_out_dir().to_string());
        if r.trim().is_empty() || o.trim().is_empty() {
            return Err("need-folders");
        }
        let (r, o) = (abs(&r), abs(&o));
        let s = if s.trim().is_empty() { s } else { abs(&s) };
        out_dir = PathBuf::from(&o);
        report = out_dir.join("index.html");
        a.extend(["batch".into(), "--ref-dir".into(), r]);
        if !s.trim().is_empty() {
            a.extend(["--src-dir".into(), s]);
        }
        a.extend(["--out-dir".into(), o, "--format".into(), ext(w).into(), "-j".into(), w.get_jobs().max(1).to_string()]);
        if w.get_overwrite() {
            a.push("--overwrite".into());
        }
        if w.get_mux() {
            a.push("--mux".into());
        }
    }
    a.extend(["--progress".into(), "--pitch".into(), pick(&PITCH, w.get_pitch()).into()]);
    let keep = w.get_pitch() == 1; // the engine only matters when the pitch is kept
    let engine = pick(&ENGINE, w.get_engine());
    if keep {
        a.extend(["--keep-engine".into(), engine.into()]);
    }
    a.extend(["--speed".into(), pick(&SPEED, w.get_speed()).into()]);
    a.extend(["--fill".into(), pick(&FILL, w.get_fill()).into()]);
    if !w.get_loudness() {
        a.push("--no-match-loudness".into());
    }
    if keep && engine == "stems" && w.get_verify_deep() {
        a.push("--verify-deep".into());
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
        let ok = matches!(status, Some(Ok(s)) if s.success()) && !r.cancelled;
        // written by this run: one an earlier run left there does not count
        let report_now = r.report.as_deref().and_then(modified);
        let report_exists = report_now.is_some() && report_now != r.report_before;
        // the engine's own summary or error line (English, as in the log), without its "[ 3.9s]"
        let line = |wanted: &dyn Fn(&str) -> bool| {
            let l = r.log.lines().rev().find(|l| wanted(l)).unwrap_or("").trim();
            l.strip_prefix('[').and_then(|x| x.split_once("s]")).map_or(l, |(_, x)| x.trim()).to_string()
        };
        let (state, detail) = if r.cancelled {
            ("cancelled", String::new())
        } else if ok {
            ("done", line(&|l| l.contains(" ok,") || l.contains("windows measured")))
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
    w.set_running(true);
}

fn main() -> Result<(), slint::PlatformError> {
    let root = repo_root();
    let w = AppWindow::new()?;
    let names: Vec<slint::SharedString> = LANGUAGES.iter().map(|(_, n)| (*n).into()).collect();
    w.set_languages(slint::ModelRc::new(slint::VecModel::from(names)));
    apply_settings(&w, &load_settings(&root));
    apply_language(&w);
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
                d.add_filter(e.to_uppercase(), &[e]).set_file_name(format!("synced.{e}")).save_file()
            }
            _ => d.pick_folder(),
        };
        let Some(p) = picked else { return };
        let p = p.to_string_lossy().into_owned();
        match which.as_str() {
            "ref-file" => w.set_ref_file(p.into()),
            "src-file" => {
                if w.get_out_file().trim().is_empty() {
                    w.set_out_file(default_output(&p, ext(&w)).into());
                }
                w.set_src_file(p.into());
            }
            "out-file" => w.set_out_file(p.into()),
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

    let (ww, rr) = (w.as_weak(), root.clone());
    w.on_language_changed(move || {
        let w = ww.unwrap();
        apply_language(&w);
        save_settings(&rr, &w);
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

    let (ww, run2) = (w.as_weak(), run.clone());
    w.on_open_folder(move || {
        let w = ww.unwrap();
        let dir = run2.lock().unwrap().out_dir.clone().or_else(|| {
            let o = if w.get_mode() == 0 { w.get_out_file().to_string() } else { w.get_out_dir().to_string() };
            let p = PathBuf::from(o);
            if p.is_dir() { Some(p) } else { p.parent().map(Path::to_path_buf) }
        });
        if let Some(d) = dir.filter(|d| d.is_dir()) {
            open_path(&d);
        }
    });

    // the worker threads write into `run`; this copies it into the window 10 times a second
    let timer = slint::Timer::default();
    let (ww, run2) = (w.as_weak(), run.clone());
    let mut log_shown = false;
    timer.start(slint::TimerMode::Repeated, Duration::from_millis(100), move || {
        let Some(w) = ww.upgrade() else { return };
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
        w.set_show_log(true);
        autostart.start(slint::TimerMode::SingleShot, Duration::from_millis(500), move || {
            if let Some(w) = ww.upgrade() {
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
