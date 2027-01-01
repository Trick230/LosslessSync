// Running a sync: the command line, the child process and its tree, the log and progress the
// worker threads collect, the finishing rules and the stem cache helpers. No GUI code in here.
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use crate::core::{self, Options, SettingsFile};

const LOG_MAX: usize = 400_000; // characters of log kept (the status line reads it)
pub const LOG_SHOWN: usize = 300; // lines the window gets

/// A Windows Job Object that kills what is in it when its handle is closed.
#[cfg(windows)]
pub mod job {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject, TerminateJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    /// The handle is not inheritable (no security attributes): a child never holds the job open.
    pub struct Job(OwnedHandle);

    impl Job {
        pub fn new() -> Result<Job, std::io::Error> {
            // SAFETY: plain Win32 calls on a handle made here; the struct is zeroed, as the API wants.
            unsafe {
                let h = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if h.is_null() {
                    return Err(std::io::Error::last_os_error());
                }
                let job = Job(OwnedHandle::from_raw_handle(h as _));
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok = SetInformationJobObject(
                    h,
                    JobObjectExtendedLimitInformation,
                    &info as *const _ as *const _,
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if ok == 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(job)
            }
        }

        pub fn assign(&self, child: &std::process::Child) -> Result<(), std::io::Error> {
            // SAFETY: both handles are live: the job is ours, the child is not yet waited for.
            let ok = unsafe { AssignProcessToJobObject(self.0.as_raw_handle() as _, child.as_raw_handle() as _) };
            if ok == 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn terminate(&self) {
            // SAFETY: the job's own handle.
            unsafe {
                TerminateJobObject(self.0.as_raw_handle() as _, 1);
            }
        }
    }
}

/// What the worker threads report; the window's poll copies it.
#[derive(Default)]
pub struct Run {
    pub child: Option<Child>,
    pub pid: Option<u32>,
    pub running: bool,
    pub cancelled: bool,
    pub progress: f32,
    pub stage: String,   // the pipeline's stage key (worded by stage_text)
    pub episode: String, // batch: the episode it is at
    pub events: Vec<String>, // batch: what the engine said of each episode, not taken yet
    pub log: String,
    pub dirty: bool,
    pub log_dirty: bool,
    pub finished: Option<Finished>,
    pub started: Option<Instant>,
    pub report_before: Option<SystemTime>, // the report's time before the run, if it existed
    pub report: Option<PathBuf>,
    pub out_dir: Option<PathBuf>,
    pub tmp: Option<PathBuf>, // the run's --tmp: removed when it ends (a killed run leaves GBs)
    pub batch: bool,
    /// Held by cancel_run from reading the pid until its kill returns, and by the worker before the pid is cleared.
    pub kill_gate: Arc<Mutex<()>>,
    #[cfg(windows)]
    pub job: Option<job::Job>,
}

/// How a run ended.
pub struct Finished {
    pub report_ready: bool,
    pub state: &'static str,
    pub detail: String,
    pub seconds: i32,
}

/// The command that runs `lls ARGS`: on Windows uv directly (as lls.cmd does, without cmd's
/// quoting), elsewhere the lls script. None: `lls setup` was not run here.
pub fn lls_command(root: &Path, args: &[String]) -> Option<Command> {
    let mut cmd;
    if cfg!(windows) {
        let l = core::local(root);
        let uv = l.join("bin").join("uv.exe");
        if !uv.is_file() {
            return None;
        }
        cmd = Command::new(uv);
        cmd.args(["run", "-q", "--no-project", "--python", "3.14"])
            .arg(root.join("launcher").join("lls.py"))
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

/// The audio tracks of `path` for `role` ("ref" or "src"), from `lls probe --tracks`. Blocking
/// (run it off the UI thread); a missing file or a failed probe gives none. It never repairs or
/// downloads anything (LLS_NO_SETUP, on this child only; a sync does not get it).
pub fn probe_tracks(root: &Path, role: &str, path: &str) -> Vec<core::Track> {
    let path = core::abs(path);
    if !core::is_remote(&path) && !Path::new(&path).is_file() {
        return vec![];
    }
    let args = ["probe", "--tracks", role, &path].map(String::from);
    // passive: the launcher script would fetch uv, uv a Python, lls.py repair the environment
    if !core::uv(root).is_file() {
        return vec![];
    }
    let Some(mut cmd) = lls_command(root, &args) else { return vec![] };
    cmd.env("LLS_NO_SETUP", "1").env("UV_PYTHON_DOWNLOADS", "never");
    match cmd.output() {
        Ok(o) if o.status.success() => core::parse_tracks(&String::from_utf8_lossy(&o.stdout)),
        _ => vec![],
    }
}

static LISTING_LOCK: Mutex<()> = Mutex::new(());
/// A folder listing that takes longer than this ends as failed.
const LISTING_TIMEOUT: Duration = Duration::from_secs(60);
/// ... and one of remote folders, read over the network.
const REMOTE_TIMEOUT: Duration = Duration::from_secs(600);

/// A file removed when it goes out of scope (on every way out of a listing).
struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The tracks of every pair of the folders (`lls batch --list-tracks`; `src_dir` empty: the same
/// folder). Blocking (run it off the UI thread). None: no such folder, no setup, a failed or timed
/// out listing, or `stale()` became true (a newer listing, the window closing): then the process
/// tree is killed, through its job object on Windows. One at a time. Passive like `probe_tracks`
/// (LLS_NO_SETUP). `out`: the output folder and the format; of a remote one the listing says what is done.
pub fn list_folder(root: &Path, ref_dir: &str, src_dir: &str, out: (&str, &str), track_map: Option<&str>, stale: impl Fn() -> bool) -> Option<core::Listing> {
    let (r, s) = (core::abs(ref_dir), core::abs(src_dir));
    let there = |p: &str| core::is_remote(p) || Path::new(p).is_dir();
    let limit = if [&r, &s].iter().any(|p| core::is_remote(p)) { REMOTE_TIMEOUT } else { LISTING_TIMEOUT };
    let own_src = !src_dir.trim().is_empty();
    if !there(&r) || (own_src && !there(&s)) {
        return None;
    }
    if !core::uv(root).is_file() {
        return None;
    }
    let mut args = vec!["batch".to_string(), "--ref-dir".into(), r];
    if own_src {
        args.extend(["--src-dir".into(), s]);
    }
    if core::is_remote(out.0) {
        args.extend(["--out-dir".into(), core::abs(out.0), "--format".into(), out.1.into()]);
    }
    args.push("--list-tracks".into());
    let _one = LISTING_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if stale() {
        return None;
    }
    // the chosen kinds, so a kind no file has exactly is listed with its picks; the file goes with this call
    let _map = match track_map {
        Some(m) => {
            let dir = core::local(root).join("cache");
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("lls-ui-listing-{}.json", std::process::id()));
            std::fs::write(&path, m).ok()?;
            args.extend(["--track-map".into(), path.to_string_lossy().into_owned()]);
            Some(TempFile(path))
        }
        None => None,
    };
    let mut cmd = lls_command(root, &args)?;
    cmd.env("LLS_NO_SETUP", "1").env("UV_PYTHON_DOWNLOADS", "never");
    #[cfg(windows)]
    let job = job::Job::new();
    let mut child = cmd.spawn().ok()?;
    #[cfg(windows)]
    let job = job.and_then(|j| j.assign(&child).map(|_| j)).ok();
    // both pipes are drained while it runs; the Child stays alive until the end, so a kill never
    // meets a reused pid
    let drain = |mut p: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut v = vec![];
            let _ = p.read_to_end(&mut v);
            v
        })
    };
    let out = drain(Box::new(child.stdout.take()?));
    let err = drain(Box::new(child.stderr.take()?));
    let t0 = Instant::now();
    let mut ok = false;
    loop {
        if stale() || t0.elapsed() > limit {
            #[cfg(windows)]
            match &job {
                Some(j) => j.terminate(),
                None => {
                    let _ = child.kill();
                }
            }
            #[cfg(not(windows))]
            kill_tree(child.id(), true);
            let _ = child.wait();
            break;
        }
        match child.try_wait() {
            Ok(Some(st)) => {
                ok = st.success();
                break;
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(_) => break,
        }
    }
    #[cfg(windows)]
    drop(job);
    let out = out.join().unwrap_or_default();
    let _ = err.join();
    ok.then(|| core::parse_listing(&String::from_utf8_lossy(&out)))
}

/// Waits until a running folder listing is over (it ends within moments once its `stale()` is
/// true); gives up after 3 s.
pub fn wait_listing() {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(3) {
        if LISTING_LOCK.try_lock().is_ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

pub fn kill_tree(pid: u32, hard: bool) {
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

/// Cancel. Windows with a job: TerminateJobObject only. This deviates from plan 4.4 (which also runs
/// taskkill /T /F): a PID may be reused and taskkill /T matches by parent PID, so it could hit foreign
/// processes. Without a job (assigning failed) taskkill /T /F is the fallback; the kill gate and the
/// worker keeping the Child alive until the pid is cleared make sure the pid is still ours then.
/// Linux: an interrupt first, so Python cleans up; the hard kill after 5 s if it still runs.
pub fn cancel_run(run: &Arc<Mutex<Run>>) {
    let gate = run.lock().unwrap().kill_gate.clone();
    let _gate = gate.lock().unwrap();
    let pid = {
        let mut r = run.lock().unwrap();
        r.cancelled = true;
        #[cfg(windows)]
        if r.pid.is_some() {
            if let Some(j) = &r.job {
                j.terminate();
                return;
            }
        }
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

/// Cancels a run that is live and waits up to `wait` for it to end (its temp folder gone). A
/// folder that is still there after that is removed here.
pub fn shutdown(run: &Arc<Mutex<Run>>, wait: Duration) {
    if !run.lock().unwrap().running {
        return;
    }
    cancel_run(run);
    let t0 = Instant::now();
    while run.lock().unwrap().running && t0.elapsed() < wait {
        std::thread::sleep(Duration::from_millis(50));
    }
    let tmp = {
        let r = run.lock().unwrap();
        if r.running {
            r.tmp.clone() // the worker may be removing it too: both are safe
        } else {
            None
        }
    };
    if let Some(t) = tmp {
        remove_tmp(&t);
    }
}

pub fn open_path(p: &Path) {
    let r = if cfg!(windows) {
        let mut c = Command::new("explorer");
        c.arg(p);
        c.spawn()
    } else {
        Command::new(if cfg!(target_os = "macos") { "open" } else { "xdg-open" }).arg(p).spawn()
    };
    if let Err(e) = r {
        eprintln!("cannot open {}: {e}", p.display());
    }
}

/// Opens a report or a log; one of a remote folder is copied here first. Blocking then.
pub fn open_report(root: &Path, p: &Path) {
    let name = p.to_string_lossy().into_owned();
    if !core::is_remote(&name) {
        if p.is_file() {
            open_path(p);
        }
        return;
    }
    match lls_output(root, &["look".to_string(), name]) {
        Ok(said) => said.lines().last().map(Path::new).filter(|p| p.is_file()).into_iter().for_each(open_path),
        Err(e) => eprintln!("cannot open the report: {e}"),
    }
}

pub fn push_log(run: &Mutex<Run>, line: &str) {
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

pub fn reader<R: Read + Send + 'static>(pipe: R, run: Arc<Mutex<Run>>) -> std::thread::JoinHandle<()> {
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
            } else if let Some(rest) = line.strip_prefix("@episode\t") {
                let mut r = run.lock().unwrap();
                r.events.push(rest.to_string());
                r.dirty = true;
            } else {
                push_log(&run, line);
            }
        }
    })
}

fn modified(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// The report counts when this run wrote it: one an earlier run left there does not.
pub fn report_written(now: Option<SystemTime>, before: Option<SystemTime>) -> bool {
    now.is_some() && now != before
}

/// Makes the run's temp folder in `out_dir` (made first, as for an output folder that is not
/// there yet). `create_dir`, not `create_dir_all`: a folder that exists is never taken over; the
/// next millisecond's name is tried, up to 10 times. Err: the detail of the no-write state.
pub fn make_tmp(out_dir: &Path, stamp: u128) -> Result<PathBuf, String> {
    let fail = |e: &dyn std::fmt::Display| format!("{}: {e}", out_dir.display());
    std::fs::create_dir_all(out_dir).map_err(|e| fail(&e))?;
    for i in 0..10u128 {
        let tmp = out_dir.join(format!("losslesssync_ui_{}", stamp + i));
        match std::fs::create_dir(&tmp) {
            Ok(()) => return Ok(tmp),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(fail(&e)),
        }
    }
    Err(fail(&"no free name for the temporary folder"))
}

/// Removes the folder `make_tmp` made, and only that: a link, a junction or a file that took its
/// place is left alone. A killed process may hold its files a moment longer (Windows).
pub fn remove_tmp(tmp: &Path) {
    for _ in 0..50 {
        match std::fs::symlink_metadata(tmp) {
            Err(_) => return,
            Ok(m) if !m.file_type().is_dir() => return,
            Ok(_) => {
                if std::fs::remove_dir_all(tmp).is_ok() {
                    return;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The state and detail a run ends with. A cancel that came after the process had already
/// succeeded still counts as done; the engine's own summary or error line (English, as in the
/// log) is the detail, without its "[ 3.9s]".
pub fn finish(ok: bool, cancelled: bool, batch: bool, report_written: bool, log: &str) -> (&'static str, String) {
    let line = |wanted: &dyn Fn(&str) -> bool| {
        let l = log.lines().rev().find(|l| wanted(l)).unwrap_or("").trim();
        l.strip_prefix('[').and_then(|x| x.split_once("s]")).map_or(l, |(_, x)| x.trim()).to_string()
    };
    if ok {
        ("done", line(&|l| l.contains(" ok,") || l.contains("windows measured")))
    } else if cancelled {
        ("cancelled", String::new())
    } else if batch && report_written {
        ("errors", line(&|l| l.contains(" ok,")))
    } else {
        ("failed", line(&|l| !l.trim().is_empty()))
    }
}

/// The file whose being there ends a batch after the episode at work.
const STOP: &str = "stop";

/// Asks a batch to end after the episode at work, or takes that back. False: it could not be said.
pub fn stop_after(run: &Mutex<Run>, on: bool) -> bool {
    let Some(tmp) = run.lock().unwrap().tmp.clone() else { return false };
    let path = tmp.join(STOP);
    if on { std::fs::write(&path, "").is_ok() } else { std::fs::remove_file(&path).is_ok() }
}

/// Runs a short `lls` command to its end: what it printed, or the last line of what went wrong. Blocking.
pub fn lls_output(root: &Path, args: &[String]) -> Result<String, String> {
    let mut cmd = lls_command(root, args).ok_or("lls setup was not run")?;
    let o = cmd.env("LLS_NO_SETUP", "1").output().map_err(|e| e.to_string())?;
    let text = |b: &[u8]| String::from_utf8_lossy(b).trim().to_string();
    if o.status.success() {
        Ok(text(&o.stdout))
    } else {
        Err(text(&o.stderr).lines().last().unwrap_or("failed").to_string())
    }
}

/// Makes the clip of a stretch (`lls clip`) and gives its path; the clips made before go, those a player
/// still holds later. Blocking.
pub fn clip(root: &Path, reference: &str, dub: &Path, start: f32, end: f32) -> Result<PathBuf, String> {
    let dir = core::local(root).join("cache").join("listen");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        if e.file_name().to_string_lossy().starts_with("clip-") {
            let _ = std::fs::remove_file(e.path());
        }
    }
    let stamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let out = dir.join(format!("clip-{stamp}")).to_string_lossy().into_owned();
    let dub = dub.to_string_lossy().into_owned();
    let args = ["clip", "--ref", reference, "--dub", &dub, "--start", &start.to_string(), "--end", &end.to_string(), "-o", &out];
    let said = lls_output(root, &args.map(String::from))?;
    said.lines().last().map(PathBuf::from).filter(|p| p.is_file()).ok_or_else(|| "no clip was made".into())
}

/// Starts `lls` for the options: Err is the state and detail to show. The settings are saved
/// once the arguments are good. The returned run is live: its threads fill it in. `pairs`: the
/// episodes of a folder to sync (None: all of them).
pub fn start_run(o: &Options, root: &Path, file: &SettingsFile, track_map: Option<&str>, pairs: Option<&str>) -> Result<Arc<Mutex<Run>>, (&'static str, String)> {
    let (mut args, report, out_dir) = core::build_args(o).map_err(|s| (s, String::new()))?;
    if let Err(e) = file.save(o) {
        eprintln!("settings: cannot save: {e}");
    }
    let stamp = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let remote = core::is_remote(&out_dir.to_string_lossy());
    let tmp = make_tmp(&if remote { core::local(root).join("cache") } else { out_dir.clone() }, stamp).map_err(|e| ("no-write", e))?;
    args.extend(["--tmp".into(), tmp.to_string_lossy().into_owned()]);
    // the folder's track choices and its episodes, in the run's temp folder (they go with it)
    for (flag, name, text) in [("--track-map", "track-map.json", track_map), ("--pairs", "pairs.json", pairs)] {
        let Some(text) = text else { continue };
        let path = tmp.join(name);
        if let Err(e) = std::fs::write(&path, text) {
            remove_tmp(&tmp);
            return Err(("no-write", format!("{}: {e}", path.display())));
        }
        args.extend([flag.into(), path.to_string_lossy().into_owned()]);
    }
    if o.mode != 0 {
        args.extend(["--stop-file".into(), tmp.join(STOP).to_string_lossy().into_owned()]);
    }
    let Some(mut cmd) = lls_command(root, &args) else {
        remove_tmp(&tmp);
        return Err(("no-setup", root.to_string_lossy().into_owned()));
    };
    let report_before = modified(&report);
    #[cfg(windows)]
    let job = job::Job::new();
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            remove_tmp(&tmp);
            return Err(("no-start", e.to_string()));
        }
    };
    let pid = child.id();
    #[allow(unused_mut)] // only the Windows job adds to it
    let mut log = format!("$ lls {}\n", args.join(" "));
    // right after the spawn; what it started before this call is not in the job (taskkill /T gets it)
    #[cfg(windows)]
    let job = match job.and_then(|j| j.assign(&child).map(|_| j)) {
        Ok(j) => Some(j),
        Err(e) => {
            log.push_str(&format!("job object: {e}; Cancel falls back to taskkill\n"));
            None
        }
    };
    let (out, err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let run = Arc::new(Mutex::new(Run {
        child: Some(child),
        pid: Some(pid),
        running: true,
        stage: "start".into(),
        log,
        dirty: true,
        log_dirty: true,
        started: Some(Instant::now()),
        report_before,
        report: Some(report),
        out_dir: Some(out_dir),
        tmp: Some(tmp),
        batch: o.mode != 0,
        #[cfg(windows)]
        job,
        ..Default::default()
    }));
    let t1 = reader(out, run.clone());
    let t2 = reader(err, run.clone());
    let run2 = run.clone();
    std::thread::spawn(move || {
        let mut child = run2.lock().unwrap().child.take(); // wait without holding the lock
        let status = child.as_mut().map(|c| c.wait());
        // The process is gone. Windows: the pid goes (and the job is taken) under the kill gate, with the
        // Child still alive, so a cancel never sees a reused pid; closing the job then ends what the
        // process left behind, so a survivor holding a pipe cannot keep the readers (and `running`)
        // waiting. Linux keeps the pid to the end, so Cancel still reaches the process group.
        let gate = run2.lock().unwrap().kill_gate.clone();
        let job = {
            let _gate = gate.lock().unwrap();
            let mut r = run2.lock().unwrap();
            #[cfg(windows)]
            {
                r.pid = None;
                r.job.take()
            }
            #[cfg(not(windows))]
            {
                let _ = &mut r;
            }
        };
        drop(job);
        drop(child);
        let _ = t1.join();
        let _ = t2.join();
        let (tmp, secs) = {
            let r = run2.lock().unwrap();
            (r.tmp.clone(), r.started.map(|s| s.elapsed().as_secs() as i32).unwrap_or(0))
        };
        if let Some(tmp) = &tmp {
            remove_tmp(tmp);
        }
        run2.lock().unwrap().tmp = None;
        let mut r = run2.lock().unwrap();
        let ok = matches!(status, Some(Ok(s)) if s.success());
        // a remote one: the engine says so at its end
        let written = if remote { ok || r.log.contains("; report in ") } else { report_written(r.report.as_deref().and_then(modified), r.report_before) };
        let (state, detail) = finish(ok, r.cancelled, r.batch, written, &r.log);
        if ok {
            r.progress = 1.0;
        }
        r.finished = Some(Finished { report_ready: written, state, detail, seconds: secs });
        r.running = false;
        r.pid = None;
        r.dirty = true;
        r.log_dirty = true;
    });
    Ok(run)
}

/// The window's word for a pipeline stage; one it does not know is shown as it is.
pub fn stage_text(stage: &str) -> String {
    let text = match stage {
        "start" => "Starting",
        "decode" => "Decoding",
        "speed" => "Detecting the speed",
        "anchors" => "Finding matches",
        "correct" => "Correcting the speed",
        "fine" => "Fine-tuning the sync",
        "dropouts" => "Looking for dropouts",
        "render" => "Building the track",
        "verify" => "Checking the result",
        "encode" => "Encoding",
        "fetch" => "Downloading",
        "send" => "Uploading",
        "done" | "ok" => "Done",
        "error" => "Failed",
        other => return other.to_string(),
    };
    text.to_string()
}

/// The status line for a state ("ready": nothing).
pub fn status_text(state: &str, progress: f32, episode: &str, stage: &str, seconds: i32) -> String {
    match state {
        "ready" => String::new(),
        "running" => {
            // em spaces between the parts
            let ep = if episode.is_empty() { String::new() } else { format!("{episode}\u{2003}") };
            format!("{}%\u{2003}{ep}{}\u{2003}{seconds} s", (progress * 100.0).round(), stage_text(stage))
        }
        "cancelled" => "Cancelled".into(),
        "done" => format!("Done in {}", crate::batch::duration(seconds)),
        "errors" => "Finished with errors: see the report".into(),
        "need-files" => "Choose the reference and the dub".into(),
        "need-ref" => "Choose the reference".into(),
        "need-dub" => "Choose the dub".into(),
        "need-folders" => "Choose the reference and output folders".into(),
        "need-ref-dir" => "Choose the reference folder".into(),
        "need-out-dir" => "Choose the output folder".into(),
        "reading" => "Reading the folder...".into(),
        "nothing" => "No episode is ticked".into(),
        "same-file" => "The output cannot be one of the input files".into(),
        "no-write" => "Cannot write to the output folder".into(),
        "no-setup" => "Run “lls setup” in the LosslessSync folder first".into(),
        "no-start" => "Could not start the sync".into(),
        _ => "Failed".into(),
    }
}

/// A plain "done" of one episode has nothing to add; everything else keeps its detail.
pub fn show_detail(state: &str, detail: &str, run_batch: bool) -> bool {
    !detail.is_empty() && !(state == "done" && !run_batch)
}

pub fn has_run(state: &str) -> bool {
    matches!(state, "running" | "done" | "errors" | "failed" | "cancelled")
}

/// The stem cache's size in GB (one decimal) and whether Clear cache has anything to delete.
/// Only regular `<64 hex>.flac` files at the top of the folder count, and only in a repo
/// (launcher/lls.py under the root).
pub fn cache_usage(root: &Path) -> (String, bool) {
    let (mut total, mut any) = (0u64, false);
    for e in cache_files(root) {
        total += e.1;
        any = true;
    }
    (format!("{:.1}", total as f64 / (1u64 << 30) as f64), any)
}

/// The cache files Clear cache may delete: path and size.
fn cache_files(root: &Path) -> Vec<(PathBuf, u64)> {
    let mut out = vec![];
    let dir = core::cache_dir(root);
    // a link or junction in place of the folder would lead out of it
    let real = std::fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_dir());
    if !root.join("launcher").join("lls.py").is_file() || !real {
        return out;
    }
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            if !e.file_name().to_str().is_some_and(core::is_cache_file) {
                continue;
            }
            // the entry's own type (a link is not followed): a regular file only
            if let (Ok(t), Ok(m)) = (e.file_type(), e.metadata()) {
                if t.is_file() {
                    out.push((e.path(), m.len()));
                }
            }
        }
    }
    out
}

/// Deletes the stem cache's files; never while a run is live. Returns how many went.
pub fn clear_cache(root: &Path, running: bool) -> usize {
    if running {
        return 0;
    }
    cache_files(root).into_iter().filter(|(p, _)| std::fs::remove_file(p).is_ok()).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lls_ui_run_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn done_drops_the_time_stamp() {
        let log = "$ lls sync\n[ 3.9s] 12 windows measured, 11 ok, 1 skipped\n";
        let (s, d) = finish(true, false, false, false, log);
        assert_eq!(s, "done");
        assert!(!d.contains("3.9s"), "{d}");
        assert!(d.starts_with("12 windows measured"), "{d}");
    }

    #[test]
    fn cancelled_failed_and_errors() {
        assert_eq!(finish(false, true, false, false, "x\n"), ("cancelled", String::new()));
        // a batch with a report: the errors state, the line with the counts
        let log = "a\nep1 ok, 2 failed\nlast\n";
        assert_eq!(finish(false, false, true, true, log), ("errors", "ep1 ok, 2 failed".to_string()));
        // without a report (or in one episode) it failed, with its last non-blank line
        let log = "a\nTraceback\nValueError: no\n\n   \n";
        assert_eq!(finish(false, false, true, false, log), ("failed", "ValueError: no".to_string()));
        assert_eq!(finish(false, false, false, true, log).0, "failed");
    }

    #[test]
    fn a_cancel_after_success_is_done() {
        assert_eq!(finish(true, true, false, false, "1 ok, 0 failed\n").0, "done");
    }

    #[test]
    fn the_status_line() {
        assert_eq!(status_text("ready", 0.0, "", "", 0), "");
        assert_eq!(status_text("running", 0.426, "", "anchors", 7), "43%\u{2003}Finding matches\u{2003}7 s");
        assert_eq!(status_text("running", 0.5, "s1e1", "zzz", 0), "50%\u{2003}s1e1\u{2003}zzz\u{2003}0 s");
        assert_eq!(status_text("done", 1.0, "", "", 12), "Done in 12 s");
        assert_eq!(status_text("need-files", 0.0, "", "", 0), "Choose the reference and the dub");
        for s in ["need-ref", "need-dub", "need-folders", "need-ref-dir", "need-out-dir"] {
            assert!(status_text(s, 0.0, "", "", 0).starts_with("Choose the "), "{s}");
        }
        assert_eq!(status_text("anything else", 0.0, "", "", 0), "Failed");
        assert_eq!(stage_text("ok"), "Done");
        assert_eq!(stage_text("unknown"), "unknown");
    }

    #[test]
    fn detail_and_has_run() {
        assert!(!show_detail("done", "x", false));
        assert!(show_detail("done", "x", true));
        assert!(show_detail("failed", "x", false));
        assert!(!show_detail("failed", "", true));
        assert!(has_run("running") && has_run("cancelled") && !has_run("ready") && !has_run("need-files"));
    }

    #[test]
    fn the_report_must_be_new() {
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(5);
        assert!(!report_written(None, None));
        assert!(!report_written(Some(t), Some(t)));
        assert!(report_written(Some(t), None));
        assert!(report_written(Some(t + Duration::from_secs(1)), Some(t)));
    }

    #[test]
    fn the_log_is_trimmed_on_a_char_boundary() {
        let run = Mutex::new(Run::default());
        let line = "é".repeat(1000); // 2 bytes each
        for _ in 0..400 {
            push_log(&run, &line);
        }
        let r = run.lock().unwrap();
        assert!(r.log.len() <= LOG_MAX);
        assert!(r.log.len() > LOG_MAX / 2);
        assert!(r.log.is_char_boundary(0) && r.log.chars().next() == Some('é'));
    }

    #[test]
    fn the_reader_sorts_progress_from_the_log() {
        let run = Arc::new(Mutex::new(Run::default()));
        let mut data = b"@progress 0.25 s1e1 anchors\nplain \xff line\r\n@progress 7 decode\n".to_vec();
        data.extend_from_slice(b"last without newline");
        reader(std::io::Cursor::new(data), run.clone()).join().unwrap();
        let r = run.lock().unwrap();
        assert_eq!(r.progress, 1.0); // clamped
        assert_eq!((r.episode.as_str(), r.stage.as_str()), ("", "decode"));
        assert_eq!(r.log, "plain \u{fffd} line\nlast without newline\n");
    }

    #[test]
    fn the_temp_folder_is_made_and_removed() {
        let out = scratch("tmp").join("not").join("there");
        let tmp = make_tmp(&out, 1000).unwrap();
        assert!(tmp.is_dir());
        assert_eq!(tmp.file_name().unwrap(), "losslesssync_ui_1000");
        std::fs::write(tmp.join("part.wav"), b"x").unwrap();
        remove_tmp(&tmp);
        assert!(!tmp.exists());
        assert!(out.is_dir());
        let _ = std::fs::remove_dir_all(out.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn a_folder_that_exists_is_left_alone() {
        let out = scratch("exists");
        let old = out.join("losslesssync_ui_2000");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("keep.txt"), b"x").unwrap();
        let tmp = make_tmp(&out, 2000).unwrap();
        assert_eq!(tmp.file_name().unwrap(), "losslesssync_ui_2001");
        remove_tmp(&tmp);
        assert!(old.join("keep.txt").is_file());
        assert!(!tmp.exists());
        // an output that is a file: no-write at once
        let file = out.join("a_file");
        std::fs::write(&file, b"x").unwrap();
        assert!(make_tmp(&file, 1).is_err());
        let _ = std::fs::remove_dir_all(&out);
    }

    /// A directory link (a junction on Windows, which needs no privilege); false: not possible here.
    fn link_dir(target: &Path, link: &Path) -> bool {
        if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", "mklink", "/J"]).arg(link).arg(target);
            c.stdout(Stdio::null()).stderr(Stdio::null());
            c.status().is_ok_and(|s| s.success())
        } else {
            #[cfg(unix)]
            return std::os::unix::fs::symlink(target, link).is_ok();
            #[allow(unreachable_code)]
            false
        }
    }

    #[test]
    fn a_link_in_place_of_the_temp_folder_is_not_followed() {
        let out = scratch("link");
        let victim = out.join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        std::fs::write(victim.join("keep.txt"), b"x").unwrap();
        let tmp = out.join("losslesssync_ui_3000");
        if link_dir(&victim, &tmp) {
            remove_tmp(&tmp);
            assert!(victim.join("keep.txt").is_file());
        }
        let _ = std::fs::remove_dir_all(&out);
    }

    #[test]
    fn the_cache_helpers_touch_only_cache_files() {
        let root = scratch("cache");
        let k = "0123456789abcdef".repeat(4);
        let dir = core::cache_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        // no launcher/lls.py: not a repo, nothing counts or goes
        std::fs::write(dir.join(format!("{k}.flac")), vec![0u8; 1000]).unwrap();
        assert_eq!(cache_usage(&root), ("0.0".to_string(), false));
        assert_eq!(clear_cache(&root, false), 0);
        std::fs::create_dir_all(root.join("launcher")).unwrap();
        std::fs::write(root.join("launcher").join("lls.py"), b"").unwrap();
        // a non-match, a subfolder holding a matching name, and a link named like a cache file
        std::fs::write(dir.join("notes.flac"), b"keep").unwrap();
        let sub = dir.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let k2 = "f".repeat(64);
        std::fs::write(sub.join(format!("{k2}.flac")), b"keep").unwrap();
        let outside = root.join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("keep.txt"), b"keep").unwrap();
        let linked = link_dir(&outside, &dir.join(format!("{}.flac", "a".repeat(64))));
        assert_eq!(cache_usage(&root), ("0.0".to_string(), true));
        assert_eq!(clear_cache(&root, true), 0, "never while running");
        assert!(dir.join(format!("{k}.flac")).is_file());
        assert_eq!(clear_cache(&root, false), 1);
        assert!(!dir.join(format!("{k}.flac")).exists());
        assert!(dir.join("notes.flac").is_file());
        assert!(sub.join(format!("{k2}.flac")).is_file());
        assert!(outside.join("keep.txt").is_file());
        if linked {
            assert!(dir.join(format!("{}.flac", "a".repeat(64))).exists());
        }
        assert_eq!(cache_usage(&root).1, false);
        // the junction is removed as a link (rmdir), never through
        if linked {
            let _ = std::fs::remove_dir(dir.join(format!("{}.flac", "a".repeat(64))));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_cache_size_has_one_decimal() {
        let root = scratch("size");
        std::fs::create_dir_all(root.join("launcher")).unwrap();
        std::fs::write(root.join("launcher").join("lls.py"), b"").unwrap();
        let dir = core::cache_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        let f = std::fs::File::create(dir.join(format!("{}.flac", "b".repeat(64)))).unwrap();
        f.set_len(3 * (1 << 29)).unwrap(); // 1.5 GB, sparse
        assert_eq!(cache_usage(&root), ("1.5".to_string(), true));
        let _ = std::fs::remove_dir_all(&root);
    }
}
