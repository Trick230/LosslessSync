// The window: the mode, the rows of the files and the options (the less used ones under Advanced), the
// footer with the status, the log and Sync/Cancel, and the Settings page.
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpui::{
    actions, div, prelude::*, px, relative, size, AnyElement, App, Bounds, Context, Div, Entity, ExternalPaths, FocusHandle, KeyBinding,
    KeyDownEvent, SharedString, Subscription, Task, TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use lls_ui::batch::{self, Jobs, Plan, PlanRow, State};
use lls_ui::core::{self, DialogKind, Field, Listing, Options, Overrides, SettingsFile, Sig, Track, MEDIA};
use lls_ui::fit;
use lls_ui::run::{self, Run};

use crate::theme::{self, Theme};
use crate::widgets::{
    self, Btn, CheckBox, Dropdown, IconButton, Radios, ScrollView, Section, Stepper, TextBox, TextBoxEvent,
};
use crate::winapi;

mod episodes;

actions!(lls_ui, [Tab, TabPrev]);
#[cfg(feature = "drive")]
actions!(lls_ui_drive, [ToggleEngine]);
#[cfg(target_os = "macos")]
actions!(lls_ui_mac, [Quit]);

/// Set when the window could not be opened: the process then exits non-zero.
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// LLS_UI_HIDDEN: the window sits off the desktop, so the fit must not pull it back.
static HIDDEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The run that is live or was the last one: the view, the logoff hook and the code after run() share it.
type Slot = Arc<Mutex<Option<Arc<Mutex<Run>>>>>;

struct MainWindow {
    options: Options,
    file: SettingsFile,
    root: PathBuf,
    slot: Slot,
    stems_ready: bool,
    packaged: bool,
    font: Option<&'static str>,
    focus: FocusHandle,
    gear_focus: FocusHandle,
    back_focus: FocusHandle,
    boxes: [Entity<TextBox>; 6], // in Field::ALL order
    dub_base: String,            // the dub the output was made for: what a typed dub is compared with
    tracks: [Vec<Track>; 2],     // the audio tracks of the reference and the dub file (empty: unknown)
    track_gen: [u64; 2],         // per role: an answer of an older probe is dropped
    probing: [Option<Task<()>>; 2],
    probe_pending: [bool; 2],    // a probe is waiting or running
    listing: Option<Listing>,    // the audio tracks of the folders' files (None: unknown)
    list_gen: u64,               // an answer of an older listing is dropped
    list_stamp: Arc<AtomicU64>,  // list_gen for the listing's thread: a superseded one stops at once
    list_task: Option<Task<()>>,
    list_pending: bool,          // a listing is waiting or running
    overrides: Overrides,        // the tracks picked by hand in the episodes' rows
    plan: Option<Plan>,          // the folder's episodes before a run (with a listing)
    done_task: Option<Task<()>>, // looks which of them are done already
    start_next: bool,            // Sync was pressed while the folder was read
    options_open: bool,          // a folder's options are shown
    jobs: Option<Jobs>,          // the episodes of the run that is live or was the last one
    show_jobs: bool,             // ... are shown in place of the files and options
    only: bool,                  // only the rows that need a look
    stopping: bool,              // the run ends after the episode at work
    skip: Option<usize>,         // the job whose run is being ended, to go on with the next
    before: (f32, i32),          // the jobs' progress when this run began, the seconds of the runs before it
    opening: Option<(usize, usize)>,       // the job and the stretch whose clip is being made
    trouble: Option<(usize, String)>,      // the job whose clip or mark failed, and why
    browsing: bool,              // a file dialog is open
    advanced: bool,              // the less used options are shown
    // the current run
    running: bool,
    state: &'static str,
    detail: String,
    progress: f32,
    stage: String,
    episode: String,
    seconds: i32,
    run_batch: bool,
    report_ready: bool,
    show_log: bool,
    log: String,
    log_shown: bool,
    poll: Option<Task<()>>, // dropping it stops the polling
    // the Settings page
    settings_open: bool,
    cache_used: String,
    cache_has: bool,
    // the fit: the sections' content height, the last two fitted heights, a fit waiting for the window
    content_h: Rc<Cell<f32>>,
    want_key: Cell<(i32, bool, bool, u8)>,
    fitted: (f32, f32),
    pending: bool,
    _appearance: Subscription,
    _bounds: Subscription,
    _visible: Subscription,
    _boxes: Vec<Subscription>,
    #[cfg(feature = "drive")]
    long: usize, // the test list of 24 items
}

fn slot(f: Field) -> usize {
    Field::ALL.iter().position(|x| *x == f).unwrap_or(0)
}

/// The last lines of a log: what the window shows.
fn tail(log: &str) -> String {
    let lines: Vec<&str> = log.lines().rev().take(run::LOG_SHOWN).collect();
    lines.into_iter().rev().collect::<Vec<_>>().join("\n")
}

impl MainWindow {
    fn new(
        options: Options,
        file: SettingsFile,
        root: PathBuf,
        slot: Slot,
        stems_ready: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        // gpui resets the title bar's scheme when the system's changes: apply ours again after it
        let _appearance = cx.observe_window_appearance(window, |_, window, cx| {
            Theme::system_changed(window, cx);
            window.defer(cx, |window, cx| theme::apply_caption(window, cx));
            cx.notify();
        });
        // a fit that had to wait (not on screen yet, minimized, maximized) is tried again when the window changes
        let _bounds = cx.observe_window_bounds(window, |t, window, cx| {
            if t.pending {
                t.fit_later(window, cx);
            }
        });
        let _visible = cx.observe_window_visibility(window, |t, _, window, cx| {
            if t.pending {
                t.fit_later(window, cx);
            }
        });
        let mut subs = vec![];
        let boxes = Field::ALL.map(|f| {
            let b = cx.new(|cx| TextBox::new(window, cx));
            b.update(cx, |t, cx| t.set_text(f.get(&options), window, cx));
            subs.push(cx.subscribe_in(&b, window, move |this, _, ev: &TextBoxEvent, window, cx| this.box_event(f, ev, window, cx)));
            b
        });
        let (cache_used, cache_has) = run::cache_usage(&root);
        let mut this = MainWindow {
            font: theme::ui_font(),
            dub_base: options.src_file.clone(),
            options,
            file,
            packaged: core::packaged(&root),
            root,
            slot,
            stems_ready,
            focus,
            gear_focus: cx.focus_handle().tab_stop(true),
            back_focus: cx.focus_handle().tab_stop(true),
            boxes,
            tracks: [vec![], vec![]],
            track_gen: [0; 2],
            probing: [None, None],
            probe_pending: [false; 2],
            listing: None,
            list_gen: 0,
            list_stamp: Arc::default(),
            list_task: None,
            list_pending: false,
            overrides: Overrides::new(),
            plan: None,
            done_task: None,
            start_next: false,
            options_open: false,
            jobs: None,
            show_jobs: false,
            only: false,
            stopping: false,
            skip: None,
            before: (0., 0),
            opening: None,
            trouble: None,
            browsing: false,
            advanced: false,
            running: false,
            state: "ready",
            detail: String::new(),
            progress: 0.,
            stage: "start".into(),
            episode: String::new(),
            seconds: 0,
            run_batch: false,
            report_ready: false,
            show_log: false,
            log: String::new(),
            log_shown: false,
            poll: None,
            settings_open: false,
            cache_used,
            cache_has,
            content_h: Rc::new(Cell::new(0.)),
            want_key: Cell::new((0, false, false, 0)),
            fitted: (0., 0.),
            pending: true,
            _appearance,
            _bounds,
            _visible,
            _boxes: subs,
            #[cfg(feature = "drive")]
            long: 0,
        };
        this.probe(0, 0, cx);
        this.probe(1, 0, cx);
        this.list_folders(0, cx);
        this
    }

    fn save(&self) {
        if let Err(e) = self.file.save(&self.options) {
            eprintln!("settings: cannot save: {e}");
        }
    }

    /// The reference's (0) or dub's (1) file was set: its track list is probed again.
    fn track_probe(&mut self, f: Field, delay_ms: u64, cx: &mut Context<Self>) {
        match f {
            Field::RefFile => self.probe(0, delay_ms, cx),
            Field::SrcFile => self.probe(1, delay_ms, cx),
            _ => {}
        }
    }

    /// Lists the audio tracks of the role's file in the background, `delay_ms` after the last call
    /// (typing): the old list goes at once, an answer for an older path is dropped.
    fn probe(&mut self, role: usize, delay_ms: u64, cx: &mut Context<Self>) {
        self.track_gen[role] += 1;
        let generation = self.track_gen[role];
        self.tracks[role].clear();
        self.probe_pending[role] = false;
        self.probing[role] = None;
        let path = if role == 0 { &self.options.ref_file } else { &self.options.src_file }.clone();
        if self.options.mode == 0 && path.trim().is_empty() {
            // no file: a saved track has nothing to belong to
            let track = if role == 0 { &mut self.options.ref_track } else { &mut self.options.src_track };
            *track = None;
        }
        if self.options.mode != 0 || path.trim().is_empty() {
            return;
        }
        self.probe_pending[role] = true;
        let root = self.root.clone();
        self.probing[role] = Some(cx.spawn(async move |this, cx| {
            if delay_ms > 0 {
                cx.background_executor().timer(Duration::from_millis(delay_ms)).await;
            }
            let name = ["ref", "src"][role];
            let found = cx.background_executor().spawn(async move { run::probe_tracks(&root, name, &path) }).await;
            this.update(cx, |t, cx| {
                if t.track_gen[role] != generation {
                    return;
                }
                // a saved track the file does not have is Automatic again
                let track = if role == 0 { &mut t.options.ref_track } else { &mut t.options.src_track };
                if !found.is_empty() && track.is_some_and(|v| !found.iter().any(|x| x.aidx == v)) {
                    *track = None;
                }
                t.probe_pending[role] = false;
                t.tracks[role] = found;
                cx.notify();
            })
            .ok();
        }));
    }

    /// The folder of `f` was set: the hand picks of its files go, the listing starts again.
    fn folder_changed(&mut self, f: Field, delay_ms: u64, cx: &mut Context<Self>) {
        let shared = self.options.src_dir.trim().is_empty(); // the dub's files are in the reference's folder
        match f {
            Field::RefDir => self.overrides.retain(|(role, _), _| *role == 1 && !shared),
            Field::SrcDir => self.overrides.retain(|(role, _), _| *role == 0),
            _ => return,
        }
        self.list_folders(delay_ms, cx);
    }

    /// Lists the audio tracks of the folders' pairs in the background, `delay_ms` after the last call
    /// (typing). One at a time: a newer call makes the running listing kill itself; the old answer goes at once.
    fn list_folders(&mut self, delay_ms: u64, cx: &mut Context<Self>) {
        self.list_gen += 1;
        let generation = self.list_gen;
        self.list_stamp.store(generation, Ordering::SeqCst);
        self.list_task = None;
        self.list_pending = false;
        self.listing = None;
        self.plan = None;
        self.only = false;
        if self.options.mode != 1 || self.options.ref_dir.trim().is_empty() {
            return;
        }
        self.list_pending = true;
        let (root, r, s) = (self.root.clone(), self.options.ref_dir.clone(), self.options.src_dir.clone());
        // the saved kinds go along: a kind no file has exactly comes back as a choice with its picks
        let kinds = core::track_map(&self.options.batch_track, &Overrides::new());
        let stamp = self.list_stamp.clone();
        let (out, ext) = (self.options.out_dir.clone(), self.options.ext());
        self.list_task = Some(cx.spawn(async move |this, cx| {
            if delay_ms > 0 {
                cx.background_executor().timer(Duration::from_millis(delay_ms)).await;
            }
            let found = cx
                .background_executor()
                .spawn(async move {
                    let l = run::list_folder(&root, &r, &s, (&out, ext), kinds.as_deref(), || stamp.load(Ordering::SeqCst) != generation)?;
                    let done = if core::is_remote(&out) { l.done.clone() } else { batch::done_before(&l.dubs(), &out, ext) };
                    Some((l, done))
                })
                .await;
            this.update(cx, |t, cx| {
                if t.list_gen != generation {
                    return;
                }
                t.list_pending = false;
                t.plan = found.as_ref().map(|(l, done)| Plan::new(l, done.clone()));
                t.listing = found.map(|f| f.0);
                cx.notify();
            })
            .ok();
        }));
    }

    fn set_state(&mut self, state: &'static str, detail: String) {
        self.state = state;
        self.detail = detail;
    }

    fn live_run(&self) -> Option<Arc<Mutex<Run>>> {
        self.slot.lock().unwrap().clone()
    }

    /// Sync: saves the choices, starts `lls` and polls it until it ends.
    fn start(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        self.settle_dub(window, cx);
        if self.options.mode == 1 {
            return self.start_folder(window, cx);
        }
        self.jobs = None;
        self.begin(window, cx);
    }

    /// Starts `lls` for the options (a folder: for the jobs that wait, or all of it without a list).
    fn begin(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.progress = 0.;
        self.stage = "start".into();
        self.episode.clear();
        self.seconds = 0;
        self.report_ready = false;
        self.stopping = false;
        // the run resolves the tracks itself: the map holds the chosen kinds and hand picks, listing or not
        let map = if self.options.mode == 1 { core::track_map(&self.options.batch_track, &self.overrides) } else { None };
        let pairs = self.jobs.as_mut().map(|j| j.pairs());
        match run::start_run(&self.options, &self.root, &self.file, map.as_deref(), pairs.as_deref()) {
            Err((state, detail)) => {
                self.set_state(state, detail);
                if let Some(j) = &mut self.jobs {
                    j.ended();
                }
            }
            Ok(r) => {
                *self.slot.lock().unwrap() = Some(r); // the old run (finished) goes with its job
                self.log_shown = false;
                self.set_state("running", String::new());
                self.run_batch = self.options.mode != 0;
                self.running = true;
                self.show_jobs = self.jobs.is_some();
                self.poll = Some(cx.spawn_in(window, async move |this, cx| {
                    // only while a run is live: it ends after it has handed over how the run finished
                    loop {
                        cx.background_executor().timer(Duration::from_millis(100)).await;
                        match this.update_in(cx, |t, window, cx| t.poll(window, cx)) {
                            Ok(true) => {}
                            _ => break,
                        }
                    }
                }));
            }
        }
        self.fit_later(window, cx);
        cx.notify();
    }

    /// Cancel: the kill runs on its own thread (taskkill takes a moment); the run's worker reports the end.
    fn cancel(&self) {
        if let Some(r) = self.live_run() {
            if r.lock().unwrap().running {
                std::thread::spawn(move || run::cancel_run(&r));
            }
        }
    }

    /// What the 100 ms timer does: the worker threads' results into the window. False: the run is over.
    fn poll(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(run) = self.live_run() else { return false };
        let mut r = run.lock().unwrap();
        let mut changed = false;
        // the log (up to 400k characters) only when it is visible and changed
        if self.show_log && (r.log_dirty || !self.log_shown) {
            self.log = tail(&r.log);
            r.log_dirty = false;
            changed = true;
        }
        self.log_shown = self.show_log;
        let mut more = true;
        let mut finished = false;
        if r.dirty {
            r.dirty = false;
            self.progress = r.progress;
            changed = true;
            for line in std::mem::take(&mut r.events) {
                if let Some(j) = &mut self.jobs {
                    j.event(&line);
                }
            }
            if let Some(f) = r.finished.take() {
                self.seconds = f.seconds;
                self.running = false;
                finished = true;
                self.set_state(f.state, f.detail);
                self.report_ready = f.report_ready;
                more = false;
            } else if r.running {
                self.stage = r.stage.clone();
                self.episode = r.episode.clone();
            }
        }
        // the time goes on while the engine is quiet
        if r.running && more {
            let seconds = r.started.map(|s| s.elapsed().as_secs() as i32).unwrap_or(0);
            changed |= seconds != self.seconds;
            self.seconds = seconds;
        }
        drop(r);
        if finished {
            (self.cache_used, self.cache_has) = run::cache_usage(&self.root); // not under the run's lock
            if self.jobs.is_some() {
                self.jobs_ended(window, cx);
            }
        }
        if changed {
            cx.notify();
        }
        more
    }

    fn toggle_log(&mut self, cx: &mut Context<Self>) {
        self.show_log = !self.show_log;
        // no poll while idle: the last run's log is read here
        if self.show_log && !self.running {
            if let Some(r) = self.live_run() {
                let mut r = r.lock().unwrap();
                self.log = tail(&r.log);
                r.log_dirty = false;
            }
        }
        self.log_shown = self.show_log;
        cx.notify();
    }

    fn open_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.settings_open = true;
        (self.cache_used, self.cache_has) = run::cache_usage(&self.root);
        window.focus(&self.back_focus, cx);
        cx.notify();
    }

    fn close_settings(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.settings_open = false;
        window.focus(&self.gear_focus, cx);
        self.pending = true;
        self.fit_later(window, cx);
        cx.notify();
    }

    fn clear_cache(&mut self, cx: &mut Context<Self>) {
        run::clear_cache(&self.root, self.running);
        (self.cache_used, self.cache_has) = run::cache_usage(&self.root);
        cx.notify();
    }

    /// Fits after the frame (a resize inside an update would reach the observers while the view is leased).
    fn fit_later(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let this = cx.weak_entity();
        window.defer(cx, move |window, cx| {
            this.update(cx, |t, cx| t.fit(window, cx)).ok();
        });
    }

    /// Resizes the window's height to what its content needs, unless the user chose another height, and
    /// keeps it above the bottom of the screen. While maximized, minimized or not on screen it waits.
    fn fit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let frame = winapi::frame(window);
        let content = self.content_h.get();
        if self.settings_open
            || content <= 0.
            || window.is_maximized()
            || window.is_fullscreen()
            || frame.as_ref().is_some_and(|f| f.iconic)
            || !window.is_visible()
        {
            self.pending = true;
            return;
        }
        let view = window.viewport_size();
        let (width, height) = (f32::from(view.width), f32::from(view.height));
        if width <= 0. || height <= 0. {
            self.pending = true;
            return;
        }
        self.pending = false;
        let (last, before) = self.fitted;
        if fit::user_chose(height, last, before) {
            return;
        }
        let show_detail = self.show_detail();
        let mut target = fit::wanted(content, self.show_log, fit::footer_h(show_detail));
        let mut moved = None;
        if let Some(f) = frame.as_ref().filter(|_| !HIDDEN.load(std::sync::atomic::Ordering::Relaxed)) {
            let (top, t) = fit::keep_on_screen(target, window.scale_factor(), f.top, f.deco, f.screen_top, f.monitor_bottom);
            if top != f.top {
                moved = Some((f.left, top));
            }
            target = t;
        }
        self.fitted = (target, height);
        if moved.is_some() || (target - height).abs() > 1. {
            window.defer(cx, move |window, _| {
                if let Some((x, y)) = moved {
                    winapi::move_to(window, x, y);
                }
                if (target - height).abs() > 1. {
                    window.resize(size(px(width), px(target)));
                }
            });
        }
    }

    /// What a path box says: the text is the option; leaving the dub's box settles it.
    fn box_event(&mut self, f: Field, ev: &TextBoxEvent, window: &mut Window, cx: &mut Context<Self>) {
        match ev {
            TextBoxEvent::Changed => {
                let text = self.boxes[slot(f)].read(cx).text().to_string();
                let old = f.get(&self.options).to_string();
                f.set(&mut self.options, text);
                self.options.file_changed(f, &old);
                self.track_probe(f, 400, cx);
                if f.get(&self.options) != old {
                    self.folder_changed(f, 400, cx);
                    if f == Field::OutDir {
                        self.look_done(400, cx);
                    }
                }
                if f == Field::OutFile {
                    self.options.out_set(&mut self.dub_base);
                }
                cx.notify();
            }
            TextBoxEvent::Left => {
                if f == Field::SrcFile {
                    self.settle_dub(window, cx);
                }
            }
        }
    }

    /// A typed or pasted dub: another one than before clears the output. Not settled while the
    /// box is blank, so that clearing it first and filling it later still compares with the old.
    fn settle_dub(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.options.dub_edited(&self.dub_base) {
            self.dub_base = self.options.src_file.clone();
            self.sync_boxes(window, cx);
        }
    }

    /// The options are the truth: the boxes that show something else are set.
    fn sync_boxes(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        for f in Field::ALL {
            let want = f.get(&self.options).to_string();
            let b = &self.boxes[slot(f)];
            if b.read(cx).text() != want {
                b.update(cx, |t, cx| t.set_text(&want, window, cx));
            }
        }
        cx.notify();
    }

    /// Tab into a text box selects what is in it.
    fn select_focused(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        for b in &self.boxes {
            if b.read(cx).is_focused(window) {
                b.update(cx, |t, cx| t.select_all(window, cx));
            }
        }
    }

    /// Opens the file dialog of `f`, one at a time; the field is fixed when it opens.
    fn browse(&mut self, f: Field, window: &mut Window, cx: &mut Context<Self>) {
        if self.browsing {
            return;
        }
        self.browsing = true;
        let d = self.options.dialog(f);
        let mut dialog = rfd::AsyncFileDialog::new().set_parent(&*window);
        if let Some(dir) = d.start_dir {
            dialog = dialog.set_directory(dir);
        }
        cx.spawn_in(window, async move |this, cx| {
            let picked = match d.kind {
                DialogKind::Open => {
                    dialog.add_filter("Audio or video", &MEDIA).add_filter("All files", &["*"]).pick_file().await
                }
                DialogKind::Save { ext, name } => dialog.add_filter(ext.to_uppercase(), &[ext]).set_file_name(name).save_file().await,
                DialogKind::Folder => dialog.pick_folder().await,
            };
            this.update_in(cx, |t, window, cx| {
                t.browsing = false;
                if let Some(p) = picked {
                    t.picked(f, &p.path().to_string_lossy(), window, cx);
                }
            })
            .ok();
        })
        .detach();
    }

    /// A path chosen for `f` in a dialog or dropped on it.
    fn picked(&mut self, f: Field, path: &str, window: &mut Window, cx: &mut Context<Self>) {
        let old = f.get(&self.options).to_string();
        self.options.browsed(f, path);
        self.options.file_changed(f, &old);
        self.track_probe(f, 0, cx);
        if f.get(&self.options) != old {
            self.folder_changed(f, 0, cx);
            if f == Field::OutDir {
                self.look_done(0, cx);
            }
        }
        if f == Field::OutFile {
            self.options.out_set(&mut self.dub_base);
        }
        if f == Field::SrcFile {
            self.dub_base = self.options.src_file.clone();
        }
        self.sync_boxes(window, cx);
    }

    /// Files (one episode) or folders dropped on the row of `onto`, or elsewhere: then they fill the
    /// reference and the dub that are still empty, in that order.
    fn dropped(&mut self, onto: Option<Field>, paths: &[PathBuf], window: &mut Window, cx: &mut Context<Self>) {
        if self.running || self.settings_open || self.show_jobs {
            return;
        }
        // typed text that has not left its box yet
        self.settle_dub(window, cx);
        let folder = self.options.mode == 1;
        let inputs = if folder { [Field::RefDir, Field::SrcDir] } else { [Field::RefFile, Field::SrcFile] };
        let into: Vec<Field> = match onto {
            Some(f) => vec![f],
            None => inputs.into_iter().filter(|f| f.get(&self.options).trim().is_empty()).collect(),
        };
        let fits = |p: &&PathBuf| if folder { Path::is_dir(p) } else { Path::is_file(p) };
        for (f, p) in into.into_iter().zip(paths.iter().filter(fits)) {
            self.picked(f, &p.to_string_lossy(), window, cx);
        }
    }
}

impl MainWindow {
    /// The Settings page: a back row and the scrolling sections (Appearance, Voice separation, About).
    fn settings_page(&mut self, c: theme::Colors, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let this = cx.entity();
        let o = &self.options;
        let running = self.running;
        let names = |v: &[&'static str]| -> Vec<SharedString> { v.iter().map(|s| SharedString::from(*s)).collect() };
        let row = || div().flex().flex_row().items_center().gap(px(10.));
        let caption = |text: SharedString| div().flex_1().min_w(px(40.)).whitespace_nowrap().child(text);
        let t = this.downgrade();

        let head = row()
            .flex_none()
            .child(Btn::new("back", "Back").focus(&self.back_focus).on_click(move |window, cx| {
                t.update(cx, |t, cx| t.close_settings(window, cx)).ok();
            }))
            .child("Settings")
            .into_any_element();

        let t = this.downgrade();
        let appearance = Section::new("Appearance")
            .child(
                row().child(caption("Theme".into())).child(
                    Dropdown::new("theme", "Theme", names(&["System", "Light", "Dark"]), o.theme.max(0) as usize)
                        .width(200.)
                        .min_width(120.)
                        .on_select(move |i, window, cx| {
                            t.update(cx, |t, cx| {
                                t.options.theme = i as i32;
                                Theme::set_choice(i as i32, cx);
                                window.defer(cx, |window, cx| theme::apply_caption(window, cx));
                                t.save();
                                cx.notify();
                            })
                            .ok();
                        }),
                ),
            );

        let t = this.downgrade();
        let voices = Section::new("Voice separation")
            .child(div().flex().flex_row().child(
                CheckBox::new("stem-cache", "Keep separated voices for faster repeats", o.stem_cache)
                    .enabled(!running)
                    .on_change(setter(&this, |o, v| o.stem_cache = v)),
            ))
            .child(
                row()
                    .child(div().flex_none().child("Cache size (GB)"))
                    .child(
                        Stepper::new("stem-cache-gb", "Cache size (GB)", o.stem_cache_gb, 1, 1000)
                            .enabled(o.stem_cache && !running)
                            .on_change(setter(&this, |o, v: i32| o.stem_cache_gb = v)),
                    )
                    .child(caption(format!("In use: {} GB", self.cache_used).into()).text_color(c.dim))
                    .child(Btn::new("clear-cache", "Clear cache").enabled(!running && self.cache_has).on_click(move |_, cx| {
                        t.update(cx, |t, cx| t.clear_cache(cx)).ok();
                    })),
            );

        let about = Section::new("About")
            .child(row().child(caption("LosslessSync".into())).child(div().text_color(c.dim).child("MIT license")))
            .child(div().text_color(c.dim).child("Syncs a dub to the original release."));

        vec![head, ScrollView::new("settings-sections").child(appearance).child(voices).child(about).into_any_element()]
    }
}

/// A callback that sets one option from a widget's value and redraws.
fn setter<T: 'static>(
    this: &Entity<MainWindow>,
    set: impl Fn(&mut Options, T) + 'static,
) -> impl Fn(T, &mut Window, &mut App) + 'static {
    let this = this.downgrade();
    move |v, _, cx| {
        this.update(cx, |t, cx| {
            set(&mut t.options, v);
            cx.notify();
        })
        .ok();
    }
}

/// The captions' column.
const LEAD: f32 = 110.;

impl Render for MainWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Sync was pressed while the folder was read
        if self.start_next && !self.list_pending {
            self.start_next = false;
            self.set_state("ready", String::new());
            let t = cx.weak_entity();
            window.defer(cx, move |window, cx| {
                t.update(cx, |t, cx| t.start(window, cx)).ok();
            });
        }
        let c = theme::colors(cx);
        let this = cx.entity();
        let o = &self.options;
        let running = self.running;
        let stems = o.pitch == 0 && o.engine == 0; // only "keep" uses the engine
        let folder = o.mode == 1;
        let names = |v: &[&'static str]| -> Vec<SharedString> { v.iter().map(|s| SharedString::from(*s)).collect() };
        let fills = names(&["Reference music and effects", "Reference audio, with dialogue", "Silence"]);
        let speeds = names(&["Automatic", "NTSC / film (23.976 fps)", "Film (24 fps)", "PAL (25 fps)"]);
        let engines = names(&["Separate the voice (stems)", "Signalsmith", "WSOLA"]);
        let bits = if o.format == 0 { names(&["16 bit", "24 bit"]) } else { names(&["16 bit", "24 bit", "32-bit float"]) };
        let rates = names(&["Same as the dub", "44.1 kHz", "48 kHz", "96 kHz"]);
        let row = || div().flex().flex_row().items_center().gap(px(8.));
        let lead = |text: &'static str| div().flex_none().w(px(LEAD)).whitespace_nowrap().text_color(c.dim).child(text);
        let cap = |text: &'static str| div().flex_none().whitespace_nowrap().text_color(c.dim).child(text);
        let indent = || div().flex_none().w(px(LEAD));

        // a caption, a text box and its Browse button; the output's has the format before the box
        // what is still missing, as the paths are now: it goes as they are filled
        if self.state.starts_with("need-") {
            self.state = core::missing(&self.options).unwrap_or("ready");
        }
        let state = self.state;
        let mut path_row = |field: Field, label: &'static str, hint: &'static str, id: &'static str, format: Option<Dropdown>| {
            let b = self.boxes[slot(field)].clone();
            b.update(cx, |t, _| t.configure(label.into(), hint.into(), !running, core::lacks(state, field)));
            let t = this.downgrade();
            row().child(lead(label)).children(format).child(b).child(Btn::new(id, "Browse...").enabled(!running).on_click(move |window, cx| {
                t.update(cx, |t, cx| t.browse(field, window, cx)).ok();
            }))
        };
        // the reference's and the dub's rows take what is dropped on them
        let pick = c.pick;
        let takes = |id: &'static str, field: Field, row: Div| {
            let t = this.downgrade();
            row.id(id).rounded(px(theme::RADIUS)).when(!running, |d| {
                d.drag_over::<ExternalPaths>(move |s, _, _, _| s.bg(pick)).on_drop(move |paths: &ExternalPaths, window, cx| {
                    t.update(cx, |t, cx| t.dropped(Some(field), paths.paths(), window, cx)).ok();
                })
            })
        };
        let show_row = |role: usize| core::show_track_row(self.tracks[role].len(), [o.ref_track, o.src_track][role], self.probe_pending[role]);
        // the audio tracks of a file with several: Automatic names the pick
        let track_row = |role: usize| {
            let tracks = &self.tracks[role];
            let first = match tracks.iter().find(|t| t.auto) {
                Some(t) => format!("{}: {}", "Automatic", t.label()),
                None => "Automatic".to_string(),
            };
            let chosen = if role == 0 { o.ref_track } else { o.src_track };
            // no list (file unavailable, probe failed): the chosen number alone, so it can be seen and reset
            let (labels, ids): (Vec<String>, Vec<u32>) = match (tracks.is_empty(), chosen) {
                (true, Some(v)) => (vec![(v + 1).to_string()], vec![v]),
                _ => (tracks.iter().map(|t| t.label()).collect(), tracks.iter().map(|t| t.aidx).collect()),
            };
            let items: Vec<SharedString> = std::iter::once(first).chain(labels).map(SharedString::from).collect();
            let index = chosen.and_then(|v| ids.iter().position(|a| *a == v)).map_or(0, |i| i + 1);
            row().child(lead("Audio track")).child(
                Dropdown::new(["ref-track", "src-track"][role], "Audio track", items, index)
                    .stretch(120.)
                    .enabled(!running)
                    .on_select(setter(&this, move |o, i: usize| {
                        let v = if i == 0 { None } else { ids.get(i - 1).copied() };
                        if role == 0 { o.ref_track = v } else { o.src_track = v }
                    })),
            )
        };
        // a folder's kinds of audio track (the engine matched each file)
        let show_frow = |role: usize| core::show_folder_row(self.listing.as_ref(), role, o.batch_track[role].is_some(), self.list_pending);
        let folder_row = |role: usize| {
            let chosen = &o.batch_track[role];
            let (mut labels, mut sigs): (Vec<String>, Vec<Sig>) = match self.listing.as_ref().filter(|l| !l.choices[role].is_empty()) {
                Some(l) => ((0..l.choices[role].len()).map(|i| l.choice_label(role, i)).collect(), l.choices[role].iter().map(|c| Sig::of(&c.track)).collect()),
                // no list (folder unavailable, listing failed): the saved kind alone, so it can be seen and reset
                None => chosen.iter().map(|s| (s.label(), s.clone())).unzip(),
            };
            // the chosen kind stays visible whatever the listing says (older than the choice, failed ...)
            if let Some(c) = chosen.as_ref().filter(|c| !sigs.contains(c)) {
                labels.push(c.label());
                sigs.push(c.clone());
            }
            let items: Vec<SharedString> = std::iter::once("Automatic".to_string()).chain(labels).map(SharedString::from).collect();
            let index = chosen.as_ref().and_then(|c| sigs.iter().position(|s| s == c)).map_or(0, |i| i + 1);
            row().child(lead(["Reference track", "Dub track"][role])).child(
                Dropdown::new(["batch-ref-track", "batch-src-track"][role], "Audio track", items, index)
                    .stretch(120.)
                    .enabled(!running)
                    .on_select(setter(&this, move |o, i: usize| {
                        o.batch_track[role] = if i == 0 { None } else { sigs.get(i - 1).cloned() };
                    })),
            )
        };
        let (f_ref, f_src, f_out) = if folder {
            (Field::RefDir, Field::SrcDir, Field::OutDir)
        } else {
            (Field::RefFile, Field::SrcFile, Field::OutFile)
        };

        let t = this.downgrade();
        let format = Dropdown::new("format", "Format", names(&["FLAC", "WAV"]), o.format.max(0) as usize)
            .width(84.)
            .min_width(84.)
            .enabled(!running)
            .on_select(move |i, window, cx| {
                t.update(cx, |t, cx| {
                    t.options.format = i as i32;
                    t.options.format_changed();
                    t.look_done(0, cx);
                    t.sync_boxes(window, cx);
                })
                .ok();
            });
        let (ref_hint, src_hint, out_hint) = if folder {
            ("Folder with the original episodes", "Same folder (EN/PT in the names)", "Folder for the results")
        } else {
            ("The original release", "The recording to sync", "Next to the dub")
        };
        let group = || div().flex().flex_col().gap(px(8.));
        let files = group()
            .child(takes("ref-row", f_ref, path_row(f_ref, "Reference", ref_hint, "browse-ref", None)))
            .when(!folder && show_row(0), |d| d.child(track_row(0)))
            .child(takes("dub-row", f_src, path_row(f_src, "Dub", src_hint, "browse-src", None)))
            .when(!folder && show_row(1), |d| d.child(track_row(1)))
            .child(path_row(f_out, "Output", out_hint, "browse-out", Some(format)));

        let sum = {
            let mut sum = vec![["Keep the pitch", "Restore the pitch"][(o.pitch != 0) as usize].to_string(), fills[(o.fill.max(0) as usize).min(fills.len() - 1)].to_string()];
            sum.extend(o.batch_track.iter().flatten().filter(|_| folder).map(|s| s.label()));
            sum.extend(o.enhance.then(|| "Enhance the dub".to_string()));
            sum.extend((!o.loudness).then(|| "Loudness as it is".to_string()));
            sum
        };
        let voices = stems || o.fill == 0 || o.enhance; // what needs the separated voices
        let needs_voices = |indented: bool| {
            (voices && !self.stems_ready).then(|| {
                let lls = if self.packaged { "losslesssync" } else { "lls" };
                let text = format!("Separating the voice needs “{lls} setup --stems” first");
                row().when(indented, |d| d.child(indent())).child(div().flex_1().min_w_0().text_color(c.warn).child(text))
            })
        };
        let no_voices = needs_voices(false);
        let options = group()
            .when(folder && show_frow(0), |d| d.child(folder_row(0)))
            .when(folder && show_frow(1), |d| d.child(folder_row(1)))
            .child(
                row()
                    .child(lead("Pitch"))
                    .child(
                        Radios::new("pitch", "Pitch", "Restore", "Keep", o.pitch)
                            .reversed(true)
                            .enabled(!running)
                            .on_change(setter(&this, |o, v: i32| o.pitch = v)),
                    )
                    // only a kept pitch uses the engine
                    .when(o.pitch == 0, |d| {
                        d.child(
                            Dropdown::new("engine", "Engine", engines, o.engine.max(0) as usize)
                                .width(250.)
                                .min_width(120.)
                                .enabled(!running)
                                .on_select(setter(&this, |o, i: usize| o.engine = i as i32)),
                        )
                    }),
            )
            .child(
                row().child(lead("Missing parts")).child(
                    Dropdown::new("fill", "Missing parts", fills, o.fill.max(0) as usize)
                        .width(250.)
                        .enabled(!running)
                        .on_select(setter(&this, |o, i: usize| o.fill = i as i32)),
                ),
            )
            .child(row().child(indent()).child(
                CheckBox::new("loudness", "Match the reference's loudness", o.loudness)
                    .enabled(!running)
                    .on_change(setter(&this, |o, v| o.loudness = v)),
            ))
            .child(row().child(indent()).child(
                CheckBox::new("enhance", "Enhance the dub's sound", o.enhance)
                    .enabled(!running)
                    .on_change(setter(&this, |o, v| o.enhance = v)),
            ))
            .children(needs_voices(true));

        // what is set behind the closed line
        let advanced = self.advanced;
        let set = {
            let base = Options::default();
            let mut set: Vec<String> = vec![];
            for (name, v, was) in [("Reference speed", o.ref_speed, base.ref_speed), ("Dub speed", o.dub_speed, base.dub_speed)] {
                if v != was {
                    set.push(format!("{name}: {}", speeds.get(v.max(0) as usize).cloned().unwrap_or_default()));
                }
            }
            for (list, v, was) in [(&bits, o.bit_depth, base.bit_depth), (&rates, o.sample_rate, base.sample_rate)] {
                if v != was {
                    set.extend(list.get(v.max(0) as usize).map(|s| s.to_string()));
                }
            }
            if o.verify_deep && stems {
                set.push("Deep check".into());
            }
            if folder && o.jobs != base.jobs {
                set.push(format!("{}: {}", "Episodes at the same time", o.jobs));
            }
            set.join("\u{2003}")
        };
        let sum = sum.into_iter().chain((!set.is_empty()).then(|| set.clone())).collect::<Vec<_>>().join("\u{2003}");
        let t = this.downgrade();
        let options = options.child(
            row()
                .child(indent())
                .child(Btn::new("advanced", "Advanced").disclosure(advanced, widgets::chevron(!advanced, c.dim)).on_click(move |_, cx| {
                    t.update(cx, |t, cx| {
                        t.advanced = !t.advanced;
                        cx.notify();
                    })
                    .ok();
                }))
                .when(!advanced && !set.is_empty(), |d| d.child(div().flex_1().min_w_0().truncate().text_color(c.dim).child(set))),
        );
        let options = options.when(advanced, |d| {
            d.child(
                row().child(lead("Reference speed")).child(
                    Dropdown::new("ref-speed", "Reference speed", speeds.clone(), o.ref_speed.max(0) as usize)
                        .width(250.)
                        .enabled(!running)
                        .on_select(setter(&this, |o, i: usize| o.ref_speed = i as i32)),
                ),
            )
            .child(
                row().child(lead("Dub speed")).child(
                    Dropdown::new("dub-speed", "Dub speed", speeds, o.dub_speed.max(0) as usize)
                        .width(250.)
                        .enabled(!running)
                        .on_select(setter(&this, |o, i: usize| o.dub_speed = i as i32)),
                ),
            )
            .child(
                row()
                    .child(lead("Bit depth"))
                    .child(
                        Dropdown::new("bit-depth", "Bit depth", bits, o.bit_depth.max(0) as usize)
                            .width(120.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.bit_depth = i as i32)),
                    )
                    .child(cap("Sample rate"))
                    .child(
                        Dropdown::new("sample-rate", "Sample rate", rates, o.sample_rate.max(0) as usize)
                            .width(160.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.sample_rate = i as i32)),
                    ),
            )
            .when(folder, |d| {
                d.child(row().child(indent()).child(cap("Episodes at the same time")).child(
                    Stepper::new("jobs", "Episodes at the same time", o.jobs, 1, 8)
                        .enabled(!running)
                        .on_change(setter(&this, |o, v: i32| o.jobs = v)),
                ))
            })
            // it checks what the separated voices hide
            .child(row().child(indent()).child(
                CheckBox::new("verify-deep", "Deep check", o.verify_deep)
                    .enabled(!running && stems)
                    .on_change(setter(&this, |o, v| o.verify_deep = v)),
            ))
        });

        #[cfg(feature = "drive")]
        let options = options.when(std::env::var_os("LLS_UI_DRIVE_LONG").is_some(), |options| {
            let t = this.downgrade();
            let items = (1..=24).map(|i| SharedString::from(format!("Item {i}"))).collect();
            options.child(row().child(lead("24 items")).child(
                Dropdown::new("long", "24 items", items, self.long).width(250.).on_select(move |i, _, cx| {
                    t.update(cx, |t, cx| {
                        t.long = i;
                        cx.notify();
                    })
                    .ok();
                }),
            ))
        });

        let top = {
            let t = this.downgrade();
            let t_mode = this.downgrade();
            div()
                .flex()
                .flex_row()
                .flex_none()
                .items_center()
                .justify_between()
                .child(
                    Radios::new("mode", "", "One episode", "Folder", o.mode)
                        .enabled(!running)
                        .on_change(move |v: i32, _, cx| {
                            t_mode
                                .update(cx, |t, cx| {
                                    t.options.mode = v;
                                    // the file rows come back: their track lists are looked at again
                                    t.probe(0, 0, cx);
                                    t.probe(1, 0, cx);
                                    t.list_folders(0, cx);
                                    cx.notify();
                                })
                                .ok();
                        }),
                )
                .child(
                    IconButton::new("settings", "Settings")
                        .glyph(widgets::gear(c.dim))
                        .focus_handle(self.gear_focus.clone())
                        .on_click(move |window, cx| {
                            t.update(cx, |t, cx| t.open_settings(window, cx)).ok();
                        }),
                )
        };

        let show_detail = self.show_detail();
        let has_run = run::has_run(self.state);
        // the wanted height changed (a toggled log, a detail line): fit after this frame
        let shown = |r: usize| !folder && core::show_track_row(self.tracks[r].len(), [self.options.ref_track, self.options.src_track][r], self.probe_pending[r]);
        let fshown = |r: usize| folder && core::show_folder_row(self.listing.as_ref(), r, self.options.batch_track[r].is_some(), self.list_pending);
        let rows = u8::from(shown(0)) | (u8::from(shown(1)) << 1) | (u8::from(fshown(0)) << 2) | (u8::from(fshown(1)) << 3);
        let key = (self.content_h.get().round() as i32, self.show_log, show_detail, rows);
        if self.want_key.get() != key {
            self.want_key.set(key);
            self.fit_later(window, cx);
        }
        let content = self.content_h.clone();
        let t = this.downgrade();
        let new_sections = || {
            let (content, t) = (content.clone(), t.clone());
            ScrollView::new(if self.show_jobs { "jobs" } else { "sections" }).on_content_height(move |h, window, cx| {
                content.set(f32::from(h));
                let t = t.clone();
                window.defer(cx, move |window, cx| {
                    t.update(cx, |t, cx| t.fit(window, cx)).ok();
                });
            })
        };
        let sections = new_sections().child(files);
        let sections = sections.children(folder.then(|| self.plan_list(c, cx)));
        let options = if folder {
            let t = this.downgrade();
            let open = self.options_open;
            div()
                .flex()
                .flex_col()
                .gap(px(8.))
                .child(
                    row()
                        .child(Btn::new("options", "Options").disclosure(open, widgets::chevron(!open, c.dim)).on_click(move |_, cx| {
                            t.update(cx, |t, cx| {
                                t.options_open = !t.options_open;
                                cx.notify();
                            })
                            .ok();
                        }))
                        .when(!open, |d| d.child(div().flex_1().min_w_0().pl(px(8.)).truncate().text_color(c.dim).child(sum))),
                )
                .children(no_voices.filter(|_| !open))
                .when(open, |d| d.child(options))
        } else {
            options
        };
        // the options stand a little apart from the files
        let sections = sections.child(options.pt(px(8.)));
        // a run's page takes the place of the files and the options
        let (top, sections) = if self.show_jobs {
            let (head, list) = self.jobs_page(c, cx);
            (head, new_sections().reveal(self.at_work()).child(div().flex().flex_col().children(list)))
        } else {
            (top, sections)
        };

        // the latest lines, anchored at the bottom (a batch's full logs are in its output folder)
        let log_panel = div()
            .relative()
            .flex_none()
            .h(px(150.))
            .rounded(px(theme::RADIUS))
            .bg(c.edit)
            .overflow_hidden()
            .child(
                div()
                    .absolute()
                    .left(px(10.))
                    .right(px(10.))
                    .top(px(8.))
                    .bottom(px(8.))
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .justify_end()
                    .font_family("Consolas")
                    .text_color(c.dim)
                    .whitespace_nowrap()
                    .children(
                        self.log
                            .lines()
                            .rev()
                            .take(12)
                            .collect::<Vec<_>>()
                            .into_iter()
                            .rev()
                            .map(|l| div().flex_none().h(px(17.)).child(if l.is_empty() { " " } else { l }.to_string())),
                    ),
            )
            .child(div().absolute().inset_0().rounded(px(theme::RADIUS)).border_1().border_color(c.edit_line));

        // the status on the left, the rail while a sync runs, the buttons on the right; the detail under them
        let listed = folder && self.jobs.is_some();
        let (sync, some) = match (folder, self.plan.is_some()) {
            (true, true) => {
                let n = self.plan_rows().iter().filter(|r| r.on).count();
                (format!("Sync {n}"), n > 0)
            }
            _ => ("Sync".to_string(), true),
        };
        let status = run::status_text(state, self.progress, &self.episode, &self.stage, self.seconds);
        let (tw, tc) = (this.downgrade(), this.downgrade());
        let footer = div()
            .flex_none()
            .h(px(fit::footer_h(show_detail)))
            .flex()
            .flex_col()
            .gap(px(6.))
            .when(self.show_jobs, |d| d.child(self.jobs_footer(c, cx)))
            .when(!self.show_jobs, |d| d.child(
                row()
                    .flex_none()
                    .child(div().flex_1().min_w_0().truncate().text_color(if state.starts_with("need-") { c.warn } else { c.dim }).child(status))
                    .when(running, |d| {
                        d.child(
                            div().relative().flex_none().w(px(160.)).h(px(4.)).rounded(px(2.)).bg(c.track).child(
                                div()
                                    .absolute()
                                    .top_0()
                                    .left_0()
                                    .h_full()
                                    .w(relative(self.progress.clamp(0., 1.)))
                                    .rounded(px(2.))
                                    .bg(c.accent),
                            ),
                        )
                    })
                    .when(!listed && (has_run || self.show_log), |d| {
                        let chevron = widgets::chevron(!self.show_log, c.dim);
                        d.child(Btn::new("show-log", "Show log").disclosure(self.show_log, chevron).on_click(move |_, cx| {
                            tw.update(cx, |t, cx| t.toggle_log(cx)).ok();
                        }))
                    })
                    .when(listed && !running, |d| {
                        let t = this.downgrade();
                        d.child(Btn::new("results", "Results").on_click(move |_, cx| {
                            t.update(cx, |t, cx| {
                                t.show_jobs = true;
                                t.only = t.jobs.as_ref().is_some_and(|j| j.jobs.iter().any(|x| x.flagged()));
                                t.set_state("done", String::new());
                                cx.notify();
                            })
                            .ok();
                        }))
                    })
                    .when(!listed && has_run && !running, |d| {
                        let t = this.downgrade();
                        d.child(Btn::new("open-folder", "Open folder").on_click(move |_, cx| {
                            t.update(cx, |t, _| {
                                let dir = t.live_run().and_then(|r| r.lock().unwrap().out_dir.clone());
                                if let Some(d) = dir.filter(|d| d.is_dir()) {
                                    run::open_path(&d);
                                }
                            })
                            .ok();
                        }))
                    })
                    .when(!listed && self.report_ready && !running, |d| {
                        let t = this.downgrade();
                        d.child(Btn::new("open-report", "Open report").on_click(move |_, cx| {
                            t.update(cx, |t, _| {
                                let p = t.live_run().and_then(|r| r.lock().unwrap().report.clone());
                                if let Some(p) = p {
                                    let root = t.root.clone();
                                    std::thread::spawn(move || run::open_report(&root, &p));
                                }
                            })
                            .ok();
                        }))
                    })
                    .child(
                        Btn::new("sync", if running { "Cancel".to_string() } else { sync })
                            .solid(!running)
                            .enabled(running || some)
                            .min_width(120.)
                            .on_click(move |window, cx| {
                                tc.update(cx, |t, cx| {
                                    if t.running {
                                        t.cancel();
                                    } else {
                                        t.start(window, cx);
                                    }
                                })
                                .ok();
                            }),
                    ),
            ))
            .when(show_detail, |d| {
                d.child(div().flex_none().h(px(30.)).overflow_hidden().text_color(c.dim).line_clamp(2).child(self.detail.clone()))
            });

        let mut root = div()
            .id("root")
            .track_focus(&self.focus)
            .on_action(cx.listener(|t, _: &Tab, window, cx| {
                widgets::set_keyboard(true, cx);
                window.focus_next(cx);
                t.select_focused(window, cx);
            }))
            .on_action(cx.listener(|t, _: &TabPrev, window, cx| {
                widgets::set_keyboard(true, cx);
                window.focus_prev(cx);
                t.select_focused(window, cx);
            }))
            // Esc closes the Settings page (an open dropdown takes it first and stops it)
            .on_key_down(cx.listener(|t, e: &KeyDownEvent, window, cx| {
                if t.settings_open && e.keystroke.key == "escape" {
                    widgets::set_keyboard(true, cx);
                    t.close_settings(window, cx);
                    cx.stop_propagation();
                }
            }))
            // Ctrl+Enter is Sync, before a focused button or box can take it; it never cancels
            .capture_key_down(cx.listener(|t, e: &KeyDownEvent, window, cx| {
                let m = &e.keystroke.modifiers;
                if e.keystroke.key != "enter" || !m.secondary(cx) || m.shift || m.alt {
                    return;
                }
                if !e.is_held && !t.running && !t.settings_open && !t.show_jobs {
                    t.start(window, cx);
                }
                cx.stop_propagation();
            }))
            // the whole window takes files and folders
            .on_drop(cx.listener(|t, paths: &ExternalPaths, window, cx| t.dropped(None, paths.paths(), window, cx)))
            .size_full()
            .flex()
            .flex_col()
            .p(px(16.))
            .gap(px(12.))
            .bg(c.window)
            .text_color(c.text)
            .text_size(px(13.));
        // the Settings page covers the window: the main content is not rendered, so it leaves the tab order
        root = if self.settings_open {
            root.children(self.settings_page(c, cx))
        } else {
            root.child(top).child(sections).when(self.show_log, |d| d.child(log_panel)).child(footer)
        };
        #[cfg(feature = "drive")]
        {
            root = root.on_action(cx.listener(|t, _: &ToggleEngine, _, cx| {
                t.options.engine = i32::from(t.options.engine == 0);
                cx.notify();
            }));
        }
        if let Some(font) = self.font {
            root = root.font_family(font);
        }
        root
    }
}

pub fn run(hidden: bool) {
    HIDDEN.store(hidden, std::sync::atomic::Ordering::Relaxed);
    let root = core::repo_root();
    let stems_ready = core::stems_ready(&root);
    let (file, options) = SettingsFile::load(core::settings_path(&root), stems_ready);
    let slot: Slot = Arc::default();
    let after = slot.clone();
    application().run(move |cx: &mut App| {
        cx.bind_keys([KeyBinding::new("tab", Tab, None), KeyBinding::new("shift-tab", TabPrev, None)]);
        widgets::bind_keys(cx);
        #[cfg(feature = "drive")]
        cx.bind_keys([KeyBinding::new("ctrl-e", ToggleEngine, None)]);
        #[cfg(target_os = "macos")]
        {
            cx.on_action(|_: &Quit, cx| cx.quit());
            cx.bind_keys([KeyBinding::new("cmd-q", Quit, None), KeyBinding::new("cmd-w", Quit, None)]);
            let quit = gpui::MenuItem::action("Quit LosslessSync", Quit);
            cx.set_menus([gpui::Menu { name: "LosslessSync".into(), items: vec![quit], disabled: false }]);
        }
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(720.), px(440.)), cx);
        let theme_choice = options.theme;
        let open = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(620.), px(300.))),
                focus: !hidden,
                app_id: cfg!(target_os = "linux").then(|| "io.github.Trick230.LosslessSync".into()),
                titlebar: Some(TitlebarOptions { title: Some("LosslessSync".into()), ..Default::default() }),
                ..Default::default()
            },
            move |window, cx| {
                Theme::install(theme_choice, window, cx);
                // gpui refuses bounds outside the display, so the window is made normally (no focus) and moved away at once
                if hidden {
                    winapi::move_to(window, winapi::virtual_left() - 800, 100);
                }
                let view = cx.new(|cx| MainWindow::new(options, file, root, slot.clone(), stems_ready, window, cx));
                // the options are saved when the window is asked to close, a typed dub settled first
                let saved = view.clone();
                window.on_window_should_close(cx, move |window, cx| {
                    saved.update(cx, |t, cx| {
                        t.settle_dub(window, cx);
                        t.save();
                        // nothing spawns after this; a running listing kills itself, and is gone before the window is
                        t.list_stamp.store(u64::MAX, Ordering::SeqCst);
                    });
                    run::wait_listing();
                    true
                });
                // Runs on every quit. At logoff gpui exits the process right after it, so run() never returns and
                // the windows still exist: save, stop the sync and wait for its temp folder to go. After a normal
                // close there is no window left: it was saved in on_window_should_close and the code after run() waits.
                // On macOS run() never returns (NSApp terminate), so the sync of a closed window is stopped here too.
                let (quit_view, quit_slot) = (view.clone(), slot);
                cx.on_app_quit(move |cx| {
                    let open = !cx.windows().is_empty();
                    if open {
                        quit_view.update(cx, |t, _| {
                            t.options.dub_edited(&t.dub_base); // a typed dub, settled as a close does
                            t.save();
                            t.list_stamp.store(u64::MAX, Ordering::SeqCst);
                        });
                    }
                    if open || cfg!(target_os = "macos") {
                        run::wait_listing();
                        let live = quit_slot.lock().unwrap().clone();
                        if let Some(r) = live {
                            // macOS sets no limit, and the hard kill comes after 5 s
                            run::shutdown(&r, Duration::from_secs(if cfg!(target_os = "macos") { 10 } else { 3 }));
                        }
                    }
                    async {}
                })
                .detach();
                // automated checks: LLS_UI_AUTOSTART=1 starts with the saved choices once the window is up
                if std::env::var_os("LLS_UI_AUTOSTART").is_some() {
                    let v = view.downgrade();
                    window
                        .spawn(cx, async move |cx| {
                            cx.background_executor().timer(Duration::from_millis(500)).await;
                            cx.update(|window, cx| {
                                v.update(cx, |t, cx| {
                                    t.show_log = true;
                                    t.start(window, cx);
                                })
                                .ok();
                            })
                            .ok();
                        })
                        .detach();
                }
                // and LLS_UI_CANCEL_AFTER=SECONDS presses Cancel then
                if let Some(s) = std::env::var("LLS_UI_CANCEL_AFTER").ok().and_then(|v| v.parse::<u64>().ok()) {
                    let v = view.downgrade();
                    window
                        .spawn(cx, async move |cx| {
                            cx.background_executor().timer(Duration::from_secs(s)).await;
                            cx.update(|_, cx| {
                                v.update(cx, |t, _| t.cancel()).ok();
                            })
                            .ok();
                        })
                        .detach();
                }
                #[cfg(feature = "drive")]
                crate::drive::start(window, cx);
                // the window's own handle is made with it: set the title bar once it is there
                window.defer(cx, |window, cx| theme::apply_caption(window, cx));
                view
            },
        );
        cx.spawn(async move |cx| {
            if let Err(e) = open.await {
                eprintln!("cannot open the window: {e:#}");
                if cfg!(target_os = "macos") {
                    std::process::exit(1); // run() never returns there
                }
                FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        if !hidden {
            cx.activate(true);
        }
    });
    run::wait_listing();
    // closing the window while a sync runs stops it too, and waits for its tmp folder to go
    let live = after.lock().unwrap().clone();
    if let Some(r) = live {
        run::shutdown(&r, Duration::from_secs(10));
    }
    if FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        std::process::exit(1);
    }
}
