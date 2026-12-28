// A folder's episodes in the window: the list before a run, and the page that shows the run and what is to
// review after it.
use gpui::{ElementId, FontWeight, Stateful};

use super::*;
use crate::theme::Colors;

/// A row's height, and how many show before the list scrolls.
const ROW: f32 = 36.;
const SHOWN: usize = 8;
/// The episode's column ("S01E02").
const KEY: f32 = 66.;

/// Runs `f` on the window from a control; the click stays with the control.
fn act(this: &Entity<MainWindow>, f: impl Fn(&mut MainWindow, &mut Window, &mut Context<MainWindow>) + 'static) -> impl Fn(&mut Window, &mut App) + 'static {
    let this = this.downgrade();
    move |window, cx| {
        cx.stop_propagation();
        this.update(cx, |t, cx| {
            f(t, window, cx);
            cx.notify();
        })
        .ok();
    }
}

fn line() -> Div {
    div().flex().flex_row().items_center().gap(px(8.))
}

fn strong(text: String) -> Div {
    div().flex_none().whitespace_nowrap().font_weight(FontWeight::SEMIBOLD).child(text)
}

fn count(n: usize) -> String {
    format!("{n} episode{}", if n == 1 { "" } else { "s" })
}

/// An episode's row: its number and its file, what is said at the right, and the chevron when it opens. `open`:
/// None when there is nothing to open.
struct Row {
    id: SharedString,
    key: String,
    file: String,
    faded: bool,
    said: String,
    warn: bool,
    open: Option<bool>,
}

impl Row {
    fn draw(self, first: Option<CheckBox>, toggle: impl Fn(&mut Window, &mut App) + Clone + 'static, c: Colors) -> Stateful<Div> {
        let label = batch::episode_label(&self.key);
        let name = if self.file.is_empty() { self.key.clone() } else { batch::file_name(&self.file).to_string() };
        let click = toggle.clone();
        let what = format!("Show {}", label.clone().unwrap_or_else(|| name.clone()));
        div()
            .id(ElementId::from(self.id.clone()))
            .relative()
            .flex_none()
            .h(px(ROW))
            .pl(px(8.))
            .pr(px(if self.open.is_some() { 0. } else { 12. }))
            .rounded(px(theme::RADIUS))
            .flex()
            .flex_row()
            .items_center()
            .gap(px(8.))
            .when(self.open.is_some(), |d| d.hover(|s| s.bg(c.ctl_hover)).on_click(move |_, window, cx| click(window, cx)))
            .children(first)
            .when_some(label, |d, l| d.child(strong(l).w(px(KEY)).when(self.faded, |d| d.text_color(c.dim))))
            .child(div().flex_1().min_w_0().truncate().when(self.faded, |d| d.text_color(c.dim)).child(name))
            .child(div().flex_none().max_w(px(260.)).truncate().text_color(if self.warn { c.warn } else { c.dim }).child(self.said))
            .when_some(self.open, |d, open| {
                d.child(IconButton::new(format!("{}-open", self.id), what).glyph(widgets::chevron(!open, c.dim)).on_click(move |window, cx| {
                    cx.stop_propagation();
                    toggle(window, cx);
                }))
            })
    }
}

/// What is under an open row, in line with its file.
fn under(id: String) -> Stateful<Div> {
    div().id(ElementId::from(SharedString::from(id))).flex().flex_col().flex_none().gap(px(8.)).pt(px(4.)).pb(px(12.)).pl(px(32.)).pr(px(8.))
}

impl MainWindow {
    pub(super) fn show_detail(&self) -> bool {
        // the rows say how each episode ended
        if self.jobs.is_some() && self.run_batch && matches!(self.state, "done" | "errors") {
            return false;
        }
        run::show_detail(self.state, &self.detail, self.run_batch)
    }

    /// The rows of the folder's list, as the choices stand.
    pub(super) fn plan_rows(&self) -> Vec<PlanRow> {
        match (&self.listing, &self.plan) {
            (Some(l), Some(p)) => {
                // a track picked by hand was looked at
                let mut checks = l.check_rows(&self.options.batch_track, &Overrides::new());
                checks.retain(|c| !self.overrides.contains_key(&(c.role, c.file.clone())));
                p.rows(l, &checks)
            }
            _ => vec![],
        }
    }

    /// Looks again which episodes are done, `delay_ms` after the last call (typing).
    pub(super) fn look_done(&mut self, delay_ms: u64, cx: &mut Context<Self>) {
        if core::is_remote(&self.options.out_dir) {
            self.list_folders(delay_ms, cx); // the listing says it
            return;
        }
        let Some(l) = &self.listing else { return };
        let (dubs, out, ext) = (l.dubs(), self.options.out_dir.clone(), self.options.ext());
        self.done_task = Some(cx.spawn(async move |this, cx| {
            if delay_ms > 0 {
                cx.background_executor().timer(Duration::from_millis(delay_ms)).await;
            }
            let done = cx.background_executor().spawn(async move { batch::done_before(&dubs, &out, ext) }).await;
            this.update(cx, |t, cx| {
                if let Some(p) = &mut t.plan {
                    p.set_done(done);
                }
                cx.notify();
            })
            .ok();
        }));
    }

    /// Sync in folder mode: the ticked episodes; it waits for a folder that is still being read.
    pub(super) fn start_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.start_next = self.list_pending;
        if self.list_pending {
            self.set_state("reading", String::new());
            cx.notify();
            return;
        }
        let rows = self.plan_rows();
        self.jobs = self.listing.as_ref().map(|l| Jobs::new(l, &rows, &core::abs(&self.options.out_dir), self.options.ext()));
        if self.jobs.as_ref().is_some_and(|j| j.jobs.is_empty()) {
            self.jobs = None;
            self.set_state("nothing", String::new());
            cx.notify();
            return;
        }
        (self.only, self.before, self.trouble) = (false, (0., 0), None);
        self.begin(window, cx);
        if !self.running {
            self.jobs = None; // it did not start: the status says why
        }
    }

    /// The run of the jobs is over: a skipped episode goes on with the next, else the list is final.
    pub(super) fn jobs_ended(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let skipped = self.skip.take();
        let Some(j) = &mut self.jobs else { return };
        if let Some(i) = skipped.filter(|_| self.state == "cancelled") {
            // it may have ended just before
            if matches!(j.jobs[i].state, State::Running { .. }) {
                j.jobs[i].state = State::Left("Skipped");
            }
            for r in j.running() {
                j.jobs[r].state = State::Waiting; // the next one had just begun
            }
            if j.waiting() > 0 && !self.stopping {
                self.before = (j.progress(), self.before.1 + self.seconds);
                self.begin(window, cx);
                return;
            }
            (self.state, self.detail) = ("done", String::new());
        }
        j.ended();
        self.seconds += self.before.1;
        self.only = j.jobs.iter().any(|x| x.flagged());
        j.open = None;
        self.look_done(0, cx);
    }

    fn skip(&mut self) {
        self.skip = self.jobs.as_ref().and_then(|j| j.running().first().copied());
        if self.skip.is_some() {
            self.cancel();
        }
    }

    fn stop_after(&mut self) {
        if self.live_run().is_some_and(|r| run::stop_after(&r, !self.stopping)) {
            self.stopping = !self.stopping;
        }
    }

    fn retry_failed(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(j) = &mut self.jobs {
            j.retry_failed();
            (self.only, self.before, self.trouble) = (false, (j.progress(), 0), None);
            self.begin(window, cx);
        }
    }

    fn leave_jobs(&mut self) {
        self.show_jobs = false;
        self.only = false;
        self.show_log = false;
        self.set_state("ready", String::new());
    }

    /// Makes the clip of a stretch and plays it with the system's player.
    fn listen(&mut self, job: usize, at: usize, cx: &mut Context<Self>) {
        let Some(j) = &self.jobs else { return };
        let Some((start, end, ..)) = j.jobs[job].why.get(at).and_then(|w| batch::stretch(w)) else { return };
        let (root, reference, dub) = (self.root.clone(), j.jobs[job].files[0].clone(), j.output(job));
        (self.opening, self.trouble) = (Some((job, at)), None);
        cx.spawn(async move |this, cx| {
            let made = cx.background_executor().spawn(async move { run::clip(&root, &reference, &dub, start, end) }).await;
            this.update(cx, |t, cx| {
                t.opening = None;
                match made {
                    Ok(p) => run::open_path(&p),
                    Err(e) => t.trouble = Some((job, e)),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// Listened to and good: nothing of the episode is to review any more, in its report too.
    fn accept(&mut self, job: usize, cx: &mut Context<Self>) {
        let Some(j) = &mut self.jobs else { return };
        let args = ["accept".to_string(), j.report(job, "json").to_string_lossy().into_owned()];
        let why = std::mem::take(&mut j.jobs[job].why);
        j.jobs[job].state = State::Ok;
        self.trouble = None;
        let root = self.root.clone();
        cx.spawn(async move |this, cx| {
            let said = cx.background_executor().spawn(async move { run::lls_output(&root, &args) }).await;
            this.update(cx, |t, cx| {
                match (said, &mut t.jobs) {
                    // it is as it was
                    (Err(e), Some(j)) if j.jobs.get(job).is_some_and(|x| x.state == State::Ok) => {
                        (j.jobs[job].state, j.jobs[job].why) = (State::Review, why);
                        t.trouble = Some((job, e));
                    }
                    _ => {}
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// The folder's episodes before a run: which ones, and what needs a look.
    pub(super) fn plan_list(&self, c: Colors, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let body = div().flex().flex_col().flex_none().pt(px(8.)).gap(px(4.));
        let (Some(l), Some(plan)) = (&self.listing, &self.plan) else {
            return if self.list_pending { body.child(line().h(px(ROW)).pl(px(10.)).text_color(c.dim).child("Reading the folder...")) } else { body };
        };
        let rows = self.plan_rows();
        let odd = rows.iter().filter(|r| r.problem.is_some()).count();
        let ready: Vec<usize> = rows.iter().filter(|r| r.ready).map(|r| r.ep).collect();
        let all = !ready.is_empty() && rows.iter().filter(|r| r.ready).all(|r| r.on);
        let only = self.only && odd > 0;
        let shown: Vec<PlanRow> = rows.iter().filter(|r| !only || r.problem.is_some()).cloned().collect();

        let tick_all = {
            let t = this.downgrade();
            CheckBox::new("all", "All episodes", all).bare().enabled(!ready.is_empty()).on_change(move |on, _, cx| {
                t.update(cx, |t, cx| {
                    if let Some(p) = &mut t.plan {
                        ready.iter().for_each(|ep| p.tick(*ep, on));
                    }
                    cx.notify();
                })
                .ok();
            })
        };
        let head = line()
            .h(px(theme::HEIGHT))
            .pl(px(8.))
            .child(tick_all)
            .child(strong(count(rows.len())))
            .when(odd > 0, |d| d.child(div().flex_none().pl(px(8.)).text_color(c.warn).child(format!("{odd} to check"))))
            .child(div().flex_1())
            .when(odd > 0 && rows.len() > SHOWN, |d| {
                let t = this.downgrade();
                d.child(Radios::new("plan-filter", "Episodes", "All", "To check", i32::from(only)).on_change(move |v: i32, _, cx| {
                    t.update(cx, |t, cx| {
                        t.only = v == 1;
                        cx.notify();
                    })
                    .ok();
                }))
            });

        let mut list: Vec<AnyElement> = vec![];
        let mut height = shown.len() as f32 * ROW;
        for r in &shown {
            let e = &l.episodes[r.ep];
            let (ep, open) = (r.ep, plan.open == Some(r.ep));
            let t = this.downgrade();
            let tick = CheckBox::new(format!("tick-{ep}"), format!("Sync {}", e.key), r.on).bare().enabled(r.ready).on_change(move |on, _, cx| {
                cx.stop_propagation();
                t.update(cx, |t, cx| {
                    if let Some(p) = &mut t.plan {
                        p.tick(ep, on);
                    }
                    cx.notify();
                })
                .ok();
            });
            let t = this.downgrade();
            let toggle = move |_: &mut Window, cx: &mut App| {
                t.update(cx, |t, cx| {
                    if let Some(p) = &mut t.plan {
                        p.open = (p.open != Some(ep)).then_some(ep);
                    }
                    cx.notify();
                })
                .ok();
            };
            let row = Row {
                id: format!("ep-{ep}").into(),
                key: e.key.clone(),
                file: e.files[if e.files[1].is_empty() { 0 } else { 1 }].clone(),
                faded: !r.on,
                said: r.problem.map_or(if r.done { "Done".into() } else { String::new() }, String::from),
                warn: r.problem.is_some(),
                open: Some(open),
            };
            list.push(row.draw(Some(tick), toggle, c).into_any_element());
            if open {
                height += 88. + 8.;
                list.push(self.plan_files(l, ep, c, &this).into_any_element());
            }
        }
        let list = if shown.len() <= SHOWN {
            div().flex().flex_col().children(list).into_any_element()
        } else {
            let h = height.min(SHOWN as f32 * ROW + ROW / 2.); // the half row says that there is more
            div().flex().flex_col().flex_none().h(px(h)).child(ScrollView::new("episodes").tight().children(list)).into_any_element()
        };
        let left = l.warnings.iter().filter(|w| w.starts_with("cannot tell")).count();
        body.child(head).child(list).when(left > 0, |d| {
            let text = format!("{left} file{} left out: no EN or PT in the name", if left == 1 { "" } else { "s" });
            d.child(line().pl(px(8.)).pt(px(4.)).text_color(c.dim).child(text))
        })
    }

    /// An episode's two files, each with its audio track when it has several.
    fn plan_files(&self, l: &Listing, ep: usize, c: Colors, this: &Entity<Self>) -> Stateful<Div> {
        let e = &l.episodes[ep];
        under(format!("files-{ep}")).children([0, 1].map(|role| {
            let own = &e.files[role];
            let mut files: Vec<String> = l.episodes.iter().map(|x| x.files[role].clone()).filter(|f| !f.is_empty()).collect();
            files.sort();
            let mut names: Vec<SharedString> = files.iter().map(|f| batch::file_name(f).to_string().into()).collect();
            if own.is_empty() {
                files.insert(0, String::new());
                names.insert(0, "Choose...".into());
            }
            let index = files.iter().position(|f| f == own).unwrap_or(0);
            let what = ["Reference", "Dub"][role];
            let t = this.downgrade();
            let file = Dropdown::new(format!("file-{ep}-{role}"), what, names, index).stretch(120.).on_select(move |i, _, cx| {
                t.update(cx, |t, cx| {
                    if let (Some(l), Some(p), Some(f)) = (&mut t.listing, &mut t.plan, files.get(i).filter(|f| !f.is_empty())) {
                        p.give(l, ep, role, f);
                    }
                    t.look_done(0, cx);
                    cx.notify();
                })
                .ok();
            });
            let tracks = e.tracks[role].clone();
            let track = (tracks.len() >= 2).then(|| {
                let pick = l.pick_of(ep, role, &self.options.batch_track[role], &self.overrides);
                let index = tracks.iter().position(|t| Some(t.aidx) == pick).unwrap_or(0);
                let labels = tracks.iter().map(|t| SharedString::from(t.label())).collect();
                let (t, file) = (this.downgrade(), own.clone());
                Dropdown::new(format!("track-{ep}-{role}"), format!("{what}'s audio track"), labels, index).width(220.).min_width(120.).on_select(move |i, _, cx| {
                    t.update(cx, |t, cx| {
                        if let Some(tr) = tracks.get(i) {
                            t.overrides.insert((role, file.clone()), (tr.aidx, Sig::of(tr)));
                        }
                        cx.notify();
                    })
                    .ok();
                })
            });
            line()
                .child(div().flex_none().w(px(KEY)).text_color(c.dim).child(what))
                .child(file)
                .children(track)
                .when(!e.errors[role].is_empty(), |d| d.child(div().flex_1().min_w_0().truncate().text_color(c.warn).child(e.errors[role].clone())))
        }))
    }

    /// The row of the episode at work, kept in view while nothing is open: its number and its place.
    pub(super) fn at_work(&self) -> Option<(usize, f32)> {
        let j = self.jobs.as_ref().filter(|j| self.running && j.open.is_none())?;
        j.running().first().map(|i| (*i, *i as f32 * ROW))
    }

    /// The page of a run: what stands above the list, and the list.
    pub(super) fn jobs_page(&self, c: Colors, cx: &mut Context<Self>) -> (Div, Vec<AnyElement>) {
        let this = cx.entity();
        let Some(j) = &self.jobs else { return (div(), vec![]) };
        let [ok, review, failed] = [j.count(|s| *s == State::Ok), j.count(|s| *s == State::Review), j.count(|s| *s == State::Failed)];
        let flagged = review + failed;
        let said = |n: usize, what: &str, color| (n > 0).then(|| div().flex_none().pl(px(8.)).text_color(color).child(format!("{n} {what}")));
        let only = self.only && flagged > 0;
        let (t, tl) = (this.downgrade(), this.downgrade());
        let head = line()
            .flex_none()
            .h(px(theme::HEIGHT))
            .when(!self.running, |d| d.child(Btn::new("jobs-back", "Back").on_click(act(&this, |t, _, _| t.leave_jobs()))))
            .child(strong(count(j.jobs.len())).pl(px(8.)))
            .children(said(ok, "OK", c.dim))
            .children(said(review, "to review", c.warn))
            .children(said(failed, "failed", c.warn))
            .children(said(j.count(|s| matches!(s, State::Left(_))), "not run", c.dim))
            .child(div().flex_1())
            .child(Btn::new("show-log", "Show log").disclosure(self.show_log, widgets::chevron(!self.show_log, c.dim)).on_click(move |_, cx| {
                tl.update(cx, |t, cx| t.toggle_log(cx)).ok();
            }))
            .when(flagged > 0 && !self.running, |d| {
                d.child(Radios::new("jobs-filter", "Episodes", "All", "To review", i32::from(only)).on_change(move |v: i32, _, cx| {
                    t.update(cx, |t, cx| {
                        t.only = v == 1;
                        cx.notify();
                    })
                    .ok();
                }))
            });

        let mut list: Vec<AnyElement> = vec![];
        for (i, x) in j.jobs.iter().enumerate().filter(|(_, x)| !only || x.flagged()) {
            let opens = x.flagged();
            let open = opens && j.open == Some(i);
            let t = this.downgrade();
            let toggle = move |_: &mut Window, cx: &mut App| {
                t.update(cx, |t, cx| {
                    if let Some(j) = &mut t.jobs {
                        j.open = (j.open != Some(i)).then_some(i);
                    }
                    cx.notify();
                })
                .ok();
            };
            let row = Row {
                id: format!("job-{i}").into(),
                key: x.key.clone(),
                file: x.files[1].clone(),
                faded: matches!(x.state, State::Waiting | State::Left(_)),
                said: batch::state_text(x),
                warn: x.flagged(),
                open: opens.then_some(open),
            };
            let bar = match x.state {
                State::Running { progress, .. } => Some(progress),
                _ => None,
            };
            let row = row.draw(None, toggle, c).when_some(bar, |d, p| {
                let rail = || div().h(px(2.)).rounded(px(1.));
                d.child(rail().absolute().left(px(8.)).right(px(12.)).bottom(px(1.)).bg(c.track).child(rail().w(relative(p)).bg(c.accent)))
            });
            list.push(row.into_any_element());
            if open {
                list.push(self.job_review(j, i, c, &this).into_any_element());
            }
        }
        (head, list)
    }

    /// What is to review of an episode, or why it failed.
    fn job_review(&self, j: &Jobs, job: usize, c: Colors, this: &Entity<Self>) -> Stateful<Div> {
        let x = &j.jobs[job];
        let failed = x.state == State::Failed;
        let busy = self.opening.is_some();
        let lines = x.why.iter().enumerate().map(|(at, why)| match batch::stretch(why) {
            Some((_, _, when, text)) => line()
                .child(div().flex_none().w(px(110.)).text_color(c.dim).child(when))
                .child(div().flex_1().min_w_0().truncate().child(text))
                .child(
                    Btn::new(format!("listen-{job}-{at}"), if self.opening == Some((job, at)) { "Opening..." } else { "Listen" })
                        .enabled(!busy)
                        .on_click(act(this, move |t, _, cx| t.listen(job, at, cx))),
                ),
            None => line().min_h(px(24.)).child(div().flex_1().min_w_0().child(batch::capital(why))),
        });
        let page = j.report(job, if failed { "log" } else { "html" });
        let root = self.root.clone();
        under(format!("review-{job}"))
            .pl(px(8.))
            .children(lines)
            .children(self.trouble.as_ref().filter(|t| t.0 == job).map(|t| div().text_color(c.warn).child(t.1.clone())))
            .child(
                line()
                    .when(!failed, |d| d.child(Btn::new(format!("accept-{job}"), "Mark as OK").enabled(!self.running).on_click(act(this, move |t, _, cx| t.accept(job, cx)))))
                    .child(Btn::new(format!("page-{job}"), if failed { "Open log" } else { "Open report" }).on_click(move |_, cx| {
                        cx.stop_propagation();
                        let (root, page) = (root.clone(), page.clone());
                        std::thread::spawn(move || run::open_report(&root, &page));
                    })),
            )
    }

    /// The status of a run's page, and its buttons.
    pub(super) fn jobs_footer(&self, c: Colors, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let Some(j) = &self.jobs else { return div() };
        let status = if self.running {
            let ended = j.jobs.len() - j.waiting() - j.running().len();
            let now = j.progress();
            let left = batch::time_left((now - self.before.0) / (1. - self.before.0).max(0.001), self.seconds);
            [Some(format!("{ended} of {}", j.jobs.len())), left].into_iter().flatten().collect::<Vec<_>>().join("\u{2003}")
        } else {
            match self.state {
                "done" | "errors" => format!("Done in {}", batch::duration(self.seconds)),
                s => run::status_text(s, 0., "", "", self.seconds),
            }
        };
        let alone = j.running().len() == 1 && j.waiting() > 0;
        let failed = j.count(|s| *s == State::Failed);
        line()
            .flex_none()
            .child(div().flex_1().min_w_0().truncate().text_color(c.dim).child(status))
            .when(self.running, |d| {
                d.when(alone && !self.stopping, |d| d.child(Btn::new("skip", "Skip this one").enabled(self.skip.is_none()).on_click(act(&this, |t, _, _| t.skip()))))
                    .when(j.waiting() > 0, |d| {
                        let text = if self.stopping { "Go on after this one" } else { "Stop after this one" };
                        d.child(Btn::new("stop-after", text).enabled(self.skip.is_none()).on_click(act(&this, |t, _, _| t.stop_after())))
                    })
                    .child(Btn::new("cancel", "Cancel").on_click(act(&this, |t, _, _| {
                        t.skip = None;
                        t.cancel();
                    })))
            })
            .when(!self.running, |d| {
                let (dir, report) = self.live_run().map(|r| {
                    let r = r.lock().unwrap();
                    (r.out_dir.clone(), r.report.clone().filter(|_| self.report_ready))
                }).unwrap_or_default();
                let root = self.root.clone();
                let dir = dir.filter(|d| !core::is_remote(&d.to_string_lossy()));
                d.children(dir.map(|p| Btn::new("open-folder", "Open folder").on_click(move |_, _| if p.exists() { run::open_path(&p) })))
                    .children(report.map(|p| {
                        Btn::new("open-report", "Open report").on_click(move |_, _| {
                            let (root, p) = (root.clone(), p.clone());
                            std::thread::spawn(move || run::open_report(&root, &p));
                        })
                    }))
                    .when(failed > 0, |d| d.child(Btn::new("retry", "Retry failed").solid(true).on_click(act(&this, |t, window, cx| t.retry_failed(window, cx)))))
            })
    }
}
