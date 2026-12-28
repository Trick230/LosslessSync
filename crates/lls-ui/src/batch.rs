// A folder's episodes (no GUI): what the list says of each before a run, which ones run, the files moved
// between them, and what the run says of each while it goes and at its end.
use std::path::{Path, PathBuf};

use crate::core::{json_str, CheckRow, Listing};
use crate::run::stage_text;

/// "s1e2" is shown as S01E02; None: the key is only the file's name.
pub fn episode_label(key: &str) -> Option<String> {
    let (s, e) = key.strip_prefix('s')?.split_once('e')?;
    let digits = |x: &str| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit());
    (digits(s) && digits(e)).then(|| format!("S{s:0>2}E{e:0>2}"))
}

pub fn file_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Where the engine writes an episode, without the extension: OUT/<the dub's name>_synced.
pub fn out_base(out_dir: &str, dub: &str) -> PathBuf {
    let stem = Path::new(file_name(dub)).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    crate::core::join(out_dir, &format!("{stem}_synced"))
}

fn with(base: &Path, ext: &str) -> PathBuf {
    let mut s = base.as_os_str().to_owned();
    s.push(format!(".{ext}"));
    PathBuf::from(s)
}

/// The dubs that are done already: the track and its report are there. Reads the disk.
pub fn done_before(dubs: &[String], out_dir: &str, ext: &str) -> Vec<String> {
    if out_dir.trim().is_empty() {
        return vec![];
    }
    let out_dir = crate::core::abs(out_dir);
    let there = |d: &&String| {
        let base = out_base(&out_dir, d);
        !d.is_empty() && with(&base, ext).is_file() && with(&base, "json").is_file()
    };
    dubs.iter().filter(there).cloned().collect()
}

/// The list before a run, over a folder's listing (same order).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    ticks: Vec<Option<bool>>, // by hand; None: as the row stands
    done: Vec<String>,        // done_before
    pub open: Option<usize>,  // the row whose files are shown
}

/// One row of the list before a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanRow {
    pub ep: usize,
    pub on: bool,
    pub ready: bool, // it has both files
    pub done: bool,
    pub problem: Option<&'static str>,
}

impl Plan {
    pub fn new(l: &Listing, done: Vec<String>) -> Plan {
        Plan { ticks: vec![None; l.episodes.len()], done, open: None }
    }

    pub fn set_done(&mut self, done: Vec<String>) {
        self.done = done;
    }

    /// The rows to show. A dub without a reference is left out while a reference of the same episode still
    /// lacks its dub: that row offers it.
    pub fn rows(&self, l: &Listing, checks: &[CheckRow]) -> Vec<PlanRow> {
        let lacks = |key: &str, role: usize| l.episodes.iter().any(|e| e.key == key && e.files[role].is_empty() && !e.files[1 - role].is_empty());
        let mut rows = vec![];
        for (ep, e) in l.episodes.iter().enumerate() {
            let [r, d] = [0, 1].map(|i| !e.files[i].is_empty());
            if (!r && !d) || (!r && lacks(&e.key, 1)) {
                continue;
            }
            let problem = match (r, d) {
                (false, _) => Some("No reference found"),
                (_, false) if lacks(&e.key, 0) => Some("Choose the dub"),
                (_, false) => Some("No dub found"),
                _ if !e.errors[0].is_empty() => Some("Cannot read the reference"),
                _ if !e.errors[1].is_empty() => Some("Cannot read the dub"),
                _ if checks.iter().any(|c| c.ep == ep) => Some("Another audio track"),
                _ => None,
            };
            let (ready, broken) = (r && d, e.errors.iter().any(|x| !x.is_empty()));
            let done = ready && self.done.contains(&e.files[1]);
            let on = ready && self.ticks.get(ep).copied().flatten().unwrap_or(!done && !broken);
            rows.push(PlanRow { ep, on, ready, done, problem });
        }
        rows
    }

    pub fn tick(&mut self, ep: usize, on: bool) {
        if let Some(t) = self.ticks.get_mut(ep) {
            *t = Some(on);
        }
    }

    /// A file chosen for an episode; the one it had goes where that file was.
    pub fn give(&mut self, l: &mut Listing, ep: usize, role: usize, file: &str) {
        let Some(from) = l.episodes.iter().position(|e| e.files[role] == file) else { return };
        if from != ep && ep < l.episodes.len() {
            l.swap(role, ep, from);
            for i in [ep, from] {
                self.ticks[i] = None;
            }
        }
    }
}

fn entry(key: &str, files: &[String; 2], redo: bool) -> String {
    format!("{{\"key\": {}, \"ref\": {}, \"src\": {}, \"redo\": {redo}}}", json_str(key), json_str(&files[0]), json_str(&files[1]))
}

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Waiting,
    Running { progress: f32, stage: String },
    Ok,
    Review,
    Failed,
    Left(&'static str), // skipped, or not reached
}

/// One episode of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub key: String,
    pub files: [String; 2],
    pub base: PathBuf, // its output and report, without the extension
    pub redo: bool,
    pub state: State,
    pub why: Vec<String>, // what is to review, or why it failed
}

impl Job {
    pub fn flagged(&self) -> bool {
        matches!(self.state, State::Review | State::Failed)
    }
}

/// A run's list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Jobs {
    pub jobs: Vec<Job>,
    kept: Vec<(String, [String; 2])>, // done before, only for the report
    order: Vec<Option<usize>>,        // the engine's numbers -> jobs
    ext: String,
    pub open: Option<usize>,
}

impl Jobs {
    pub fn new(l: &Listing, rows: &[PlanRow], out_dir: &str, ext: &str) -> Jobs {
        let mut j = Jobs { ext: ext.into(), ..Jobs::default() };
        for r in rows {
            let e = &l.episodes[r.ep];
            if r.on {
                let base = out_base(out_dir, &e.files[1]);
                j.jobs.push(Job { key: e.key.clone(), files: e.files.clone(), base, redo: r.done, state: State::Waiting, why: vec![] });
            } else if r.done {
                j.kept.push((e.key.clone(), e.files.clone()));
            }
        }
        j
    }

    /// The synced track of a job.
    pub fn output(&self, job: usize) -> PathBuf {
        with(&self.jobs[job].base, &self.ext)
    }

    /// Its report: "json", "html" or "log".
    pub fn report(&self, job: usize, kind: &str) -> PathBuf {
        with(&self.jobs[job].base, kind)
    }

    /// `--pairs` for what still waits; what is done goes along for the report.
    pub fn pairs(&mut self) -> String {
        let mut items = vec![];
        self.order.clear();
        for (i, j) in self.jobs.iter().enumerate() {
            let waits = j.state == State::Waiting;
            if waits || matches!(j.state, State::Ok | State::Review) {
                items.push(entry(&j.key, &j.files, waits && j.redo));
                self.order.push(waits.then_some(i));
            }
        }
        for (key, files) in &self.kept {
            items.push(entry(key, files, false));
            self.order.push(None);
        }
        format!("[{}]", items.join(", "))
    }

    /// A line of the engine: `N STATE ...`, separated by TABs.
    pub fn event(&mut self, line: &str) {
        let f: Vec<&str> = line.split('\t').collect();
        let at = f[0].parse::<usize>().ok().and_then(|n| self.order.get(n).copied().flatten());
        let Some(j) = at.and_then(|i| self.jobs.get_mut(i)) else { return };
        j.state = match f.get(1).copied() {
            // a late line of an episode that has ended
            Some("run") if !matches!(j.state, State::Waiting | State::Running { .. }) => return,
            Some("run") => State::Running {
                progress: f.get(2).and_then(|v| v.parse().ok()).unwrap_or(0f32).clamp(0., 1.),
                stage: f.get(3).unwrap_or(&"start").to_string(),
            },
            Some("ok") => State::Ok,
            Some("review") => State::Review,
            Some("failed") => State::Failed,
            _ => return,
        };
        if !matches!(j.state, State::Running { .. }) {
            j.why = f[2..].iter().map(|s| s.to_string()).collect();
        }
    }

    /// The run is over: what it did not get to says so.
    pub fn ended(&mut self) {
        for j in &mut self.jobs {
            match j.state {
                State::Waiting => j.state = State::Left("Not run"),
                State::Running { .. } => j.state = State::Left("Stopped"),
                _ => {}
            }
        }
    }

    pub fn count(&self, f: impl Fn(&State) -> bool) -> usize {
        self.jobs.iter().filter(|j| f(&j.state)).count()
    }

    pub fn waiting(&self) -> usize {
        self.count(|s| *s == State::Waiting)
    }

    pub fn running(&self) -> Vec<usize> {
        (0..self.jobs.len()).filter(|i| matches!(self.jobs[*i].state, State::Running { .. })).collect()
    }

    /// The failed ones wait again; the others stay as they are.
    pub fn retry_failed(&mut self) {
        for j in self.jobs.iter_mut().filter(|j| j.state == State::Failed) {
            (j.state, j.why) = (State::Waiting, vec![]);
        }
    }

    /// How much of the run is done.
    pub fn progress(&self) -> f32 {
        let part = |j: &Job| match j.state {
            State::Waiting => 0.,
            State::Running { progress, .. } => progress,
            _ => 1.,
        };
        self.jobs.iter().map(part).sum::<f32>() / self.jobs.len().max(1) as f32
    }
}

/// What a row says at its right.
pub fn state_text(j: &Job) -> String {
    match &j.state {
        State::Waiting => "Waiting".into(),
        State::Running { progress, stage } => format!("{}\u{2003}{}%", stage_text(stage), (progress * 100.).round()),
        State::Ok => "OK".into(),
        State::Review => "To review".into(),
        State::Failed => "Failed".into(),
        State::Left(why) => why.to_string(),
    }
}

/// "12:16-12:42 plays 2.00 s late": the stretch in seconds, its times and the rest; None: no times in it.
pub fn stretch(why: &str) -> Option<(f32, f32, String, String)> {
    let (when, text) = why.split_once(' ')?;
    let secs = |t: &str| t.split(':').try_fold(0f32, |a, p| p.parse::<u32>().ok().map(|v| a * 60. + v as f32)).filter(|_| t.contains(':'));
    let (a, b) = when.split_once('-').unwrap_or((when, when));
    let (start, end) = (secs(a)?, secs(b)?);
    Some((start, end.max(start + 2.), when.to_string(), capital(text)))
}

pub fn capital(text: &str) -> String {
    let mut c = text.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

/// "40 s", "14 min", "2 h 5 min".
pub fn duration(seconds: i32) -> String {
    match (seconds, (seconds + 30) / 60) {
        (s, _) if s < 90 => format!("{s} s"),
        (_, m) if m < 60 => format!("{m} min"),
        (_, m) if m % 60 == 0 => format!("{} h", m / 60),
        (_, m) => format!("{} h {} min", m / 60, m % 60),
    }
}

/// "about 6 min left", once enough is done to tell.
pub fn time_left(progress: f32, seconds: i32) -> Option<String> {
    if progress < 0.03 || seconds < 5 {
        return None;
    }
    Some(format!("about {} left", duration((seconds as f32 * (1. - progress) / progress).ceil() as i32)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{parse_listing, Overrides};

    /// 1: a pair; 2: no dub; 3: two dubs; 4: a dub alone.
    fn listing() -> Listing {
        let mut out = String::new();
        for (n, (key, r, s)) in [("s1e1", "/r/1.mkv", "/s/1.mkv"), ("s1e2", "/r/2.mkv", ""), ("s1e3", "/r/3.mkv", ""), ("s1e3", "", "/s/3a.mkv"), ("s1e3", "", "/s/3b.mkv"), ("s1e4", "", "/s/4.mkv")]
            .iter()
            .enumerate()
        {
            out += &format!("E\t{n}\t{key}\t{r}\t{s}\t\t\n");
            for (role, f) in [("ref", r), ("src", s)] {
                if !f.is_empty() {
                    out += &format!("T\t{n}\t{role}\t0\t1\tpor\tac3\t6\t5.1\t{f}\n");
                }
            }
        }
        out += "C\tsrc\t4\tpor\tac3\t6\t5.1\t\t0:1,-1:0,-1:0,0:1,0:0,0:1\n";
        parse_listing(&out)
    }

    fn view(p: &Plan, l: &Listing) -> Vec<(usize, bool, Option<&'static str>)> {
        p.rows(l, &[]).iter().map(|r| (r.ep, r.on, r.problem)).collect()
    }

    #[test]
    fn rows_say_what_is_missing_and_files_move() {
        let mut l = listing();
        let mut p = Plan::new(&l, vec![]);
        assert_eq!(view(&p, &l), [(0, true, None), (1, false, Some("No dub found")), (2, false, Some("Choose the dub")), (5, false, Some("No reference found"))]);
        p.give(&mut l, 2, 1, "/s/3b.mkv");
        assert_eq!(l.episodes[2].files, ["/r/3.mkv", "/s/3b.mkv"]);
        assert_eq!((l.episodes[2].tracks[1][0].title.as_str(), l.choices[1][0].picks[2]), ("/s/3b.mkv", (0, false)));
        // the dub left over is a row of its own now
        assert_eq!(view(&p, &l)[2..], [(2, true, None), (3, false, Some("No reference found")), (5, false, Some("No reference found"))]);
        // two pairs trade dubs
        p.give(&mut l, 0, 1, "/s/3b.mkv");
        assert_eq!((l.episodes[0].files[1].as_str(), l.episodes[2].files[1].as_str()), ("/s/3b.mkv", "/s/1.mkv"));
        assert_eq!(l.choice_label(1, 0), "POR, AC3, 5.1 (4/4)");
        // a check of the engine's marks the row, which still runs
        let checks = l.check_rows(&[None, None], &Overrides::new());
        assert!(p.rows(&l, &checks)[0].on);
    }

    #[test]
    fn done_ones_are_left_out_unless_ticked() {
        let l = listing();
        let mut p = Plan::new(&l, vec!["/s/1.mkv".into()]);
        let rows = p.rows(&l, &[]);
        assert!(rows[0].done && !rows[0].on);
        let one = "\"key\": \"s1e1\", \"ref\": \"/r/1.mkv\", \"src\": \"/s/1.mkv\"";
        let mut j = Jobs::new(&l, &rows, "/o", "flac");
        assert_eq!((j.jobs.len(), j.pairs()), (0, format!("[{{{one}, \"redo\": false}}]")));
        p.tick(0, true);
        let rows = p.rows(&l, &[]);
        let mut j = Jobs::new(&l, &rows, "/o", "flac");
        assert_eq!(j.pairs(), format!("[{{{one}, \"redo\": true}}]"));
        assert_eq!((j.output(0), j.report(0, "json")), (PathBuf::from("/o/1_synced.flac"), PathBuf::from("/o/1_synced.json")));
    }

    fn jobs(n: usize) -> Jobs {
        let job = |i: usize| Job { key: format!("s1e{i}"), files: [format!("r{i}"), format!("s{i}")], base: PathBuf::new(), redo: false, state: State::Waiting, why: vec![] };
        Jobs { jobs: (0..n).map(job).collect(), ..Jobs::default() }
    }

    #[test]
    fn events_fill_the_rows() {
        let mut j = jobs(4);
        j.pairs();
        j.event("0\trun\t0.5\tanchors");
        assert_eq!((state_text(&j.jobs[0]).as_str(), j.running()), ("Finding matches\u{2003}50%", vec![0]));
        assert_eq!(j.progress(), 0.125);
        j.event("0\treview\t0:08-1:19 no dub\t2:00 dropout");
        j.event("0\trun\t0.9\tverify"); // late
        assert_eq!((&j.jobs[0].state, j.jobs[0].why.len()), (&State::Review, 2));
        j.event("1\tfailed\tboom");
        j.event("9\tok");
        j.event("junk");
        j.event("2\trun\t0\tstart");
        // the one at work is skipped: what waits goes on, what is done is there for the report
        j.jobs[2].state = State::Left("Skipped");
        assert_eq!(j.pairs().matches("key").count(), 2);
        j.event("1\tok");
        assert_eq!(j.jobs[3].state, State::Ok);
        j.retry_failed();
        assert_eq!(j.waiting(), 1);
        j.ended();
        assert_eq!(j.jobs[1].state, State::Left("Not run"));
    }

    #[test]
    fn texts() {
        assert_eq!(episode_label("s1e2").as_deref(), Some("S01E02"));
        assert_eq!(episode_label("s01e123").as_deref(), Some("S01E123"));
        assert_eq!((episode_label("show"), episode_label("some e name")), (None, None));
        assert_eq!(file_name("D:\\a\\b.mkv"), "b.mkv");
        assert_eq!(stretch("12:16-12:42 plays 2.00 s late"), Some((736., 762., "12:16-12:42".into(), "Plays 2.00 s late".into())));
        assert_eq!(stretch("1:00:05 dropout").map(|s| (s.0, s.1)), Some((3605., 3607.)));
        assert_eq!((stretch("loose timing, p95 3.10 ms"), stretch("not verified")), (None, None));
        assert_eq!([40, 840, 3600, 7500].map(duration), ["40 s", "14 min", "1 h", "2 h 5 min"]);
        assert_eq!(time_left(0.5, 360).as_deref(), Some("about 6 min left"));
        assert_eq!(time_left(0.01, 360), None);
    }
}
