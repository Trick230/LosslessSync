// The window: the mode, the Reference, Dub, Output and Options sections.
use gpui::{
    actions, div, prelude::*, px, size, App, Bounds, Context, Entity, FocusHandle, Font, KeyBinding, SharedString, Subscription,
    TextRun, TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use lls_ui_gpui::core::{self, DialogKind, Field, Options, SettingsFile, MEDIA};
use lls_ui_gpui::i18n::{self, tr};

use crate::theme::{self, Theme};
use crate::widgets::{
    self, Btn, CheckBox, Dropdown, IconButton, Radios, ScrollView, Section, Stepper, TextBox, TextBoxEvent,
};

actions!(lls_ui, [Tab, TabPrev]);
#[cfg(feature = "drive")]
actions!(lls_ui_drive, [ToggleEngine]);

/// Set when the window could not be opened: the process then exits non-zero.
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct MainWindow {
    options: Options,
    file: SettingsFile,
    stems_ready: bool,
    font: Option<&'static str>,
    focus: FocusHandle,
    boxes: [Entity<TextBox>; 6], // in Field::ALL order
    dub_base: String,            // the dub the output was made for: what a typed dub is compared with
    browsing: bool,              // a file dialog is open
    _appearance: Subscription,
    _boxes: Vec<Subscription>,
    #[cfg(feature = "drive")]
    long: usize, // the test list of 24 items
}

fn slot(f: Field) -> usize {
    Field::ALL.iter().position(|x| *x == f).unwrap_or(0)
}

impl MainWindow {
    fn new(options: Options, file: SettingsFile, stems_ready: bool, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        // gpui resets the title bar's scheme when the system's changes: apply ours again after it
        let _appearance = cx.observe_window_appearance(window, |_, window, cx| {
            Theme::system_changed(window, cx);
            window.defer(cx, |window, cx| theme::apply_caption(window, cx));
            cx.notify();
        });
        let mut subs = vec![];
        let boxes = Field::ALL.map(|f| {
            let b = cx.new(|cx| TextBox::new(window, cx));
            b.update(cx, |t, cx| t.set_text(f.get(&options), window, cx));
            subs.push(cx.subscribe_in(&b, window, move |this, _, ev: &TextBoxEvent, window, cx| this.box_event(f, ev, window, cx)));
            b
        });
        MainWindow {
            font: i18n::ui_font(i18n::code(options.language)),
            dub_base: options.src_file.clone(),
            options,
            file,
            stems_ready,
            focus,
            boxes,
            browsing: false,
            _appearance,
            _boxes: subs,
            #[cfg(feature = "drive")]
            long: 0,
        }
    }

    fn save(&self) {
        if let Err(e) = self.file.save(&self.options) {
            eprintln!("settings: cannot save: {e}");
        }
    }

    /// What a path box says: the text is the option; leaving the dub's box settles it.
    fn box_event(&mut self, f: Field, ev: &TextBoxEvent, window: &mut Window, cx: &mut Context<Self>) {
        match ev {
            TextBoxEvent::Changed => {
                let text = self.boxes[slot(f)].read(cx).text().to_string();
                f.set(&mut self.options, text);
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
                    dialog.add_filter(tr("Audio or video"), &MEDIA).add_filter(tr("All files"), &["*"]).pick_file().await
                }
                DialogKind::Save { ext, name } => dialog.add_filter(ext.to_uppercase(), &[ext]).set_file_name(name).save_file().await,
                DialogKind::Folder => dialog.pick_folder().await,
            };
            this.update_in(cx, |t, window, cx| {
                t.browsing = false;
                if let Some(p) = picked {
                    t.options.browsed(f, &p.path().to_string_lossy());
                    if f == Field::OutFile {
                        t.options.out_set(&mut t.dub_base);
                    }
                    if f == Field::SrcFile {
                        t.dub_base = t.options.src_file.clone();
                    }
                    t.sync_boxes(window, cx);
                }
            })
            .ok();
        })
        .detach();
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

/// The width of a text in the window's font (the captions' column).
fn measure(window: &Window, font: Option<&'static str>, text: &str) -> gpui::Pixels {
    let style = window.text_style();
    let mut f: Font = style.font();
    if let Some(family) = font {
        f.family = family.into();
    }
    let run = TextRun { len: text.len(), font: f, color: style.color, background_color: None, underline: None, strikethrough: None };
    window.text_system().shape_line(SharedString::from(text.to_string()), px(13.), &[run], None).width
}

impl Render for MainWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let c = theme::colors(cx);
        let this = cx.entity();
        let o = &self.options;
        let running = false; // phase 3
        let stems = o.pitch == 0 && o.engine == 0; // only "keep" uses the engine
        let folder = o.mode == 1;
        let names = |v: &[&'static str]| -> Vec<SharedString> { v.iter().map(|s| SharedString::from(*s)).collect() };
        let fills = names(&[tr("Reference music and effects"), tr("Reference audio, with dialogue"), tr("Silence")]);
        let speeds = names(&[tr("Automatic"), tr("NTSC / film (23.976 fps)"), tr("Film (24 fps)"), "PAL (25 fps)"]);
        let engines = names(&[tr("Separate the voice (stems)"), "Signalsmith", "WSOLA", "Rubber Band"]);
        let bits = if o.format == 0 { names(&["16 bit", "24 bit"]) } else { names(&["16 bit", "24 bit", tr("32-bit float")]) };
        let rates = names(&[tr("Same as the dub"), "44.1 kHz", "48 kHz", "96 kHz"]);
        let cap_w = px(100.).max(measure(window, self.font, tr("Speed"))).max(measure(window, self.font, tr("Pitch")));
        let cap = |text: &'static str| div().flex_none().whitespace_nowrap().child(text);
        let wide = |text: &'static str| div().flex_none().w(cap_w).whitespace_nowrap().child(text);
        let row = || div().flex().flex_row().items_center().gap(px(6.));
        let spacer = |w: f32| div().flex_none().w(px(w)).h(px(1.));

        // one text box and its Browse button
        let mut path_row = |field: Field, label: &'static str, hint: &'static str, id: &'static str| {
            let b = self.boxes[slot(field)].clone();
            b.update(cx, |t, _| t.configure(label.into(), hint.into(), !running));
            let t = this.downgrade();
            row().child(b).child(Btn::new(id, tr("Browse...")).enabled(!running).on_click(move |window, cx| {
                t.update(cx, |t, cx| t.browse(field, window, cx)).ok();
            }))
        };
        let (f_ref, f_src, f_out) = if folder {
            (Field::RefDir, Field::SrcDir, Field::OutDir)
        } else {
            (Field::RefFile, Field::SrcFile, Field::OutFile)
        };

        let reference = Section::new(tr("Reference"))
            .child(path_row(f_ref, tr("Reference"), if folder { tr("Folder with the original episodes") } else { tr("The original release") }, "browse-ref"))
            .child(
                row()
                    .child(wide(tr("Speed")))
                    .child(
                        Dropdown::new("ref-speed", tr("Reference speed"), speeds.clone(), o.ref_speed.max(0) as usize)
                            .width(220.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.ref_speed = i as i32)),
                    ),
            );
        let dub = Section::new(tr("Dub"))
            .child(path_row(f_src, tr("Dub"), if folder { tr("Same folder (EN/PT in the names)") } else { tr("The recording to sync") }, "browse-src"))
            .child(
                row()
                    .child(wide(tr("Speed")))
                    .child(
                        Dropdown::new("dub-speed", tr("Dub speed"), speeds, o.dub_speed.max(0) as usize)
                            .width(220.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.dub_speed = i as i32)),
                    ),
            )
            .child(
                row()
                    .child(wide(tr("Pitch")))
                    .child(
                        Radios::new("pitch", tr("Pitch"), tr("Restore"), tr("Keep"), o.pitch)
                            .reversed(true)
                            .enabled(!running)
                            .on_change(setter(&this, |o, v: i32| o.pitch = v)),
                    )
                    .child(spacer(10.))
                    .child(cap(tr("Engine")))
                    .child(
                        Dropdown::new("engine", tr("Engine"), engines, o.engine.max(0) as usize)
                            .stretch(120.)
                            .enabled(!running && o.pitch == 0)
                            .on_select(setter(&this, |o, i: usize| o.engine = i as i32)),
                    ),
            )
            .when(stems && !self.stems_ready, |s| {
                s.child(div().text_color(c.warn).child(tr("Separating the voice needs “lls setup --stems” first")))
            });
        let t = this.downgrade();
        let output = Section::new(tr("Output"))
            .child(path_row(f_out, tr("Output"), if folder { tr("Folder for the results") } else { tr("Next to the dub") }, "browse-out"))
            .child(
                row()
                    .child(cap(tr("Format")))
                    .child(
                        Dropdown::new("format", tr("Format"), names(&["FLAC", "WAV"]), o.format.max(0) as usize)
                            .width(76.)
                            .min_width(84.)
                            .enabled(!running)
                            .on_select(move |i, window, cx| {
                                t.update(cx, |t, cx| {
                                    t.options.format = i as i32;
                                    t.options.format_changed();
                                    t.sync_boxes(window, cx);
                                })
                                .ok();
                            }),
                    )
                    .child(spacer(6.))
                    .child(cap(tr("Bit depth")))
                    .child(
                        Dropdown::new("bit-depth", tr("Bit depth"), bits, o.bit_depth.max(0) as usize)
                            .width(110.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.bit_depth = i as i32)),
                    )
                    .child(spacer(6.))
                    .child(cap(tr("Sample rate")))
                    .child(
                        Dropdown::new("sample-rate", tr("Sample rate"), rates, o.sample_rate.max(0) as usize)
                            .width(130.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.sample_rate = i as i32)),
                    ),
            );
        let options = Section::new(tr("Options"))
            .child(row().child(
                CheckBox::new("loudness", tr("Match the reference's loudness"), o.loudness)
                    .enabled(!running)
                    .on_change(setter(&this, |o, v| o.loudness = v)),
            ))
            .child(row().child(
                CheckBox::new("verify-deep", tr("Deep check"), o.verify_deep)
                    .enabled(!running && stems)
                    .on_change(setter(&this, |o, v| o.verify_deep = v)),
            ))
            .child(row().child(
                CheckBox::new("enhance", tr("Enhance the dub's sound"), o.enhance)
                    .enabled(!running)
                    .on_change(setter(&this, |o, v| o.enhance = v)),
            ))
            .child(
                row()
                    .h(px(30.))
                    .child(cap(tr("Missing parts")))
                    .child(
                        Dropdown::new("fill", tr("Missing parts"), fills, o.fill.max(0) as usize)
                            .width(250.)
                            .enabled(!running)
                            .on_select(setter(&this, |o, i: usize| o.fill = i as i32)),
                    ),
            )
            .when((o.fill == 0 || o.enhance) && !stems && !self.stems_ready, |s| {
                s.child(div().text_color(c.warn).child(tr("Separating the voice needs “lls setup --stems” first")))
            })
            .when(folder, |s| {
                s.child(row().child(cap(tr("Episodes at the same time"))).child(
                    Stepper::new("jobs", tr("Episodes at the same time"), o.jobs, 1, 8)
                        .enabled(!running)
                        .on_change(setter(&this, |o, v: i32| o.jobs = v)),
                ))
            });

        #[cfg(feature = "drive")]
        let options = options.when(std::env::var_os("LLS_UI_DRIVE_LONG").is_some(), |options| {
            let t = this.downgrade();
            let items = (1..=24).map(|i| SharedString::from(format!("Item {i}"))).collect();
            options.child(row().h(px(30.)).child(cap("24 items")).child(
                Dropdown::new("long", "24 items", items, self.long).width(250.).on_select(move |i, _, cx| {
                    t.update(cx, |t, cx| {
                        t.long = i;
                        cx.notify();
                    })
                    .ok();
                }),
            ))
        });

        let top = div()
            .flex()
            .flex_row()
            .flex_none()
            .items_center()
            .justify_between()
            .h(px(30.))
            .child(
                Radios::new("mode", "", tr("One episode"), tr("Folder"), o.mode)
                    .enabled(!running)
                    .on_change(setter(&this, |o, v: i32| o.mode = v)),
            )
            .child(IconButton::new("settings", tr("Settings"))
                    .glyph(widgets::gear(c.dim))
                    // the Settings page comes with phase 3
                    .on_click(|_, _| {}));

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
            .size_full()
            .flex()
            .flex_col()
            .p(px(10.))
            .gap(px(8.))
            .bg(c.window)
            .text_color(c.text)
            .text_size(px(13.))
            .child(top)
            .child(ScrollView::new("sections").child(reference).child(dub).child(output).child(options));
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

pub fn run() {
    let root = core::repo_root();
    let (file, options) = SettingsFile::load(core::settings_path(&root));
    i18n::set_language(options.language);
    let stems_ready = core::stems_ready(&root);
    application().run(move |cx: &mut App| {
        cx.bind_keys([KeyBinding::new("tab", Tab, None), KeyBinding::new("shift-tab", TabPrev, None)]);
        widgets::bind_keys(cx);
        #[cfg(feature = "drive")]
        cx.bind_keys([KeyBinding::new("ctrl-e", ToggleEngine, None)]);
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(640.), px(590.)), cx);
        let theme_choice = options.theme;
        let open = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(560.), px(300.))),
                titlebar: Some(TitlebarOptions { title: Some("LosslessSync".into()), ..Default::default() }),
                ..Default::default()
            },
            move |window, cx| {
                Theme::install(theme_choice, window, cx);
                let view = cx.new(|cx| MainWindow::new(options, file, stems_ready, window, cx));
                // the options are saved when the window is asked to close, a typed dub settled first
                let saved = view.clone();
                window.on_window_should_close(cx, move |window, cx| {
                    saved.update(cx, |t, cx| {
                        t.settle_dub(window, cx);
                        t.save();
                    });
                    true
                });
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
                FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true);
    });
    if FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        std::process::exit(1);
    }
}
