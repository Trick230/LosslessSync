// The window: phase 1 shows the Options section.
use gpui::{
    actions, div, prelude::*, px, size, App, Bounds, Context, Entity, FocusHandle, KeyBinding, SharedString,
    Subscription, TitlebarOptions, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use lls_ui_gpui::core::{self, Options, SettingsFile};
use lls_ui_gpui::i18n::{self, tr};

use crate::theme::{self, Theme};
use crate::widgets::{self, CheckBox, Dropdown, Section};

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
    _appearance: Subscription,
    #[cfg(feature = "drive")]
    long: usize, // the test list of 24 items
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
        MainWindow {
            font: i18n::ui_font(i18n::code(options.language)), options, file, stems_ready, focus, _appearance,
            #[cfg(feature = "drive")]
            long: 0,
        }
    }

    fn save(&self) {
        if let Err(e) = self.file.save(&self.options) {
            eprintln!("settings: cannot save: {e}");
        }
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

impl Render for MainWindow {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let c = theme::colors(cx);
        let this = cx.entity();
        let o = &self.options;
        let stems = o.pitch == 0 && o.engine == 0; // only "keep" uses the engine
        let fills: Vec<SharedString> = [
            tr("Reference music and effects"),
            tr("Reference audio, with dialogue"),
            tr("Silence"),
        ]
        .map(SharedString::from)
        .into();
        let cap = |text: &'static str| div().flex_none().whitespace_nowrap().child(text);
        let row = || div().flex().flex_row().items_center().gap(px(6.));

        let options = Section::new(tr("Options"))
            .child(row().child(
                CheckBox::new("loudness", tr("Match the reference's loudness"), o.loudness)
                    .on_change(setter(&this, |o, v| o.loudness = v)),
            ))
            .child(row().child(
                CheckBox::new("verify-deep", tr("Deep check"), o.verify_deep)
                    .enabled(stems)
                    .on_change(setter(&this, |o, v| o.verify_deep = v)),
            ))
            .child(row().child(
                CheckBox::new("enhance", tr("Enhance the dub's sound"), o.enhance)
                    .on_change(setter(&this, |o, v| o.enhance = v)),
            ))
            .child(
                row()
                    .h(px(30.))
                    .child(cap(tr("Missing parts")))
                    .child(
                        Dropdown::new("fill", tr("Missing parts"), fills, o.fill.max(0) as usize)
                            .width(250.)
                            .on_select(setter(&this, |o, i: usize| o.fill = i as i32)),
                    ),
            )
            .when((o.fill == 0 || o.enhance) && !stems && !self.stems_ready, |s| {
                s.child(div().text_color(c.warn).child(tr("Separating the voice needs “lls setup --stems” first")))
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

        let mut root = div()
            .id("root")
            .track_focus(&self.focus)
            .on_action(cx.listener(|_, _: &Tab, window, cx| {
                widgets::set_keyboard(true, cx);
                window.focus_next(cx);
            }))
            .on_action(cx.listener(|_, _: &TabPrev, window, cx| {
                widgets::set_keyboard(true, cx);
                window.focus_prev(cx);
            }))
            .size_full()
            .flex()
            .flex_col()
            .p(px(10.))
            .gap(px(8.))
            .bg(c.window)
            .text_color(c.text)
            .text_size(px(13.))
            .child(options);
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
        #[cfg(feature = "drive")]
        cx.bind_keys([KeyBinding::new("ctrl-e", ToggleEngine, None)]);
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(640.), px(230.)), cx);
        let theme_choice = options.theme;
        let open = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                window_min_size: Some(size(px(560.), px(160.))),
                titlebar: Some(TitlebarOptions { title: Some("LosslessSync".into()), ..Default::default() }),
                ..Default::default()
            },
            move |window, cx| {
                Theme::install(theme_choice, window, cx);
                let view = cx.new(|cx| MainWindow::new(options, file, stems_ready, window, cx));
                // the options are saved when the window is asked to close
                let saved = view.clone();
                window.on_window_should_close(cx, move |_, cx| {
                    saved.read(cx).save();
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
