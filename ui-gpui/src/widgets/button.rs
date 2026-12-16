use std::rc::Rc;

use gpui::{
    canvas, div, point, prelude::*, px, AnyElement, App, ElementId, IntoElement, KeyDownEvent, LineJoin, MouseButton, PathBuilder,
    PathStyle, Rgba, Role, SharedString, StrokeOptions, Window,
};

use super::set_keyboard;
use crate::theme;

type OnClick = Rc<dyn Fn(&mut Window, &mut App)>;

/// The control's focus handle, kept between frames; a disabled control hands the focus on.
fn focus_of(id: &ElementId, enabled: bool, window: &mut Window, cx: &mut App) -> gpui::FocusHandle {
    let focus = window.use_keyed_state(id.clone(), cx, |_, cx| cx.focus_handle().tab_stop(true)).read(cx).clone();
    if !enabled && focus.is_focused(window) {
        window.defer(cx, |window, cx| window.focus_next(cx));
    }
    focus
}

/// The one button style: 30px, flat, with a border (the primary one comes with Sync). Enter and
/// Space press it.
#[derive(IntoElement)]
pub struct Btn {
    id: ElementId,
    text: SharedString,
    enabled: bool,
    on_click: Option<OnClick>,
}

impl Btn {
    pub fn new(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Self {
        Btn { id: id.into(), text: text.into(), enabled: true, on_click: None }
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn on_click(mut self, f: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_click = Some(Rc::new(f));
        self
    }
}

impl RenderOnce for Btn {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let c = theme::colors(cx);
        let Btn { id, text, enabled, on_click } = self;
        let focus = focus_of(&id, enabled, window, cx);
        let ring = enabled && focus.is_focused(window) && super::keyboard(cx);
        let press = move |window: &mut Window, cx: &mut App| {
            if let Some(f) = &on_click {
                f(window, cx);
            }
        };
        let click = press.clone();
        div()
            .id(id)
            .group("btn")
            .relative()
            .flex_none()
            .h(px(30.))
            .min_w(px(80.))
            .px(px(12.))
            .rounded(px(4.))
            .flex()
            .items_center()
            .justify_center()
            .bg(c.ctl)
            .role(Role::Button)
            .aria_label(text.clone())
            .when(enabled, |d| {
                d.group_hover("btn", |s| s.bg(c.ctl_hover))
                    .group_active("btn", |s| s.bg(c.ctl_press))
                    .track_focus(&focus)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| set_keyboard(false, cx))
                    // Enter and Space act on key down; gpui also clicks when they are released
                    .on_click(move |e, window, cx| {
                        if !e.is_keyboard() {
                            click(window, cx);
                        }
                    })
                    .on_key_down(move |e: &KeyDownEvent, window, cx| {
                        set_keyboard(true, cx);
                        if matches!(e.keystroke.key.as_str(), "enter" | "space") {
                            press(window, cx);
                            cx.stop_propagation();
                        }
                    })
            })
            .child(
                div()
                    .id("btn-text")
                    .whitespace_nowrap()
                    .text_color(if enabled { c.text } else { c.disabled })
                    .when(enabled, |d| d.group_active("btn", |s| s.text_color(c.dim)))
                    .child(text),
            )
            .child(
                div()
                    .absolute()
                    .inset_0()
                    .rounded(px(4.))
                    .border(px(if ring { 2. } else { 1. }))
                    .border_color(if ring { c.accent } else { c.ctl_line }),
            )
    }
}

/// A small flat button (28x30) whose glyph is its child.
#[derive(IntoElement)]
pub struct IconButton {
    id: ElementId,
    label: SharedString,
    enabled: bool,
    glyph: Option<AnyElement>,
    on_click: Option<OnClick>,
}

impl IconButton {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        IconButton { id: id.into(), label: label.into(), enabled: true, glyph: None, on_click: None }
    }

    #[allow(dead_code)] // the Settings page (phase 3) greys the gear while it is open
    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn glyph(mut self, glyph: impl IntoElement) -> Self {
        self.glyph = Some(glyph.into_any_element());
        self
    }

    pub fn on_click(mut self, f: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_click = Some(Rc::new(f));
        self
    }
}

impl RenderOnce for IconButton {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let c = theme::colors(cx);
        let IconButton { id, label, enabled, glyph, on_click } = self;
        let focus = focus_of(&id, enabled, window, cx);
        let ring = enabled && focus.is_focused(window) && super::keyboard(cx);
        let press = move |window: &mut Window, cx: &mut App| {
            if let Some(f) = &on_click {
                f(window, cx);
            }
        };
        let click = press.clone();
        div()
            .id(id)
            .group("icon-btn")
            .relative()
            .flex_none()
            .w(px(28.))
            .h(px(30.))
            .rounded(px(4.))
            .flex()
            .items_center()
            .justify_center()
            .role(Role::Button)
            .aria_label(label)
            .when(enabled, |d| {
                d.group_hover("icon-btn", |s| s.bg(c.ctl_hover))
                    .group_active("icon-btn", |s| s.bg(c.ctl_press))
                    .track_focus(&focus)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| set_keyboard(false, cx))
                    .on_click(move |e, window, cx| {
                        if !e.is_keyboard() {
                            click(window, cx);
                        }
                    })
                    .on_key_down(move |e: &KeyDownEvent, window, cx| {
                        set_keyboard(true, cx);
                        if matches!(e.keystroke.key.as_str(), "enter" | "space") {
                            press(window, cx);
                            cx.stop_propagation();
                        }
                    })
            })
            .children(glyph)
            .when(ring, |d| d.child(div().absolute().inset_0().rounded(px(4.)).border_2().border_color(c.accent)))
    }
}

/// The settings gear: 8 teeth around a hub, in a 16px box (the Slint glyph's path, 24-unit viewbox).
pub fn gear(color: Rgba) -> impl IntoElement {
    const TEETH: [(f32, f32); 32] = [
        (19.27, 9.79), (21.81, 10.05), (21.81, 13.95), (19.27, 14.21), (18.70, 15.58), (20.31, 17.56), (17.56, 20.31),
        (15.58, 18.70), (14.21, 19.27), (13.95, 21.81), (10.05, 21.81), (9.79, 19.27), (8.42, 18.70), (6.44, 20.31),
        (3.69, 17.56), (5.30, 15.58), (4.73, 14.21), (2.19, 13.95), (2.19, 10.05), (4.73, 9.79), (5.30, 8.42),
        (3.69, 6.44), (6.44, 3.69), (8.42, 5.30), (9.79, 4.73), (10.05, 2.19), (13.95, 2.19), (14.21, 4.73),
        (15.58, 5.30), (17.56, 3.69), (20.31, 6.44), (18.70, 8.42),
    ];
    canvas(
        |_, _, _| (),
        move |b, _, window, _| {
            let k = 16. / 24.;
            let at = |x: f32, y: f32| b.origin + point(px(x * k), px(y * k));
            let style = || PathStyle::Stroke(StrokeOptions { line_width: 1.4, line_join: LineJoin::Round, ..StrokeOptions::default() });
            let mut path = PathBuilder::stroke(px(1.4)).with_style(style());
            path.move_to(at(TEETH[0].0, TEETH[0].1));
            for (x, y) in &TEETH[1..] {
                path.line_to(at(*x, *y));
            }
            path.close();
            if let Ok(path) = path.build() {
                window.paint_path(path, color);
            }
            // the hub: a circle of radius 3 around (12, 12)
            let mut hub = PathBuilder::stroke(px(1.4)).with_style(style());
            let n = 24;
            for i in 0..=n {
                let a = i as f32 / n as f32 * std::f32::consts::TAU;
                let p = at(12. + 3. * a.cos(), 12. + 3. * a.sin());
                if i == 0 {
                    hub.move_to(p);
                } else {
                    hub.line_to(p);
                }
            }
            hub.close();
            if let Ok(path) = hub.build() {
                window.paint_path(path, color);
            }
        },
    )
    .w(px(16.))
    .h(px(16.))
}
