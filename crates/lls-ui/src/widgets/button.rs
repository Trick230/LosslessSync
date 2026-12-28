use std::rc::Rc;

use gpui::{
    canvas, div, point, prelude::*, px, AnyElement, App, ElementId, FontWeight, IntoElement, KeyDownEvent, LineCap, LineJoin,
    MouseButton, PathBuilder, PathStyle, Rgba, Role, SharedString, StrokeOptions, Window,
};

use super::set_keyboard;
use crate::theme;

type OnClick = Rc<dyn Fn(&mut Window, &mut App)>;

/// The control's focus handle, kept between frames; a disabled control hands the focus on.
fn focus_of(id: &ElementId, own: Option<gpui::FocusHandle>, enabled: bool, window: &mut Window, cx: &mut App) -> gpui::FocusHandle {
    let focus = match own {
        Some(f) => f,
        None => window.use_keyed_state(id.clone(), cx, |_, cx| cx.focus_handle().tab_stop(true)).read(cx).clone(),
    };
    if !enabled && focus.is_focused(window) {
        window.defer(cx, |window, cx| window.focus_next(cx));
    }
    focus
}

/// The one button style: 32px and flat, quiet (an outline) unless it is the page's one solid button.
/// Enter and Space press it.
#[derive(IntoElement)]
pub struct Btn {
    id: ElementId,
    text: SharedString,
    enabled: bool,
    solid: bool,
    on_click: Option<OnClick>,
    min_width: Option<f32>,
    focus: Option<gpui::FocusHandle>,
    disclosure: Option<(bool, AnyElement)>,
}

impl Btn {
    pub fn new(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Self {
        Btn { id: id.into(), text: text.into(), enabled: true, solid: false, on_click: None, min_width: None, focus: None, disclosure: None }
    }

    pub fn min_width(mut self, width: f32) -> Self {
        self.min_width = Some(width);
        self
    }

    /// The owner's handle, to give the button the focus.
    pub fn focus(mut self, focus: &gpui::FocusHandle) -> Self {
        self.focus = Some(focus.clone());
        self
    }

    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn solid(mut self, solid: bool) -> Self {
        self.solid = solid;
        self
    }

    pub fn on_click(mut self, f: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.on_click = Some(Rc::new(f));
        self
    }

    /// A line that opens or closes a part of the page: no outline, `chevron` before the text.
    pub fn disclosure(mut self, open: bool, chevron: impl IntoElement) -> Self {
        self.disclosure = Some((open, chevron.into_any_element()));
        self
    }
}

impl RenderOnce for Btn {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let c = theme::colors(cx);
        let Btn { id, text, enabled, solid, on_click, min_width, focus, disclosure } = self;
        let (open, chevron) = disclosure.map(|(open, chevron)| (Some(open), Some(chevron))).unwrap_or_default();
        let plain = open.is_some();
        let focus = focus_of(&id, focus, enabled, window, cx);
        let ring = enabled && focus.is_focused(window) && super::keyboard(cx);
        let press = move |window: &mut Window, cx: &mut App| {
            if let Some(f) = &on_click {
                f(window, cx);
            }
        };
        let click = press.clone();
        let (rest, hover, down) = if solid { (if enabled { c.accent } else { c.disabled }, c.accent_hover, c.accent_press) } else { (c.ctl, c.ctl_hover, c.ctl_press) };
        let fill = super::hover_fill(&id, enabled, "btn", hover, down, window, cx);
        div()
            .id(id)
            .group("btn")
            .relative()
            .flex_none()
            .h(px(theme::HEIGHT))
            .min_w(px(min_width.unwrap_or(if plain { 0. } else { 90. })))
            .px(px(if plain { 4. } else { 12. }))
            .rounded(px(theme::RADIUS))
            .flex()
            .items_center()
            .justify_center()
            .gap(px(6.))
            .when(!plain, |d| d.bg(rest))
            .child(fill)
            .role(Role::Button)
            .aria_label(text.clone())
            .when_some(open, |d, open| d.aria_expanded(open))
            .children(chevron)
            .when(enabled, |d| {
                d.track_focus(&focus)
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
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if solid {
                        c.on_accent
                    } else if !enabled {
                        c.disabled
                    } else {
                        c.text
                    })
                    .when(enabled && !solid, |d| d.group_active("btn", |s| s.text_color(c.dim)))
                    .child(text),
            )
            .child({
                let line = div().absolute().inset_0().rounded(px(theme::RADIUS));
                match (solid, ring) {
                    (true, true) => super::inner_ring(c),
                    (true, false) => line,
                    (false, true) => line.border(px(2.)).border_color(c.accent),
                    (false, false) if plain => line,
                    (false, false) => line.border(px(1.)).border_color(c.ctl_line),
                }
            })
    }
}

/// A small flat button (32x32) whose glyph is its child.
#[derive(IntoElement)]
pub struct IconButton {
    id: ElementId,
    label: SharedString,
    glyph: Option<AnyElement>,
    focus: Option<gpui::FocusHandle>,
    on_click: Option<OnClick>,
}

impl IconButton {
    pub fn new(id: impl Into<ElementId>, label: impl Into<SharedString>) -> Self {
        IconButton { id: id.into(), label: label.into(), glyph: None, focus: None, on_click: None }
    }

    /// The window keeps the handle, so it can move the focus here (Esc on the Settings page).
    pub fn focus_handle(mut self, focus: gpui::FocusHandle) -> Self {
        self.focus = Some(focus);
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
        let IconButton { id, label, glyph, focus, on_click } = self;
        let focus = focus_of(&id, focus, true, window, cx);
        let ring = focus.is_focused(window) && super::keyboard(cx);
        let press = move |window: &mut Window, cx: &mut App| {
            if let Some(f) = &on_click {
                f(window, cx);
            }
        };
        let click = press.clone();
        let fill = super::hover_fill(&id, true, "icon-btn", c.ctl_hover, c.ctl_press, window, cx);
        div()
            .id(id)
            .group("icon-btn")
            .relative()
            .flex_none()
            .w(px(32.))
            .h(px(theme::HEIGHT))
            .rounded(px(theme::RADIUS))
            .flex()
            .items_center()
            .justify_center()
            .role(Role::Button)
            .aria_label(label)
            .child(fill)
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
            .children(glyph)
            .when(ring, |d| d.child(div().absolute().inset_0().rounded(px(theme::RADIUS)).border_2().border_color(c.accent)))
    }
}

/// The gear of the Settings button: eight teeth around a hole.
pub fn gear(color: Rgba) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, window, _| {
            let at = |r: f32, degrees: f32| {
                let a = degrees.to_radians();
                b.origin + point(px(8. + r * a.cos()), px(8. + r * a.sin()))
            };
            let mut path = PathBuilder::stroke(px(1.3)).with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 1.3,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..StrokeOptions::default()
            }));
            path.move_to(at(5., -15.));
            for k in 0..8 {
                let a = k as f32 * 45.;
                for (r, d) in [(5., -15.), (7., -8.), (7., 8.), (5., 15.)] {
                    path.line_to(at(r, a + d));
                }
            }
            path.line_to(at(5., -15.));
            path.move_to(at(2.2, 0.));
            for k in 1..=12 {
                path.line_to(at(2.2, k as f32 * 30.));
            }
            if let Ok(path) = path.build() {
                window.paint_path(path, color);
            }
        },
    )
    .w(px(16.))
    .h(px(16.))
}

/// The chevron of a line that opens and closes: to the right while closed, down while open.
pub fn chevron(closed: bool, color: Rgba) -> impl IntoElement {
    canvas(
        |_, _, _| (),
        move |b, _, window, _| {
            let at = |x: f32, y: f32| b.origin + point(px(x), px(y));
            let mut path = PathBuilder::stroke(px(1.5)).with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 1.5,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..StrokeOptions::default()
            }));
            let [a, m, z] = if closed { [(3., 1.5), (7., 5.), (3., 8.5)] } else { [(1.5, 3.), (5., 7.), (8.5, 3.)] };
            path.move_to(at(a.0, a.1));
            path.line_to(at(m.0, m.1));
            path.line_to(at(z.0, z.1));
            if let Ok(path) = path.build() {
                window.paint_path(path, color);
            }
        },
    )
    .w(px(10.))
    .h(px(10.))
}
