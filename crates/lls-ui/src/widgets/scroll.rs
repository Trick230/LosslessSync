use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    canvas, div, fill, point, prelude::*, px, size, AnyElement, App, Bounds, DispatchPhase, ElementId, IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ParentElement, Pixels, ScrollHandle, SharedString, Window,
};

use crate::theme;

/// What the view keeps between frames.
struct State {
    handle: ScrollHandle,
    drag: Rc<Cell<Option<(Pixels, Pixels)>>>, // the mouse's y and the offset's y when the thumb was grabbed
    shown: Cell<Option<usize>>,               // what was last brought into view
    seen: Rc<Cell<Pixels>>,                   // the content height last reported
}

/// A vertical scroll view that fills the room it is given. Its bar is drawn in the margin right
/// of it (the parent's padding), only when the content does not fit, and can be dragged.
#[derive(IntoElement)]
pub struct ScrollView {
    id: SharedString,
    children: Vec<AnyElement>,
    on_content: Option<Rc<dyn Fn(Pixels, &mut Window, &mut App)>>,
    gap: f32,
    reveal: Option<(usize, f32)>,
}

impl ScrollView {
    pub fn new(id: impl Into<SharedString>) -> Self {
        ScrollView { id: id.into(), children: vec![], on_content: None, gap: 8., reveal: None }
    }

    /// Brings a child into view, some way down, when it is another than before: its number and its place.
    pub fn reveal(mut self, child: Option<(usize, f32)>) -> Self {
        self.reveal = child;
        self
    }

    /// No space between the children.
    pub fn tight(mut self) -> Self {
        self.gap = 0.;
        self
    }

    /// Called with the height the content needs (whatever the view shows of it) when it changes
    /// by more than a pixel. Called while painting: the callback only stores it or defers.
    pub fn on_content_height(mut self, f: impl Fn(Pixels, &mut Window, &mut App) + 'static) -> Self {
        self.on_content = Some(Rc::new(f));
        self
    }
}

impl ParentElement for ScrollView {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.children.extend(elements);
    }
}

const BAR: f32 = 6.;

/// The thumb inside the bar's track, from the view's height and the scroll handle.
fn thumb(handle: &ScrollHandle, track: Bounds<Pixels>) -> Option<Bounds<Pixels>> {
    let view = handle.bounds().size.height;
    let max = handle.max_offset().y;
    if max <= px(0.5) || view <= px(0.) {
        return None;
    }
    let h = (view * (view / (view + max))).max(px(24.)).min(view);
    let at = (-handle.offset().y / max).clamp(0., 1.) * (view - h);
    Some(Bounds::new(track.origin + point(px(0.), at), size(track.size.width, h)))
}

impl RenderOnce for ScrollView {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let c = theme::colors(cx);
        let state = window.use_keyed_state(ElementId::from(self.id.clone()), cx, |_, _| State {
            handle: ScrollHandle::new(),
            drag: Rc::default(),
            shown: Cell::new(None),
            seen: Rc::new(Cell::new(px(-1.))),
        });
        let (handle, drag, seen) = {
            let s = state.read(cx);
            (s.handle.clone(), s.drag.clone(), s.seen.clone())
        };
        if let Some((child, top)) = self.reveal {
            let s = state.read(cx);
            if s.shown.replace(Some(child)) != Some(child) {
                let view = handle.bounds().size.height;
                let at = -handle.offset().y;
                // only when it is not there already
                if view > px(0.) && (px(top) < at || px(top) > at + view * 0.7) {
                    handle.set_offset(point(handle.offset().x, -(px(top) - view * 0.3).max(px(0.))));
                }
            }
        }
        let on_content = self.on_content.clone();

        // The bar is painted here, after the view has been laid out in this same frame, so it
        // shows at once and never lags a wheel step.
        let bar = {
            let handle = handle.clone();
            canvas(
                |_, _, _| (),
                move |track, _, window, _| {
                    let Some(t) = thumb(&handle, track) else { return };
                    let held = drag.get().is_some();
                    let hot = held || t.contains(&window.mouse_position());
                    let color = if hot { c.mark } else { c.disabled };
                    window.paint_quad(fill(t, color).corner_radii(px(BAR / 2.)));
                    let (h, d) = (handle.clone(), drag.clone());
                    window.on_mouse_event(move |e: &MouseDownEvent, phase, window, _| {
                        if phase == DispatchPhase::Bubble && e.button == MouseButton::Left && t.contains(&e.position) {
                            d.set(Some((e.position.y, h.offset().y)));
                            window.refresh();
                        }
                    });
                    let Some((y0, off0)) = drag.get() else { return };
                    // while the thumb is held the window's mouse events move the view, also outside the bar
                    let (h, d, d2) = (handle.clone(), drag.clone(), drag.clone());
                    window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, _| {
                        if phase != DispatchPhase::Bubble {
                            return;
                        }
                        if e.pressed_button != Some(MouseButton::Left) {
                            // the release came unseen
                            d.set(None);
                            return;
                        }
                        let view = h.bounds().size.height;
                        let max = h.max_offset().y;
                        let thumb_h = (view * (view / (view + max))).max(px(24.)).min(view);
                        let room = view - thumb_h;
                        if room > px(0.) {
                            let moved = (e.position.y - y0) * (max / room);
                            h.set_offset(point(h.offset().x, (off0 - moved).clamp(-max, px(0.))));
                            window.refresh();
                        }
                    });
                    window.on_mouse_event(move |_: &MouseUpEvent, phase, window, _| {
                        if phase == DispatchPhase::Bubble && d2.get().is_some() {
                            d2.set(None);
                            window.refresh();
                        }
                    });
                },
            )
            // in the window's margin, outside the sections
            .absolute()
            .top_0()
            .bottom_0()
            .right(px(-(BAR + 3.)))
            .w(px(BAR))
        };

        // as high as the content, whatever the view shows: it only stores what it sees (a callback defers)
        let measure = canvas(
            move |b, window, cx| {
                if (seen.get() - b.size.height).abs() > px(1.) {
                    seen.set(b.size.height);
                    if let Some(f) = &on_content {
                        f(b.size.height, window, cx);
                    }
                }
            },
            |_, _, _, _| (),
        )
        .absolute()
        .top_0()
        .left_0()
        .size_full();

        // gpui's scroll listener lets the wheel through to the views around this one
        let moved = {
            let (handle, at) = (handle.clone(), handle.offset().y);
            move |cx: &mut App| {
                // the offset is only clamped at the next layout
                let clamped = |y: Pixels| y.clamp(-handle.max_offset().y, px(0.));
                if clamped(handle.offset().y) != clamped(at) {
                    cx.stop_propagation();
                }
            }
        };
        div()
            // runs after the inner element's listener, which was registered later
            .on_scroll(move |_, _, cx| moved(cx))
            .relative()
            .flex_1()
            .min_h(px(120.))
            .child(
                div()
                    .id(ElementId::from(self.id.clone()))
                    .size_full()
                    .overflow_y_scroll()
                    .track_scroll(&handle)
                    .child(
                        div()
                            .relative()
                            .flex()
                            .flex_col()
                            .flex_none()
                            .w_full()
                            .gap(px(self.gap))
                            .children(self.children)
                            .child(measure),
                    ),
            )
            .child(bar)
    }
}
