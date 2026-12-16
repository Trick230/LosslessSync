// The window's own controls, copying the look and the keys of the Slint ones in ui/ui/app.slint.
mod checkbox;
mod dropdown;
mod section;

pub use checkbox::CheckBox;
pub use dropdown::Dropdown;
pub use section::Section;

use gpui::{App, Global};

/// Whether the last input was a key: only then do the focus rectangles show (Env.keyboard in
/// app.slint). gpui's own flag also flips on a mouse move, which Slint's does not.
struct KeyboardMode(bool);

impl Global for KeyboardMode {}

pub fn keyboard(cx: &App) -> bool {
    cx.try_global::<KeyboardMode>().is_some_and(|k| k.0)
}

pub fn set_keyboard(on: bool, cx: &mut App) {
    if keyboard(cx) != on {
        cx.set_global(KeyboardMode(on));
        cx.refresh_windows();
    }
}
