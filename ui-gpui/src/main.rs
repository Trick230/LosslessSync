// LosslessSync's native window on GPUI. It holds no sync logic: the rules live in the library
// part (core.rs). Same settings file and keys as the Slint window in ../ui.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(feature = "drive")]
mod drive;
mod theme;
mod widgets;
mod winapi;
mod window;

fn main() {
    // test-only (drive builds): LLS_UI_HIDDEN=1 opens the window off the desktop, without focus
    #[cfg(feature = "drive")]
    let hidden = std::env::var_os("LLS_UI_HIDDEN").is_some();
    #[cfg(not(feature = "drive"))]
    let hidden = false;
    window::run(hidden);
}
