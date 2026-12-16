// LosslessSync's native window on GPUI. It holds no sync logic: the rules live in the library
// part (core.rs). Same settings file and keys as the Slint window in ../ui.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(feature = "drive")]
mod drive;
mod theme;
mod widgets;
mod window;

fn main() {
    window::run();
}
