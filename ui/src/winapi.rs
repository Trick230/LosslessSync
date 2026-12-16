// The window's frame and screen as Windows reports them, for the fit (src/fit.rs rules). Elsewhere
// there is nothing to ask: the window is only resized.
use gpui::Window;

/// The window's frame in physical pixels.
pub struct Frame {
    pub left: i32,
    pub top: i32,
    pub deco: i32, // the frame's height: outer less client
    pub screen_top: i32,
    pub monitor_bottom: i32,
    pub iconic: bool, // minimized
}

#[cfg(windows)]
fn hwnd(window: &Window) -> Option<windows_sys::Win32::Foundation::HWND> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    let handle = HasWindowHandle::window_handle(window).ok()?;
    let RawWindowHandle::Win32(h) = handle.as_raw() else { return None };
    Some(h.hwnd.get() as _)
}

#[cfg(windows)]
pub fn frame(window: &Window) -> Option<Frame> {
    use windows_sys::Win32::Foundation::RECT;
    use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromWindow, MONITORINFO, MONITOR_DEFAULTTONEAREST};
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetClientRect, GetWindowRect, IsIconic};
    let h = hwnd(window)?;
    let zero = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    let (mut outer, mut client) = (zero, zero);
    let mut mon = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, rcMonitor: zero, rcWork: zero, dwFlags: 0 };
    // SAFETY: the window's own HWND and out-structures of the sizes the calls want.
    unsafe {
        if GetWindowRect(h, &mut outer) == 0 || GetClientRect(h, &mut client) == 0 {
            return None;
        }
        if GetMonitorInfoW(MonitorFromWindow(h, MONITOR_DEFAULTTONEAREST), &mut mon) == 0 {
            return None;
        }
        Some(Frame {
            left: outer.left,
            top: outer.top,
            deco: (outer.bottom - outer.top) - (client.bottom - client.top),
            screen_top: mon.rcMonitor.top,
            monitor_bottom: mon.rcMonitor.bottom,
            iconic: IsIconic(h) != 0,
        })
    }
}

/// Moves the window (not its size, order or activation).
#[cfg(windows)]
pub fn move_to(window: &Window, x: i32, y: i32) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{SetWindowPos, SWP_NOACTIVATE, SWP_NOSIZE, SWP_NOZORDER};
    if let Some(h) = hwnd(window) {
        // SAFETY: the window's own HWND.
        unsafe {
            SetWindowPos(h, std::ptr::null_mut(), x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }
}

/// What the title bar's X does: WM_CLOSE to the window itself (the drive's `close` step).
#[cfg(all(windows, feature = "drive"))]
pub fn post_close(window: &Window) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{PostMessageW, WM_CLOSE};
    if let Some(h) = hwnd(window) {
        // SAFETY: the window's own HWND; the message is the one gpui gets from its title bar.
        unsafe {
            PostMessageW(h, WM_CLOSE, 0, 0);
        }
    }
}

#[cfg(not(windows))]
pub fn frame(_window: &Window) -> Option<Frame> {
    None
}

#[cfg(not(windows))]
pub fn move_to(_window: &Window, _x: i32, _y: i32) {}

/// The left edge of the virtual screen (all monitors), physical pixels.
#[cfg(windows)]
pub fn virtual_left() -> i32 {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetSystemMetrics, SM_XVIRTUALSCREEN};
    // SAFETY: a plain query.
    unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) }
}

#[cfg(not(windows))]
pub fn virtual_left() -> i32 {
    0
}
