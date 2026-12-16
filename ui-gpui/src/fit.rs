// The window's height rules (no GUI): what the content needs, when a height the user chose is left
// alone, and keeping the window above the screen's bottom. Copied from fit_window in ui/src/main.rs
// and wanted-height in ui/ui/app.slint.

/// The status line and the bar (30px), and the detail's two lines under them when there is one.
pub fn footer_h(show_detail: bool) -> f32 {
    if show_detail { 66. } else { 30. }
}

/// The height that shows everything (capped): the padding, the top row, the sections, the log and
/// the footer, with the 8px between them.
pub fn wanted(content: f32, show_log: bool, footer: f32) -> f32 {
    (20. + 30. + 8. + content + 8. + if show_log { 158. } else { 0. } + footer).min(760.)
}

/// A height other than the last two fits is one the user chose: it is left alone. (The size may
/// not have caught up with the last fit yet: both heights count as ours.)
pub fn user_chose(height: f32, last: f32, before: f32) -> bool {
    last > 0. && (height - last).abs() > 1.5 && (height - before).abs() > 1.5
}

/// Keeps the window above the screen's bottom (the monitor's, less a taskbar's worth): returns the
/// window's new top and the target height. All in physical pixels except `target`, which is logical.
/// `top` is the window's top, `deco` its frame's height (outer less client).
pub fn keep_on_screen(target: f32, scale: f32, top: i32, deco: i32, screen_top: i32, monitor_bottom: i32) -> (i32, f32) {
    let bottom = monitor_bottom - (48. * scale) as i32;
    let need = top + deco + (target * scale) as i32;
    if need <= bottom {
        return (top, target);
    }
    let new_top = (top - (need - bottom)).max(screen_top);
    let room = (bottom - new_top - deco) as f32 / scale;
    (new_top, target.min(room).max(300.))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wanted_is_the_sum_and_capped() {
        assert_eq!(wanted(400., false, 30.), 20. + 30. + 8. + 400. + 8. + 30.);
        assert_eq!(wanted(400., true, 66.), 20. + 30. + 8. + 400. + 8. + 158. + 66.);
        assert_eq!(wanted(2000., true, 66.), 760.);
        assert_eq!(footer_h(true), 66.);
        assert_eq!(footer_h(false), 30.);
    }

    #[test]
    fn a_height_the_user_chose_is_kept() {
        assert!(!user_chose(500., 0., 0.)); // the first fit
        assert!(!user_chose(500., 500., 590.));
        assert!(!user_chose(590., 500., 590.)); // not caught up yet
        assert!(user_chose(430., 500., 590.));
    }

    #[test]
    fn the_window_stays_above_the_screen_bottom() {
        // fits: nothing moves
        assert_eq!(keep_on_screen(600., 1., 100, 39, 0, 1080), (100, 600.));
        // too low: moves up (bottom is 1032)
        let (top, h) = keep_on_screen(700., 1., 500, 39, 0, 1080);
        assert_eq!((top, h), (500 - (500 + 39 + 700 - 1032), 700.));
        // cannot move above the screen: shrinks, not below 300
        let (top, h) = keep_on_screen(700., 1., 100, 39, 0, 380);
        assert_eq!(top, 0);
        assert_eq!(h, 300.);
        // scaled
        let (top, h) = keep_on_screen(700., 2., 0, 78, 0, 1200);
        assert_eq!(top, 0);
        assert_eq!(h, ((1200 - 96 - 78) as f32 / 2.).max(300.).min(700.));
    }
}
