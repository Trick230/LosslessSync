// Test hook (cargo feature `drive`, off in normal builds): LLS_UI_DRIVE is a ";" list of steps
// played into the window through gpui's own event dispatch, for checks that cannot send real
// input (Windows keeps a background window from taking the foreground).
//   wait:MS  key:KEYSTROKE (tab, shift-tab, space, down ...)  move:X,Y  click:X,Y  wheel:X,Y,DY
//   resize:W,H  shot:NAME (writes DIR/NAME.req, then waits for DIR/NAME.ack: the caller takes
//   the screenshot)  and, after the last step, DIR/done. Positions are logical pixels in the window.
use std::path::PathBuf;
use std::time::Duration;

use gpui::{
    point, px, size, App, KeyUpEvent, Keystroke, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, PlatformInput,
    ScrollDelta, ScrollEvent, Window,
};

fn play(name: &str, arg: &str, n: &[f32], window: &mut Window, cx: &mut App) {
    let at = |i: usize| point(px(n[i]), px(n[i + 1]));
    let modifiers = Modifiers::default();
    match name {
        "key" => match Keystroke::parse(Box::leak(arg.to_string().into_boxed_str())) {
            Ok(k) => {
                // down, then up: gpui turns an Enter or Space press into a click on release
                window.dispatch_keystroke(k.clone(), cx);
                window.dispatch_event(PlatformInput::KeyUp(KeyUpEvent { keystroke: k }), cx);
            }
            Err(e) => eprintln!("drive: {arg}: {e:?}"),
        },
        "move" => {
            window.dispatch_event(
                PlatformInput::MouseMove(MouseMoveEvent { position: at(0), pressed_button: None, modifiers }),
                cx,
            );
        }
        "click" => {
            let position = at(0);
            for ev in [
                PlatformInput::MouseMove(MouseMoveEvent { position, pressed_button: None, modifiers }),
                PlatformInput::MouseDown(MouseDownEvent {
                    button: MouseButton::Left,
                    position,
                    modifiers,
                    click_count: 1,
                    first_mouse: false,
                }),
                PlatformInput::MouseUp(MouseUpEvent { button: MouseButton::Left, position, modifiers, click_count: 1 }),
            ] {
                window.dispatch_event(ev, cx);
            }
        }
        "wheel" => {
            window.dispatch_event(
                PlatformInput::Scroll(ScrollEvent {
                    position: at(0),
                    delta: ScrollDelta::Pixels(point(px(0.), px(n[2]))),
                    modifiers,
                    ..Default::default()
                }),
                cx,
            );
        }
        "resize" => window.resize(size(px(n[0]), px(n[1]))),
        _ => eprintln!("drive: unknown step {name}"),
    }
}

pub fn start(window: &mut Window, cx: &mut App) {
    let Ok(script) = std::env::var("LLS_UI_DRIVE") else { return };
    let dir = PathBuf::from(std::env::var("LLS_UI_DRIVE_DIR").unwrap_or_default());
    window
        .spawn(cx, async move |cx| {
            for step in script.split(';') {
                let (name, arg) = step.split_once(':').unwrap_or((step, ""));
                let n: Vec<f32> = arg.split(',').filter_map(|v| v.parse().ok()).collect();
                match name {
                    "wait" => cx.background_executor().timer(Duration::from_millis(n[0] as u64)).await,
                    "shot" => {
                        let _ = std::fs::write(dir.join(format!("{arg}.req")), "");
                        while !dir.join(format!("{arg}.ack")).exists() {
                            cx.background_executor().timer(Duration::from_millis(50)).await;
                        }
                    }
                    _ => {
                        cx.update(|window, cx| play(name, arg, &n, window, cx)).ok();
                        cx.background_executor().timer(Duration::from_millis(250)).await;
                    }
                }
            }
            let _ = std::fs::write(dir.join("done"), "");
        })
        .detach();
}
