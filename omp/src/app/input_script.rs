//! Scripted pointer and keyboard input for checks of the real window: `OMP_INPUT_SCRIPT=<file>`.
//!
//! The app reads the file line by line and keeps following it while it grows, so a check can look at a screenshot
//! before it decides on the next step. Positions are in points from the top left corner of the window. While a
//! script is active, the real mouse and keyboard do nothing in the window.
//!
//! ```text
//! move 400 300             click 400 300            right 400 300           double 400 300
//! drag 400 300 500 350     middrag 400 300 500 350  rightdrag 400 300 500 350  scroll 400 300 0 -40    key cmd+shift+Z
//! text 12.5 mm             wait 20                  shot /tmp/a.png         quit
//! ```

use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, pos2, vec2};
use std::collections::VecDeque;

pub struct InputScript {
    path: String,
    /// Bytes of the file that were read already.
    read: usize,
    /// One entry per frame.
    queue: VecDeque<Step>,
    /// Set when the script issued `quit`, so the app skips the unsaved-changes confirmation modal.
    quit_requested: bool,
}

enum Step {
    Events(Vec<Event>, Modifiers),
    Idle,
    Shot(String),
    Quit,
}

fn button(pos: Pos2, button: PointerButton, pressed: bool, modifiers: Modifiers) -> Event {
    Event::PointerButton { pos, button, pressed, modifiers }
}

impl InputScript {
    pub fn from_env() -> Option<Self> {
        let path = std::env::var("OMP_INPUT_SCRIPT").ok()?;
        Some(Self { path, read: 0, queue: VecDeque::new(), quit_requested: false })
    }

    /// Returns `true` once after the script executes a `quit` step.
    pub fn take_quit_requested(&mut self) -> bool {
        std::mem::take(&mut self.quit_requested)
    }

    /// Replaces the input of this frame by the next step of the script.
    pub fn feed(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        ctx.request_repaint();
        if self.queue.is_empty() {
            self.read_more();
        }
        raw.focused = true;
        raw.events.clear();
        match self.queue.pop_front() {
            Some(Step::Events(events, modifiers)) => {
                raw.events.push(Event::ModifiersChanged(modifiers));
                raw.events.extend(events);
            }
            Some(Step::Shot(path)) => ctx.request_screenshot(move |img| {
                let [w, h] = img.size;
                let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
                if let Some(buf) = image::RgbaImage::from_raw(w as u32, h as u32, bytes) {
                    // a reader that waits for the file must not see half of it
                    let part = format!("{path}.part.png");
                    let _ = buf.save(&part).and_then(|()| Ok(std::fs::rename(&part, &path)?));
                }
            }),
            Some(Step::Quit) => {
                self.quit_requested = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Some(Step::Idle) | None => {}
        }
    }

    fn read_more(&mut self) {
        let Ok(text) = std::fs::read_to_string(&self.path) else { return };
        let Some(new) = text.get(self.read..) else { return };
        let Some(end) = new.rfind('\n') else { return };
        for line in new[..end].lines() {
            if !self.push(line.trim()) {
                eprintln!("input script: cannot read '{line}'");
            }
        }
        self.read += end + 1;
    }

    fn events(&mut self, events: Vec<Event>, modifiers: Modifiers) {
        self.queue.push_back(Step::Events(events, modifiers));
    }

    fn idle(&mut self, frames: usize) {
        self.queue.extend((0..frames).map(|_| Step::Idle));
    }

    fn push(&mut self, line: &str) -> bool {
        let (cmd, rest) = line.split_once(' ').unwrap_or((line, ""));
        let num: Vec<f32> = rest.split_whitespace().map_while(|w| w.parse().ok()).collect();
        let mods = parse_modifiers(rest.split_whitespace().last().unwrap_or(""));
        match (cmd, num.as_slice()) {
            ("" | "#", _) => {}
            ("move", &[x, y]) => self.events(vec![Event::PointerMoved(pos2(x, y))], Modifiers::NONE),
            ("click" | "right" | "double", &[x, y]) => {
                let p = pos2(x, y);
                let b = if cmd == "right" { PointerButton::Secondary } else { PointerButton::Primary };
                self.events(vec![Event::PointerMoved(p)], mods);
                self.idle(2);
                for _ in 0..if cmd == "double" { 2 } else { 1 } {
                    self.events(vec![button(p, b, true, mods)], mods);
                    self.events(vec![button(p, b, false, mods)], mods);
                }
                self.idle(2);
            }
            ("drag" | "middrag" | "rightdrag", &[x0, y0, x1, y1]) => {
                let b = match cmd {
                    "drag" => PointerButton::Primary,
                    "middrag" => PointerButton::Middle,
                    _ => PointerButton::Secondary,
                };
                let (p0, p1) = (pos2(x0, y0), pos2(x1, y1));
                self.events(vec![Event::PointerMoved(p0)], mods);
                self.events(vec![button(p0, b, true, mods)], mods);
                for k in 1..=12 {
                    self.events(vec![Event::PointerMoved(p0.lerp(p1, k as f32 / 12.0))], mods);
                }
                self.events(vec![button(p1, b, false, mods)], mods);
                self.idle(2);
            }
            ("scroll", &[x, y, dx, dy]) => self.events(
                vec![
                    Event::PointerMoved(pos2(x, y)),
                    Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta: vec2(dx, dy),
                        phase: egui::TouchPhase::Move,
                        source: egui::MouseWheelSource::Unknown,
                        modifiers: mods,
                    },
                ],
                mods,
            ),
            ("key", _) => {
                let mods = parse_modifiers(rest);
                let Some(key) = rest.rsplit('+').next().and_then(Key::from_name) else { return false };
                for pressed in [true, false] {
                    let e = Event::Key { key, physical_key: Some(key), pressed, repeat: false, modifiers: mods };
                    self.events(vec![e], mods);
                }
            }
            ("text", _) => self.events(vec![Event::Text(rest.to_owned())], Modifiers::NONE),
            ("wait", &[n]) => self.idle(n as usize),
            ("shot", _) => self.queue.push_back(Step::Shot(rest.to_owned())),
            ("quit", _) => self.queue.push_back(Step::Quit),
            _ => return false,
        }
        true
    }
}

/// The modifiers in `cmd+shift+Z` or `shift`.
fn parse_modifiers(text: &str) -> Modifiers {
    let mut m = Modifiers::NONE;
    for w in text.split('+') {
        match w {
            "cmd" => m |= Modifiers::COMMAND | if cfg!(target_os = "macos") { Modifiers::MAC_CMD } else { Modifiers::CTRL },
            "shift" => m |= Modifiers::SHIFT,
            "alt" => m |= Modifiers::ALT,
            "ctrl" => m |= Modifiers::CTRL,
            _ => {}
        }
    }
    m
}
