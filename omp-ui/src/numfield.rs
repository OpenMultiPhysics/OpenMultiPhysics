//! Bounded numeric inputs with deferred validation.
//! A typed value is checked when the field loses focus (click away or Enter), never while typing,
//! so `0.03` can be entered even when the minimum is `1e-8` (the intermediate `0` is not forced
//! to the minimum). A value outside the allowed range is not committed: it stays displayed with
//! a red frame, a high-contrast `!` corner badge, and a hover text naming the allowed range in
//! the displayed unit, while the stored value keeps its last valid content. Dragging stays clamped
//! to the range.

use crate::num::{fmt_sci, parse_sci};
use crate::theme;
use egui::{self, Color32, Pos2, Stroke, Vec2};

/// Typed value that was refused; `base` is the stored value it was typed over (a changed stored value
/// makes the refused text stale). Compared by bit pattern so `NaN` bases match themselves.
#[derive(Clone, Copy, Default)]
struct Refused {
    base: f64,
    bad: f64,
}

impl Refused {
    fn matches_base(self, before: f64) -> bool {
        self.base.to_bits() == before.to_bits()
    }
}

/// Whether a typed or computed value `x` is committed: finite and inside `lo..=hi`, or exactly 0 when `zero_ok`.
pub fn accept(x: f64, lo: f64, hi: f64, zero_ok: bool) -> bool {
    x.is_finite() && ((zero_ok && x == 0.0) || (x >= lo && x <= hi))
}

/// Display value `a·v + b` of the stored value `v` (the stored value itself for the identity, bit for bit).
pub fn to_display(v: f64, a: f64, b: f64) -> f64 {
    if a == 1.0 && b == 0.0 { v } else { a * v + b }
}

/// Stored value of the display value `d = a·v + b`.
pub fn from_display(d: f64, a: f64, b: f64) -> f64 {
    if a == 1.0 && b == 0.0 { d } else { (d - b) / a }
}

/// Maps the stored range `lo..=hi` into the display unit `d = a·v + b`, swapping bounds when `a < 0`.
pub fn display_range(lo: f64, hi: f64, a: f64, b: f64) -> (f64, f64) {
    let map_bound = |x: f64| -> f64 {
        if x.is_finite() {
            to_display(x, a, b)
        } else if x.is_infinite() {
            if a < 0.0 { -x } else { x }
        } else {
            f64::NAN
        }
    };
    if a < 0.0 { (map_bound(hi), map_bound(lo)) } else { (map_bound(lo), map_bound(hi)) }
}

/// A dragged value kept inside the range (dragging never produces a typed value). With `zero_ok`, a value between 0
/// and `lo` snaps to 0 when it is nearer to 0 than to `lo`, else to `lo`, so the drag can reach the "0 = automatic" value.
pub fn clamp_drag(x: f64, lo: f64, hi: f64, zero_ok: bool) -> f64 {
    if zero_ok && x > 0.0 && x < lo { if x < 0.5 * lo { 0.0 } else { lo } } else { x.max(lo).min(hi) }
}

/// Allowed range as text for hover messages (no unit suffix).
pub fn range_text(lo: f64, hi: f64) -> String {
    range_text_unit(lo, hi, "")
}

/// Allowed range as text for hover messages, with an optional display unit suffix.
pub fn range_text_unit(lo: f64, hi: f64, unit: &str) -> String {
    let u = if unit.is_empty() { String::new() } else { format!(" {unit}") };
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => format!("{} to {}{u}", fmt_sci(lo), fmt_sci(hi)),
        (true, false) => format!("at least {}{u}", fmt_sci(lo)),
        (false, true) => format!("at most {}{u}", fmt_sci(hi)),
        (false, false) => "any finite number".into(),
    }
}

/// Formats the invalid-value hover message for [`checked_aff_unit`] in the displayed unit.
pub fn invalid_aff_message(
    val: f64,
    lo: f64,
    hi: f64,
    a: f64,
    b: f64,
    zero_ok: bool,
    unit: &str,
    kept_previous: bool,
) -> String {
    let d_val = if val.is_finite() { to_display(val, a, b) } else { val };
    let (d_lo, d_hi) = display_range(lo, hi, a, b);
    let u = if unit.is_empty() { String::new() } else { format!(" {unit}") };
    let rt = range_text_unit(d_lo, d_hi, unit);
    let allowed = if zero_ok {
        let d_zero = to_display(0.0, a, b);
        format!("{}{u} or {rt}", fmt_sci(d_zero))
    } else {
        rt
    };
    format!(
        "Invalid value {}{u}: allowed is {allowed}.{}",
        fmt_sci(d_val),
        if kept_previous { " The previous valid value is still used." } else { "" }
    )
}

/// Red frame, high-contrast `!` corner badge, and hover text on `r` for an invalid value.
pub fn mark_invalid(ui: &egui::Ui, r: &egui::Response, what: &str) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    let col: Color32 = theme::error(dark);
    let ink: Color32 = theme::on_solid(col);
    let painter = ui.painter();
    painter.rect_stroke(r.rect.expand(1.0), theme::r_sm() as f32, Stroke::new(1.5, col), egui::StrokeKind::Outside);
    let center = Pos2::new(r.rect.right() - 1.0, r.rect.top() + 1.0);
    let radius = 5.5;
    painter.circle_filled(center, radius, col);
    painter.line_segment([center + Vec2::new(0.0, -3.0), center + Vec2::new(0.0, 0.8)], Stroke::new(1.5, ink));
    painter.circle_filled(center + Vec2::new(0.0, 2.7), 0.95, ink);
    let mut out = r.clone().on_hover_text(what.to_string());
    out.flags.remove(egui::response::Flags::ENABLED);
    out
}

/// `DragValue` of `v` restricted to `lo..=hi` with validation on lost focus.
pub fn bounded_drag<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    v: &mut T,
    lo: f64,
    hi: f64,
    cfg: impl for<'a> FnOnce(egui::DragValue<'a>) -> egui::DragValue<'a>,
) -> egui::Response {
    let id = ui.next_auto_id();
    let before = v.to_f64();
    let refused = ui.data(|d| d.get_temp::<Refused>(id)).filter(|p| p.matches_base(before));
    let mut d: T = match refused {
        Some(p) => T::from_f64(p.bad),
        None => *v,
    };
    let mut bad: Option<f64> = refused.map(|p| p.bad);
    let layout = if ui.layout().main_dir() == egui::Direction::RightToLeft {
        *ui.layout()
    } else {
        egui::Layout::left_to_right(egui::Align::Center).with_main_align(egui::Align::LEFT)
    };
    let mut r = ui
        .scope_builder(egui::UiBuilder::new().layout(layout), |ui| {
            ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
            ui.add(cfg(egui::DragValue::new(&mut d).update_while_editing(false)))
        })
        .inner;
    if r.changed() {
        let mut x = d.to_f64();
        if r.dragged() {
            x = clamp_drag(x, lo, hi, false);
            d = T::from_f64(x);
        }
        if accept(x, lo, hi, false) {
            *v = d;
            ui.data_mut(|m| m.remove_temp::<Refused>(id));
            bad = None;
        } else {
            ui.data_mut(|m| m.insert_temp(id, Refused { base: before, bad: x }));
            bad = Some(x);
            r.flags.remove(egui::response::Flags::CHANGED);
        }
    }
    let shown_out = bad.is_none() && !accept(before, lo, hi, false);
    if bad.is_some() || shown_out {
        let val = bad.unwrap_or(before);
        let msg = format!(
            "Invalid value {}: allowed range is {}.{}",
            fmt_sci(val),
            range_text(lo, hi),
            if bad.is_some() { " The previous valid value is still used." } else { "" }
        );
        r = mark_invalid(ui, &r, &msg);
    }
    r
}

/// Number input showing the stored value `v` as `a·v + b` (display unit `unit`), allowed `lo..=hi` in the
/// stored unit, plus exactly 0 when `zero_ok`.
pub fn checked_aff_unit(
    ui: &mut egui::Ui,
    v: &mut f64,
    a: f64,
    b: f64,
    min_speed: f64,
    lo: f64,
    hi: f64,
    zero_ok: bool,
    unit: &str,
) -> egui::Response {
    let ok = |x: f64| accept(x, lo, hi, zero_ok);
    let id = ui.next_auto_id();
    let before = *v;
    let refused = ui.data(|d| d.get_temp::<Refused>(id)).filter(|p| p.matches_base(before));
    let mut bad: Option<f64> = refused.map(|p| p.bad);
    let stored = bad.unwrap_or(before);
    let mut d = to_display(stored, a, b);
    let speed = (d.abs() * 0.01).max(min_speed * a.abs());
    let layout = if ui.layout().main_dir() == egui::Direction::RightToLeft {
        *ui.layout()
    } else {
        egui::Layout::left_to_right(egui::Align::Center).with_main_align(egui::Align::LEFT)
    };
    let mut r = ui
        .scope_builder(egui::UiBuilder::new().layout(layout), |ui| {
            ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
            ui.add(
                egui::DragValue::new(&mut d)
                    .speed(speed)
                    .update_while_editing(false)
                    .custom_formatter(|n, _| fmt_sci(n))
                    .custom_parser(parse_sci),
            )
        })
        .inner;
    if r.changed() {
        let mut x = from_display(d, a, b);
        if r.dragged() {
            x = clamp_drag(x, lo, hi, zero_ok);
        }
        if ok(x) {
            *v = x;
            ui.data_mut(|m| m.remove_temp::<Refused>(id));
            bad = None;
        } else {
            ui.data_mut(|m| m.insert_temp(id, Refused { base: before, bad: x }));
            bad = Some(x);
            r.flags.remove(egui::response::Flags::CHANGED);
        }
    }
    let shown_out = bad.is_none() && !ok(before);
    if bad.is_some() || shown_out {
        let val = bad.unwrap_or(before);
        let msg = invalid_aff_message(val, lo, hi, a, b, zero_ok, unit, bad.is_some());
        r = mark_invalid(ui, &r, &msg);
    }
    r
}

/// [`checked_aff_unit`] without a display unit name in the invalid-value tooltip.
pub fn checked_aff(
    ui: &mut egui::Ui,
    v: &mut f64,
    a: f64,
    b: f64,
    min_speed: f64,
    lo: f64,
    hi: f64,
    zero_ok: bool,
) -> egui::Response {
    checked_aff_unit(ui, v, a, b, min_speed, lo, hi, zero_ok, "")
}

/// [`bounded_drag`] for a number with scientific-notation formatting and parsing.
pub fn bounded_sci(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64, speed: f64) -> egui::Response {
    bounded_drag(ui, v, lo, hi, |dv| dv.speed(speed).custom_formatter(|n, _| fmt_sci(n)).custom_parser(parse_sci))
}

/// Pair of bounded numeric inputs enforcing `min_allowed <= lo < hi <= max_allowed`.
#[allow(dead_code)]
pub fn bounded_range_pair(
    ui: &mut egui::Ui,
    lo: &mut f64,
    hi: &mut f64,
    min_allowed: f64,
    max_allowed: f64,
    speed: f64,
) -> bool {
    let mut changed = false;
    let id_lo = ui.next_auto_id();
    let id_hi = id_lo.with("hi");
    let before_lo = *lo;
    let before_hi = *hi;
    let ref_lo = ui.data(|d| d.get_temp::<Refused>(id_lo)).filter(|p| p.matches_base(before_lo));
    let ref_hi = ui.data(|d| d.get_temp::<Refused>(id_hi)).filter(|p| p.matches_base(before_hi));
    let mut bad_lo = ref_lo.map(|p| p.bad);
    let mut bad_hi = ref_hi.map(|p| p.bad);
    let mut d_lo = bad_lo.unwrap_or(before_lo);
    let mut d_hi = bad_hi.unwrap_or(before_hi);
    let eff_speed = speed.max(1e-12);

    let layout = egui::Layout::left_to_right(egui::Align::Center).with_main_align(egui::Align::LEFT);
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_size_before_wrap().x, ui.spacing().interact_size.y),
        layout,
        |ui| {
            ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
            let r_lo = ui.add(
                egui::DragValue::new(&mut d_lo)
                    .speed(eff_speed)
                    .prefix("min ")
                    .update_while_editing(false)
                    .custom_formatter(|n, _| fmt_sci(n))
                    .custom_parser(parse_sci),
            );
            if r_lo.changed() {
                let mut x = d_lo;
                if r_lo.dragged() {
                    let eps = (before_hi.abs() * 1e-6).max(eff_speed * 0.1);
                    let upper = if before_hi.is_finite() { (before_hi - eps).min(max_allowed) } else { max_allowed };
                    x = x.clamp(min_allowed, upper.max(min_allowed));
                }
                if accept(x, min_allowed, max_allowed, false) && x < *hi {
                    *lo = x;
                    ui.data_mut(|m| m.remove_temp::<Refused>(id_lo));
                    bad_lo = None;
                    changed = true;
                } else {
                    ui.data_mut(|m| m.insert_temp(id_lo, Refused { base: before_lo, bad: x }));
                    bad_lo = Some(x);
                }
            }
            let lo_invalid = bad_lo.is_some() || !accept(*lo, min_allowed, max_allowed, false) || !(*lo < *hi);
            if lo_invalid {
                let val = bad_lo.unwrap_or(*lo);
                let msg = if !accept(val, min_allowed, max_allowed, false) {
                    format!(
                        "Invalid minimum {}: allowed range is {}.{}",
                        fmt_sci(val),
                        range_text(min_allowed, max_allowed),
                        if bad_lo.is_some() { " The previous valid value is still used." } else { "" }
                    )
                } else {
                    format!(
                        "Invalid range: minimum ({}) must be strictly less than maximum ({}).{}",
                        fmt_sci(val),
                        fmt_sci(*hi),
                        if bad_lo.is_some() { " The previous valid value is still used." } else { "" }
                    )
                };
                mark_invalid(ui, &r_lo, &msg);
            }

            ui.label("\u{2013}");

            let r_hi = ui.add(
                egui::DragValue::new(&mut d_hi)
                    .speed(eff_speed)
                    .prefix("max ")
                    .update_while_editing(false)
                    .custom_formatter(|n, _| fmt_sci(n))
                    .custom_parser(parse_sci),
            );
            if r_hi.changed() {
                let mut x = d_hi;
                if r_hi.dragged() {
                    let eps = (before_lo.abs() * 1e-6).max(eff_speed * 0.1);
                    let lower = if before_lo.is_finite() { (before_lo + eps).max(min_allowed) } else { min_allowed };
                    x = x.clamp(lower.min(max_allowed), max_allowed);
                }
                if accept(x, min_allowed, max_allowed, false) && *lo < x {
                    *hi = x;
                    ui.data_mut(|m| m.remove_temp::<Refused>(id_hi));
                    bad_hi = None;
                    changed = true;
                } else {
                    ui.data_mut(|m| m.insert_temp(id_hi, Refused { base: before_hi, bad: x }));
                    bad_hi = Some(x);
                }
            }
            let hi_invalid = bad_hi.is_some() || !accept(*hi, min_allowed, max_allowed, false) || !(*lo < *hi);
            if hi_invalid {
                let val = bad_hi.unwrap_or(*hi);
                let msg = if !accept(val, min_allowed, max_allowed, false) {
                    format!(
                        "Invalid maximum {}: allowed range is {}.{}",
                        fmt_sci(val),
                        range_text(min_allowed, max_allowed),
                        if bad_hi.is_some() { " The previous valid value is still used." } else { "" }
                    )
                } else {
                    format!(
                        "Invalid range: maximum ({}) must be strictly greater than minimum ({}).{}",
                        fmt_sci(val),
                        fmt_sci(*lo),
                        if bad_hi.is_some() { " The previous valid value is still used." } else { "" }
                    )
                };
                mark_invalid(ui, &r_hi, &msg);
            }
        },
    );
    changed
}

/// The entries of a comma, semicolon or space separated list of finite numbers, or the first entry
/// that is not one.
pub fn parse_f64_list(text: &str) -> Result<Vec<f64>, String> {
    text.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter(|e| !e.is_empty())
        .map(|e| e.parse::<f64>().ok().filter(|v| v.is_finite()).ok_or_else(|| e.to_string()))
        .collect()
}

fn list_text(values: &[f64]) -> String {
    let entry = |v: &f64| {
        if *v != 0.0 && (v.abs() < 1e-4 || v.abs() >= 1e15) { format!("{v:e}") } else { v.to_string() }
    };
    values.iter().map(entry).collect::<Vec<_>>().join(", ")
}

/// Editor of a list of numbers. Text that does not parse stays as typed, with a red frame and a
/// tooltip naming the bad entry; `values` is written only when every entry parses. The response is
/// marked changed when `values` changed.
pub fn f64_list_edit(ui: &mut egui::Ui, id: egui::Id, values: &mut Vec<f64>, width: f32) -> egui::Response {
    // the typed text and the values it was last in step with
    let stored = ui.data(|d| d.get_temp::<(String, Vec<f64>)>(id)).filter(|(_, seen)| seen == values);
    let focused = ui.memory(|m| m.has_focus(id));
    let mut text = match stored {
        // bad text is kept until it is fixed; good text is tidied once the field is left
        Some((text, _)) if focused || parse_f64_list(&text).is_err() => text,
        _ => list_text(values),
    };
    let mut resp = ui.add(egui::TextEdit::singleline(&mut text).id(id).desired_width(width));
    let mut wrote = false;
    match parse_f64_list(&text) {
        Ok(parsed) => {
            if resp.changed() && parsed != *values {
                *values = parsed;
                wrote = true;
            }
        }
        Err(bad) => {
            let color = ui.visuals().error_fg_color;
            let stroke = egui::Stroke::new(1.5, color);
            ui.painter().rect_stroke(resp.rect, 2.0, stroke, egui::StrokeKind::Outside);
            resp = resp.on_hover_text(format!("\"{bad}\" is not a number"));
        }
    }
    resp.flags.set(egui::response::Flags::CHANGED, wrote);
    ui.data_mut(|d| d.insert_temp(id, (text, values.clone())));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_text_names_both_bounds() {
        assert_eq!(range_text(0.5, 100.0), "0.5 to 100");
        assert_eq!(range_text(1e-8, 1e6), "1e-8 to 1e6");
        assert_eq!(range_text(-5.0, 5.0), "-5 to 5");
    }

    #[test]
    fn range_text_one_sided_and_open() {
        assert_eq!(range_text(1e-8, f64::INFINITY), "at least 1e-8");
        assert_eq!(range_text(0.0, f64::INFINITY), "at least 0");
        assert_eq!(range_text(f64::NEG_INFINITY, 360.0), "at most 360");
        assert_eq!(range_text(f64::NEG_INFINITY, f64::INFINITY), "any finite number");
        assert_eq!(range_text(f64::NAN, f64::NAN), "any finite number");
    }

    #[test]
    fn accept_commits_only_values_inside_the_range() {
        assert!(accept(0.03, 1e-8, 1.0, false));
        assert!(accept(1e-8, 1e-8, 1.0, false) && accept(1.0, 1e-8, 1.0, false));
        assert!(!accept(0.0, 1e-8, 1.0, false));
        assert!(!accept(2.0, 1e-8, 1.0, false) && !accept(-1.0, 1e-8, 1.0, false));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!accept(bad, f64::NEG_INFINITY, f64::INFINITY, false));
            assert!(!accept(bad, 0.0, 1.0, true));
        }
        assert!(accept(1e300, f64::NEG_INFINITY, f64::INFINITY, false));
    }

    #[test]
    fn zero_ok_allows_exactly_zero() {
        assert!(accept(0.0, 1e-8, 1.0, true));
        assert!(accept(-0.0, 1e-8, 1.0, true));
        assert!(!accept(1e-12, 1e-8, 1.0, true));
        assert!(accept(0.5, 1e-8, 1.0, true));
        assert!(!accept(1.5, 1e-8, 1.0, true));
    }

    #[test]
    fn affine_display_round_trips() {
        let (a, b) = (1.0, -273.15);
        assert_eq!(to_display(300.0, a, b), 300.0 - 273.15);
        assert!((from_display(to_display(300.0, a, b), a, b) - 300.0).abs() < 1e-12);
        let (a, b) = (1000.0, 0.0);
        assert!((to_display(0.0025, a, b) - 2.5).abs() < 1e-12);
        assert!((from_display(2.5, a, b) - 0.0025).abs() < 1e-15);
        let (a, b) = (-2.0, 10.0);
        assert_eq!(to_display(3.0, a, b), 4.0);
        assert_eq!(from_display(4.0, a, b), 3.0);
    }

    #[test]
    fn identity_display_is_bit_exact() {
        for v in [0.1 + 0.2, 1e-300, -7.123456789012345, 123456.789] {
            assert_eq!(to_display(v, 1.0, 0.0).to_bits(), v.to_bits());
            assert_eq!(from_display(v, 1.0, 0.0).to_bits(), v.to_bits());
        }
    }

    #[test]
    fn typed_display_value_is_checked_in_the_stored_unit() {
        let (a, b, lo, hi) = (1000.0, 0.0, 1e-6, 1.0);
        assert!(accept(from_display(250.0, a, b), lo, hi, false));
        assert!(!accept(from_display(2000.0, a, b), lo, hi, false));
        assert!(!accept(from_display(0.0, a, b), lo, hi, false));
        assert!(accept(from_display(0.0, a, b), lo, hi, true));
    }

    #[test]
    fn drag_stays_inside_the_range() {
        assert_eq!(clamp_drag(5.0, 1.0, 10.0, false), 5.0);
        assert_eq!(clamp_drag(-3.0, 1.0, 10.0, false), 1.0);
        assert_eq!(clamp_drag(30.0, 1.0, 10.0, false), 10.0);
        assert_eq!(clamp_drag(0.2, 1.0, 10.0, false), 1.0);
        assert_eq!(clamp_drag(0.0, 1.0, 10.0, false), 1.0);
    }

    #[test]
    fn drag_snaps_between_zero_and_the_minimum_when_zero_is_allowed() {
        let (lo, hi) = (1e-3, 1.0);
        assert_eq!(clamp_drag(1e-4, lo, hi, true), 0.0);
        assert_eq!(clamp_drag(4.9e-4, lo, hi, true), 0.0);
        assert_eq!(clamp_drag(5.0e-4, lo, hi, true), lo);
        assert_eq!(clamp_drag(9e-4, lo, hi, true), lo);
        assert_eq!(clamp_drag(0.0, lo, hi, true), lo);
        assert_eq!(clamp_drag(0.3, lo, hi, true), 0.3);
        assert_eq!(clamp_drag(7.0, lo, hi, true), hi);
        assert_eq!(clamp_drag(-5.0, lo, hi, true), lo);
    }

    #[test]
    fn dragged_values_are_always_accepted() {
        for (lo, hi, zero_ok) in [(1e-3, 1.0, true), (1e-3, 1.0, false), (-5.0, 5.0, false)] {
            for x in [-100.0, -5.0, -1e-9, 0.0, 1e-9, 5e-4, 1e-3, 0.5, 1.0, 7.0, 1e6] {
                let c = clamp_drag(x, lo, hi, zero_ok);
                assert!(accept(c, lo, hi, zero_ok), "x = {x}, range {lo}..{hi}, zero_ok {zero_ok}: {c}");
            }
        }
    }

    #[test]
    fn range_text_uses_the_field_number_format() {
        assert_eq!(range_text(0.1 + 0.2, 1e5), "0.3 to 1e5");
    }

    #[test]
    fn invalid_aff_message_reports_celsius_offset_in_display_unit() {
        let (a, b) = (1.0, -273.15);
        let bad_stored = from_display(-300.0, a, b);
        let msg = invalid_aff_message(bad_stored, 1.0, f64::INFINITY, a, b, false, "°C", false);
        assert_eq!(msg, "Invalid value -300 °C: allowed is at least -272.15 °C.");
    }

    #[test]
    fn invalid_aff_message_reports_ms_scale_and_zero_ok() {
        let (a, b) = (1000.0, 0.0);
        let bad_stored = from_display(2000.0, a, b);
        let msg = invalid_aff_message(bad_stored, 1e-6, 1.0, a, b, true, "ms", true);
        assert_eq!(
            msg,
            "Invalid value 2000 ms: allowed is 0 ms or 0.001 to 1000 ms. The previous valid value is still used."
        );
    }

    #[test]
    fn display_range_swaps_bounds_for_negative_scale() {
        let (lo, hi) = display_range(1.0, f64::INFINITY, -2.0, 10.0);
        assert!(lo.is_infinite() && lo.is_sign_negative());
        assert_eq!(hi, 8.0);
        let msg = invalid_aff_message(0.0, 1.0, f64::INFINITY, -2.0, 10.0, false, "", false);
        assert_eq!(msg, "Invalid value 10: allowed is at most 8.");
    }

    #[test]
    fn refused_matches_nan_base_by_bits() {
        let r = Refused { base: f64::NAN, bad: 1.0 };
        assert!(r.matches_base(f64::NAN));
        assert!(!r.matches_base(0.0));
        assert!(!accept(f64::NAN, f64::NEG_INFINITY, f64::INFINITY, false));
    }

    #[test]
    fn number_lists_parse_whole_or_not_at_all() {
        assert_eq!(super::parse_f64_list("1, 2;3  4e-1"), Ok(vec![1.0, 2.0, 3.0, 0.4]));
        assert_eq!(super::parse_f64_list(""), Ok(vec![]));
        assert_eq!(super::parse_f64_list("1, 2,"), Ok(vec![1.0, 2.0]));
        assert_eq!(super::parse_f64_list("1, 2, 3o"), Err("3o".to_string()));
        assert_eq!(super::parse_f64_list("inf"), Err("inf".to_string()));
    }
}
