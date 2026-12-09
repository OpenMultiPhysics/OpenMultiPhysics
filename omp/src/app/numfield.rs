//! Bounded numeric inputs. A typed value is checked when the field loses focus (click away or Enter),
//! never while typing, so `0.03` can be entered even when the minimum is `1e-8` (the intermediate `0`
//! is not forced to the minimum). A value outside the allowed range is not committed and not changed:
//! it stays displayed with a red frame and a hover text naming the allowed range, and the stored value
//! keeps its last valid content. Dragging stays clamped to the range (no typed value is altered).

use super::theme;
use eframe::egui::{self, Color32};

/// Typed value that was refused; `base` is the stored value it was typed over (a changed stored value
/// makes the refused text stale).
#[derive(Clone, Copy, Default)]
struct Refused {
    base: f64,
    bad: f64,
}

/// Whether a typed or computed value `x` is committed: finite and inside `lo..=hi`, or exactly 0 when `zero_ok`.
pub(super) fn accept(x: f64, lo: f64, hi: f64, zero_ok: bool) -> bool {
    x.is_finite() && ((zero_ok && x == 0.0) || (x >= lo && x <= hi))
}

/// Display value `a·v + b` of the stored value `v` (the stored value itself for the identity, bit for bit).
pub(super) fn to_display(v: f64, a: f64, b: f64) -> f64 {
    if a == 1.0 && b == 0.0 { v } else { a * v + b }
}

/// Stored value of the display value `d = a·v + b`.
pub(super) fn from_display(d: f64, a: f64, b: f64) -> f64 {
    if a == 1.0 && b == 0.0 { d } else { (d - b) / a }
}

/// A dragged value kept inside the range (dragging never produces a typed value). With `zero_ok`, a value between 0
/// and `lo` snaps to 0 when it is nearer to 0 than to `lo`, else to `lo`, so the drag can reach the "0 = automatic" value.
pub(super) fn clamp_drag(x: f64, lo: f64, hi: f64, zero_ok: bool) -> f64 {
    if zero_ok && x > 0.0 && x < lo { if x < 0.5 * lo { 0.0 } else { lo } } else { x.max(lo).min(hi) }
}

/// Allowed range as text for hover messages.
pub(super) fn range_text(lo: f64, hi: f64) -> String {
    let f = |x: f64| omp::model::fmt_sci(x);
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => format!("{} to {}", f(lo), f(hi)),
        (true, false) => format!("at least {}", f(lo)),
        (false, true) => format!("at most {}", f(hi)),
        (false, false) => "any finite number".into(),
    }
}

/// Red frame and hover text on `r` for an invalid value. The message replaces the caller's own hover text
/// while the value is invalid: the returned response is flagged as not enabled, which makes a following
/// `.on_hover_text(..)` show nothing (egui would stack a second tooltip on the same widget otherwise).
pub(super) fn mark_invalid(ui: &egui::Ui, r: &egui::Response, what: &str) -> egui::Response {
    let col: Color32 = theme::error(ui.visuals().dark_mode);
    ui.painter().rect_stroke(r.rect.expand(1.0), 3.0, egui::Stroke::new(1.5, col), egui::StrokeKind::Outside);
    let mut out = r.clone().on_hover_text(what.to_string());
    out.flags.remove(egui::response::Flags::ENABLED);
    out
}

/// `DragValue` of `v` restricted to `lo..=hi` with validation on lost focus (see the module docs).
/// `cfg` sets speed, formatter, prefix / suffix etc. of the inner `DragValue` (do not set `range`).
/// The response is `changed()` when a valid value was stored. A stored value outside the range (an old
/// file) is shown as invalid and left as it is.
pub(super) fn bounded_drag<T: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    v: &mut T,
    lo: f64,
    hi: f64,
    cfg: impl for<'a> FnOnce(egui::DragValue<'a>) -> egui::DragValue<'a>,
) -> egui::Response {
    let id = ui.next_auto_id();
    let before = v.to_f64();
    let refused = ui.data(|d| d.get_temp::<Refused>(id)).filter(|p| p.base == before);
    let mut d: T = match refused {
        Some(p) => T::from_f64(p.bad),
        None => *v,
    };
    let mut bad: Option<f64> = refused.map(|p| p.bad);
    let mut r = ui.add(cfg(egui::DragValue::new(&mut d).update_while_editing(false)));
    if r.changed() {
        let mut x = d.to_f64();
        if r.dragged() {
            // dragging never produces a typed value: keep it inside the range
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
    let shown_out = bad.is_none() && !(before >= lo && before <= hi);
    if bad.is_some() || shown_out {
        let val = bad.unwrap_or(before);
        let msg = format!("Invalid value {}: allowed range is {}.{}", omp::model::fmt_sci(val), range_text(lo, hi), if bad.is_some() { " The previous valid value is still used." } else { "" });
        r = mark_invalid(ui, &r, &msg);
    }
    r
}

/// Number input showing the stored value `v` as `a·v + b` (display unit), allowed `lo..=hi` in the stored
/// unit, plus exactly 0 when `zero_ok` (e.g. 0 = automatic time step). Validation on lost focus as in
/// [`bounded_drag`]. `min_speed` is the minimum drag speed in the stored unit.
pub(super) fn checked_aff(ui: &mut egui::Ui, v: &mut f64, a: f64, b: f64, min_speed: f64, lo: f64, hi: f64, zero_ok: bool) -> egui::Response {
    let ok = |x: f64| accept(x, lo, hi, zero_ok);
    let id = ui.next_auto_id();
    let before = *v;
    let refused = ui.data(|d| d.get_temp::<Refused>(id)).filter(|p| p.base == before);
    let mut bad: Option<f64> = refused.map(|p| p.bad);
    let stored = bad.unwrap_or(before);
    let mut d = to_display(stored, a, b);
    let speed = (d.abs() * 0.01).max(min_speed * a.abs());
    let mut r = ui.add(egui::DragValue::new(&mut d).speed(speed).update_while_editing(false).custom_formatter(|n, _| omp::model::fmt_sci(n)).custom_parser(omp::model::parse_sci));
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
        let rt = range_text(lo, hi);
        let allowed = if zero_ok { format!("0 or {rt}") } else { rt };
        let msg = format!("Invalid value {}: allowed is {}.{}", omp::model::fmt_sci(val), allowed, if bad.is_some() { " The previous valid value is still used." } else { "" });
        r = mark_invalid(ui, &r, &msg);
    }
    r
}

/// [`bounded_drag`] for a number with the project's scientific-notation formatting / parsing.
pub(super) fn bounded_sci(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64, speed: f64) -> egui::Response {
    bounded_drag(ui, v, lo, hi, |dv| dv.speed(speed).custom_formatter(|n, _| omp::model::fmt_sci(n)).custom_parser(omp::model::parse_sci))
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
        // not-a-number bounds are not finite either
        assert_eq!(range_text(f64::NAN, f64::NAN), "any finite number");
    }

    #[test]
    fn accept_commits_only_values_inside_the_range() {
        assert!(accept(0.03, 1e-8, 1.0, false), "a small typed value above the minimum");
        assert!(accept(1e-8, 1e-8, 1.0, false) && accept(1.0, 1e-8, 1.0, false), "the bounds are allowed");
        assert!(!accept(0.0, 1e-8, 1.0, false), "zero below the minimum is refused");
        assert!(!accept(2.0, 1e-8, 1.0, false) && !accept(-1.0, 1e-8, 1.0, false));
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!accept(bad, f64::NEG_INFINITY, f64::INFINITY, false), "{bad} is never a value");
            assert!(!accept(bad, 0.0, 1.0, true));
        }
        assert!(accept(1e300, f64::NEG_INFINITY, f64::INFINITY, false), "an open range takes any finite number");
    }

    #[test]
    fn zero_ok_allows_exactly_zero() {
        assert!(accept(0.0, 1e-8, 1.0, true), "0 = automatic");
        assert!(accept(-0.0, 1e-8, 1.0, true));
        assert!(!accept(1e-12, 1e-8, 1.0, true), "just above zero is still below the minimum");
        assert!(accept(0.5, 1e-8, 1.0, true));
        assert!(!accept(1.5, 1e-8, 1.0, true));
    }

    #[test]
    fn affine_display_round_trips() {
        // degrees C from kelvin: d = v - 273.15
        let (a, b) = (1.0, -273.15);
        assert_eq!(to_display(300.0, a, b), 300.0 - 273.15);
        assert!((from_display(to_display(300.0, a, b), a, b) - 300.0).abs() < 1e-12);
        // millimetres from metres: d = 1000 v
        let (a, b) = (1000.0, 0.0);
        assert!((to_display(0.0025, a, b) - 2.5).abs() < 1e-12);
        assert!((from_display(2.5, a, b) - 0.0025).abs() < 1e-15);
        // a negative factor and an offset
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

    /// The range is checked in the stored unit: a converted typed value is accepted or refused by where it lands.
    #[test]
    fn typed_display_value_is_checked_in_the_stored_unit() {
        // stored in s, shown in ms; allowed 1 µs to 1 s
        let (a, b, lo, hi) = (1000.0, 0.0, 1e-6, 1.0);
        assert!(accept(from_display(250.0, a, b), lo, hi, false), "250 ms");
        assert!(!accept(from_display(2000.0, a, b), lo, hi, false), "2000 ms is 2 s, above the maximum");
        assert!(!accept(from_display(0.0, a, b), lo, hi, false));
        assert!(accept(from_display(0.0, a, b), lo, hi, true), "0 = automatic");
    }

    #[test]
    fn drag_stays_inside_the_range() {
        assert_eq!(clamp_drag(5.0, 1.0, 10.0, false), 5.0);
        assert_eq!(clamp_drag(-3.0, 1.0, 10.0, false), 1.0);
        assert_eq!(clamp_drag(30.0, 1.0, 10.0, false), 10.0);
        // without zero_ok, a value between 0 and the minimum goes to the minimum
        assert_eq!(clamp_drag(0.2, 1.0, 10.0, false), 1.0);
        assert_eq!(clamp_drag(0.0, 1.0, 10.0, false), 1.0);
    }

    #[test]
    fn drag_snaps_between_zero_and_the_minimum_when_zero_is_allowed() {
        let (lo, hi) = (1e-3, 1.0);
        assert_eq!(clamp_drag(1e-4, lo, hi, true), 0.0, "nearer to 0");
        assert_eq!(clamp_drag(4.9e-4, lo, hi, true), 0.0);
        assert_eq!(clamp_drag(5.0e-4, lo, hi, true), lo, "half way and beyond goes to the minimum");
        assert_eq!(clamp_drag(9e-4, lo, hi, true), lo);
        // exactly 0 is not between 0 and the minimum: it clamps like any value below the range
        assert_eq!(clamp_drag(0.0, lo, hi, true), lo);
        assert_eq!(clamp_drag(0.3, lo, hi, true), 0.3);
        assert_eq!(clamp_drag(7.0, lo, hi, true), hi);
        assert_eq!(clamp_drag(-5.0, lo, hi, true), lo, "a negative value is below the range, not zero");
    }

    /// A dragged value is always committable, so a drag never lands in the refused state.
    #[test]
    fn dragged_values_are_always_accepted() {
        for (lo, hi, zero_ok) in [(1e-3, 1.0, true), (1e-3, 1.0, false), (-5.0, 5.0, false)] {
            for x in [-100.0, -5.0, -1e-9, 0.0, 1e-9, 5e-4, 1e-3, 0.5, 1.0, 7.0, 1e6] {
                let c = clamp_drag(x, lo, hi, zero_ok);
                assert!(accept(c, lo, hi, zero_ok), "x = {x}, range {lo}..{hi}, zero_ok {zero_ok}: {c}");
            }
        }
    }

    /// The range text uses the project's number format, so the hover text shows the same digits
    /// as the field (no float noise from a bound such as 0.1 + 0.2).
    #[test]
    fn range_text_uses_the_field_number_format() {
        assert_eq!(range_text(0.1 + 0.2, 1e5), "0.3 to 1e5");
    }
}
