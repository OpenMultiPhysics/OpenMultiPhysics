//! Desktop-parity light and dark theme, WCAG AA status colors, series palette,
//! and scientific number formatting for `omp-web`.
//!
//! Both `Theme::Dark` and `Theme::Light` slots of the egui context are configured
//! once at start-up using pure neutral greys (`R == G == B`) with >= 4.5:1 body
//! and weak text contrast on panels and cards, and a minimum 11 pt font floor.

use eframe::egui::{self, Color32, CornerRadius, FontId, Margin, Stroke, TextStyle, Theme, ThemePreference, Visuals, vec2};

// ------------------------------------------------------------------ surface & semantic colors

/// Top application bar fill (`#131313` dark / `#DCDCDC` light).
#[allow(dead_code)]
pub fn bar_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(0x13) } else { Color32::from_gray(0xDC) }
}

/// Page / canvas backdrop fill (`#1D1D1D` dark / `#F5F5F5` light).
#[allow(dead_code)]
pub fn page_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(0x1D) } else { Color32::from_gray(0xF5) }
}

/// Primary panel and card surface fill (`#252525` dark / `#FFFFFF` light).
#[allow(dead_code)]
pub fn panel_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(0x25) } else { Color32::WHITE }
}

/// Secondary / recessed panel surface (`#202020` dark / `#EFEFEF` light).
#[allow(dead_code)]
pub fn panel_alt_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(0x20) } else { Color32::from_gray(0xEF) }
}

/// Recessed control track / code well fill (`#2D2D2D` dark / `#E8E8E8` light).
#[allow(dead_code)]
pub fn well_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(0x2D) } else { Color32::from_gray(0xE8) }
}

/// Solid primary-accent button fill (`#3276CC` dark / `#236EAD` light).
#[allow(dead_code)]
pub fn solid_accent_bg(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x32, 0x76, 0xCC) } else { Color32::from_rgb(0x23, 0x6E, 0xAD) }
}

/// Error text, outlines, and badges (>= 4.5:1 on panels and cards).
pub fn error(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xF5, 0x90, 0x89) } else { Color32::from_rgb(0xB3, 0x26, 0x1E) }
}

/// Warning text, dirty markers, and auth badges (>= 4.5:1 on panels and cards).
pub fn warn(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0xEC, 0xAA, 0x46) } else { Color32::from_rgb(0x8A, 0x52, 0x00) }
}

/// Positive / connected status color (>= 4.5:1 on panels).
pub fn success(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x6F, 0xD0, 0x8C) } else { Color32::from_rgb(0x1B, 0x72, 0x38) }
}

/// Informational / link / connecting status color (>= 4.5:1 on panels).
pub fn info(dark: bool) -> Color32 {
    accent(dark)
}

/// Primary accent for active focus, hovered cards, links, and selected highlights (>= 4.5:1 on panels).
pub fn accent(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(0x56, 0x98, 0xF5) } else { Color32::from_rgb(0x23, 0x6E, 0xAD) }
}

/// Card surface fill (gallery cards, map boxes, banners).
pub fn card_fill(dark: bool, hovered: bool) -> Color32 {
    match (dark, hovered) {
        (true, false) => panel_fill(true),
        (true, true) => Color32::from_gray(0x2F),
        (false, false) => panel_fill(false),
        (false, true) => Color32::from_gray(0xF2),
    }
}

/// Subtle resting card / box outline stroke (`#3A3A3A` dark / `#D9D9D9` light).
pub fn card_stroke(dark: bool) -> Color32 {
    if dark { Color32::from_gray(0x3A) } else { Color32::from_gray(0xD9) }
}

/// Plot line color for series index `i` (high contrast on dark or light plot canvas).
pub fn series_line(i: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(0x56, 0x98, 0xF5),
        Color32::from_rgb(0xE8, 0x92, 0x42),
        Color32::from_rgb(0x4D, 0xC4, 0x7E),
        Color32::from_rgb(0xEC, 0x6C, 0x6C),
        Color32::from_rgb(0xAD, 0x8A, 0xF5),
        Color32::from_rgb(0x3E, 0xBD, 0xC7),
        Color32::from_rgb(0xDF, 0xAA, 0x35),
        Color32::from_rgb(0xE8, 0x7A, 0xB3),
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(0x00, 0x66, 0xBC),
        Color32::from_rgb(0xC4, 0x5E, 0x00),
        Color32::from_rgb(0x00, 0x82, 0x5C),
        Color32::from_rgb(0xC2, 0x34, 0x1C),
        Color32::from_rgb(0x66, 0x4A, 0xBC),
        Color32::from_rgb(0x00, 0x7E, 0xA8),
        Color32::from_rgb(0x94, 0x72, 0x00),
        Color32::from_rgb(0xAA, 0x38, 0x86),
    ];
    if dark { DARK[i % DARK.len()] } else { LIGHT[i % LIGHT.len()] }
}

/// Series label text color for index `i` (>= 4.5:1 on panels and cards).
pub fn series_text(i: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(0x56, 0x98, 0xF5),
        Color32::from_rgb(0xE8, 0x92, 0x42),
        Color32::from_rgb(0x4D, 0xC4, 0x7E),
        Color32::from_rgb(0xEC, 0x6C, 0x6C),
        Color32::from_rgb(0xAD, 0x8A, 0xF5),
        Color32::from_rgb(0x3E, 0xBD, 0xC7),
        Color32::from_rgb(0xDF, 0xAA, 0x35),
        Color32::from_rgb(0xE8, 0x7A, 0xB3),
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(0x00, 0x5C, 0xAC),
        Color32::from_rgb(0xA2, 0x4A, 0x00),
        Color32::from_rgb(0x00, 0x70, 0x4E),
        Color32::from_rgb(0xAE, 0x28, 0x14),
        Color32::from_rgb(0x5C, 0x40, 0xB0),
        Color32::from_rgb(0x00, 0x6C, 0x92),
        Color32::from_rgb(0x7C, 0x5E, 0x00),
        Color32::from_rgb(0x98, 0x2C, 0x76),
    ];
    if dark { DARK[i % DARK.len()] } else { LIGHT[i % LIGHT.len()] }
}

// ------------------------------------------------------------------ visuals & setup

fn visuals(dark: bool) -> Visuals {
    let mut v = if dark { Visuals::dark() } else { Visuals::light() };
    let r_sm = CornerRadius::same(2);
    let r_md = CornerRadius::same(4);
    if dark {
        // Neutral pure-grey ramp matching desktop Neutral dark palette.
        v.panel_fill = panel_fill(true);
        v.window_fill = panel_fill(true);
        v.extreme_bg_color = page_fill(true);
        v.faint_bg_color = panel_alt_fill(true);
        v.code_bg_color = well_fill(true);
        v.window_stroke = Stroke::new(1.0, card_stroke(true));

        v.widgets.noninteractive.bg_fill = panel_fill(true);
        v.widgets.noninteractive.weak_bg_fill = panel_fill(true);
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(0xEB);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, card_stroke(true));
        v.widgets.noninteractive.corner_radius = r_sm;

        v.widgets.inactive.bg_fill = well_fill(true);
        v.widgets.inactive.weak_bg_fill = well_fill(true);
        v.widgets.inactive.fg_stroke.color = Color32::from_gray(0xEB);
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_gray(0x46));
        v.widgets.inactive.corner_radius = r_sm;

        v.widgets.hovered.bg_fill = Color32::from_gray(0x34);
        v.widgets.hovered.weak_bg_fill = Color32::from_gray(0x34);
        v.widgets.hovered.fg_stroke.color = Color32::WHITE;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_gray(0x4E));
        v.widgets.hovered.corner_radius = r_sm;

        v.widgets.active.bg_fill = Color32::from_gray(0x3E);
        v.widgets.active.weak_bg_fill = Color32::from_gray(0x3E);
        v.widgets.active.fg_stroke.color = Color32::WHITE;
        v.widgets.active.bg_stroke = Stroke::new(1.0, accent(true));
        v.widgets.active.corner_radius = r_sm;

        v.widgets.open.bg_fill = Color32::from_gray(0x34);
        v.widgets.open.weak_bg_fill = Color32::from_gray(0x34);
        v.widgets.open.fg_stroke.color = Color32::from_gray(0xEB);
        v.widgets.open.bg_stroke = Stroke::new(1.0, card_stroke(true));
        v.widgets.open.corner_radius = r_sm;

        v.weak_text_color = Some(Color32::from_gray(0x8C));
        v.selection.bg_fill = Color32::from_rgb(0x2A, 0x46, 0x6E);
        v.selection.stroke = Stroke::new(1.0, accent(true));
    } else {
        // Neutral pure-grey ramp matching desktop Neutral light palette.
        v.panel_fill = panel_fill(false);
        v.window_fill = panel_fill(false);
        v.extreme_bg_color = Color32::WHITE;
        v.faint_bg_color = panel_alt_fill(false);
        v.code_bg_color = well_fill(false);
        v.window_stroke = Stroke::new(1.0, card_stroke(false));

        v.widgets.noninteractive.bg_fill = panel_fill(false);
        v.widgets.noninteractive.weak_bg_fill = panel_fill(false);
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(0x1A);
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, card_stroke(false));
        v.widgets.noninteractive.corner_radius = r_sm;

        v.widgets.inactive.bg_fill = panel_alt_fill(false);
        v.widgets.inactive.weak_bg_fill = panel_alt_fill(false);
        v.widgets.inactive.fg_stroke.color = Color32::from_gray(0x1A);
        v.widgets.inactive.bg_stroke = Stroke::new(1.0, Color32::from_gray(0xC8));
        v.widgets.inactive.corner_radius = r_sm;

        v.widgets.hovered.bg_fill = well_fill(false);
        v.widgets.hovered.weak_bg_fill = well_fill(false);
        v.widgets.hovered.fg_stroke.color = Color32::from_gray(0x1A);
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, Color32::from_gray(0xBE));
        v.widgets.hovered.corner_radius = r_sm;

        v.widgets.active.bg_fill = Color32::from_gray(0xDC);
        v.widgets.active.weak_bg_fill = Color32::from_gray(0xDC);
        v.widgets.active.fg_stroke.color = Color32::from_gray(0x1A);
        v.widgets.active.bg_stroke = Stroke::new(1.0, accent(false));
        v.widgets.active.corner_radius = r_sm;

        v.widgets.open.bg_fill = well_fill(false);
        v.widgets.open.weak_bg_fill = well_fill(false);
        v.widgets.open.fg_stroke.color = Color32::from_gray(0x1A);
        v.widgets.open.bg_stroke = Stroke::new(1.0, card_stroke(false));
        v.widgets.open.corner_radius = r_sm;

        v.weak_text_color = Some(Color32::from_gray(0x6E));
        v.selection.bg_fill = Color32::from_rgb(0xE3, 0xEE, 0xF9);
        v.selection.stroke = Stroke::new(1.0, accent(false));
    }

    v.window_corner_radius = r_md;
    v.menu_corner_radius = r_md;
    v.error_fg_color = error(dark);
    v.warn_fg_color = warn(dark);
    v.hyperlink_color = info(dark);
    v
}

/// Configures both dark and light styles once at application startup.
pub fn install(ctx: &egui::Context) {
    for theme in [Theme::Dark, Theme::Light] {
        ctx.set_visuals_of(theme, visuals(theme == Theme::Dark));
        ctx.style_mut_of(theme, |s| {
            s.text_styles.insert(TextStyle::Small, FontId::proportional(11.0));
            s.text_styles.insert(TextStyle::Body, FontId::proportional(12.5));
            s.text_styles.insert(TextStyle::Button, FontId::proportional(12.5));
            s.text_styles.insert(TextStyle::Monospace, FontId::monospace(12.0));
            s.interaction.tooltip_delay = 0.15;
            s.spacing.window_margin = Margin::same(10);
            s.spacing.button_padding = vec2(8.0, 3.5);
            s.spacing.item_spacing = vec2(6.0, 5.0);
            s.spacing.interact_size.y = 24.0;
        });
    }
}

/// Compact Light / Dark / System theme picker for the top bar.
pub fn picker(ui: &mut egui::Ui) {
    let current = ui.ctx().options(|o| o.theme_preference);
    let label = match current {
        ThemePreference::System => "Theme: Auto",
        ThemePreference::Light => "Theme: Light",
        ThemePreference::Dark => "Theme: Dark",
    };
    egui::ComboBox::from_id_salt("web_theme_picker").selected_text(label).width(104.0).show_ui(ui, |ui| {
        for (pref, text) in
            [(ThemePreference::System, "System"), (ThemePreference::Light, "Light"), (ThemePreference::Dark, "Dark")]
        {
            if ui.selectable_label(current == pref, text).clicked() {
                ui.ctx().set_theme(pref);
            }
        }
    });
}

// ------------------------------------------------------------------ number formatting

/// Formats a result value with up to 2 decimal places inside `[1e-2, 1e5)` and compact
/// scientific notation outside, trimming trailing zeros. NaN shows as "–", infinities as "∞" / "-∞".
pub fn fmt2(v: f64) -> String {
    if v.is_nan() {
        return "\u{2013}".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "\u{221e}".into() } else { "-\u{221e}".into() };
    }
    let a = v.abs();
    if a == 0.0 {
        return "0".into();
    }
    let sci = || {
        let s = format!("{v:.2e}");
        match s.split_once('e') {
            Some((m, e)) => format!("{}e{e}", trim_zeros(m)),
            None => s,
        }
    };
    if !(1e-2..1e5).contains(&a) {
        return sci();
    }
    let s = format!("{v:.2}");
    if s.parse::<f64>().is_ok_and(|r| r.abs() >= 1e5) {
        return sci();
    }
    trim_zeros(&s)
}

fn trim_zeros(s: &str) -> String {
    let t = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { s };
    if t == "-0" { "0".into() } else { t.to_string() }
}

/// Plot axis tick label matching `fmt2`, adding decimals only when `step < 0.01`.
pub fn fmt_tick(v: f64, step: f64) -> String {
    if !(step > 0.0) || step >= 0.01 || !v.is_finite() || v == 0.0 {
        return fmt2(v);
    }
    let a = v.abs();
    if !(1e-3..1e5).contains(&a) {
        return fmt2(v);
    }
    let dec = (-step.log10()).ceil().clamp(2.0, 9.0) as usize;
    trim_zeros(&format!("{v:.dec$}"))
}

/// Human-readable tick label for a log10-transformed axis (`0.01`, `0.1`, `1`, `10`, `100`, `1e3`, `1e-3`).
pub fn log_tick(log10_v: f64) -> String {
    if !log10_v.is_finite() {
        return String::new();
    }
    let rounded = log10_v.round();
    if (log10_v - rounded).abs() < 1e-6 {
        match rounded as i32 {
            -2 => "0.01".into(),
            -1 => "0.1".into(),
            0 => "1".into(),
            1 => "10".into(),
            2 => "100".into(),
            d => format!("1e{d}"),
        }
    } else {
        fmt2(10f64.powf(log10_v))
    }
}

/// Compact scientific formatter for editable numeric fields (preserves up to 9 significant digits).
pub fn fmt_sci(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return if v == 0.0 { "0".into() } else { format!("{v}") };
    }
    let r: f64 = format!("{v:.8e}").parse().unwrap_or(v);
    if !(1e-3..1e5).contains(&r.abs()) { format!("{r:e}") } else { format!("{r}") }
}

/// Parses plain decimals, `e`/`E` scientific notation, and `1x10^-6` / `1×10^-6` forms.
/// Rejects non-finite values.
pub fn parse_sci(text: &str) -> Option<f64> {
    let t: String = text
        .trim()
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .map(|c| if c == '\u{2212}' { '-' } else { c })
        .collect();
    if t.is_empty() {
        return None;
    }
    let lower = t.to_lowercase();
    let v = match lower.split_once('^') {
        Some((m, e)) => {
            let m = m.strip_suffix("10")?;
            let m = m.strip_suffix(['x', '*', '\u{d7}', '\u{b7}'])?;
            m.parse::<f64>().ok()? * 10f64.powf(e.parse::<f64>().ok()?)
        }
        None => lower.parse::<f64>().ok()?,
    };
    v.is_finite().then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rel_lum(c: Color32) -> f64 {
        let lin = |u: u8| {
            let x = u as f64 / 255.0;
            if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
    }

    fn contrast(a: Color32, b: Color32) -> f64 {
        let (la, lb) = (rel_lum(a), rel_lum(b));
        let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    #[test]
    fn web_theme_tokens_meet_wcag_aa() {
        for dark in [true, false] {
            let v = visuals(dark);
            for bg in [v.panel_fill, card_fill(dark, false), v.extreme_bg_color] {
                assert_eq!((bg.r(), bg.g()), (bg.g(), bg.b()), "neutral grey expected for dark={dark}");
            }
            for (name, fg) in [
                ("body", v.widgets.noninteractive.fg_stroke.color),
                ("weak", v.weak_text_color.unwrap()),
                ("error", error(dark)),
                ("warn", warn(dark)),
                ("success", success(dark)),
                ("info", info(dark)),
                ("accent", accent(dark)),
            ] {
                for bg in [v.panel_fill, card_fill(dark, false)] {
                    let cr = contrast(fg, bg);
                    assert!(cr >= 4.5, "web {name} dark={dark} contrast {cr:.2} < 4.5");
                }
            }
            for i in 0..8 {
                let cr_line = contrast(series_line(i, dark), v.extreme_bg_color);
                assert!(cr_line >= 3.0, "web series_line({i}, dark={dark}) contrast {cr_line:.2} < 3.0");
                let cr_txt = contrast(series_text(i, dark), v.panel_fill);
                assert!(cr_txt >= 4.5, "web series_text({i}, dark={dark}) contrast {cr_txt:.2} < 4.5");
            }
        }
    }

    #[test]
    fn web_sci_and_log_formatters_work() {
        assert_eq!(parse_sci("1e-5"), Some(1e-5));
        assert_eq!(parse_sci("2.5×10^-3"), Some(2.5e-3));
        assert_eq!(parse_sci("NaN"), None);
        assert_eq!(fmt_sci(1e-5), "1e-5");
        assert_eq!(log_tick(0.0), "1");
        assert_eq!(log_tick(3.0), "1e3");
        assert_eq!(log_tick(-2.0), "0.01");
    }
}
