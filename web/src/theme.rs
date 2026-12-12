//! Desktop-parity light and dark theme, WCAG AA status colors, series palette,
//! and scientific number formatting for `omp-web`.
//!
//! Both `Theme::Dark` and `Theme::Light` slots of the egui context are configured
//! once at start-up using pure neutral greys (`R == G == B`) with >= 4.5:1 body
//! and weak text contrast on panels and cards, and a minimum 11 pt font floor.

use eframe::egui::{self, Color32, FontId, TextStyle, Theme, ThemePreference, Visuals};

// ------------------------------------------------------------------ semantic colors

/// Error text, outlines, and badges (>= 4.5:1 on panels and cards).
pub fn error(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(240, 108, 90) } else { Color32::from_rgb(175, 30, 25) }
}

/// Warning text, dirty markers, and auth badges (>= 4.5:1 on panels and cards).
pub fn warn(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 175, 70) } else { Color32::from_rgb(138, 78, 0) }
}

/// Positive / connected status color (>= 4.5:1 on panels).
pub fn success(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 210, 120) } else { Color32::from_rgb(22, 122, 50) }
}

/// Informational / link / connecting status color (>= 4.5:1 on panels).
pub fn info(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(130, 185, 250) } else { Color32::from_rgb(24, 82, 170) }
}

/// Primary accent for active focus, hovered cards, and selected highlights.
pub fn accent(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(80, 145, 235) } else { Color32::from_rgb(30, 95, 195) }
}

/// Card surface fill (gallery cards, map boxes, banners).
pub fn card_fill(dark: bool, hovered: bool) -> Color32 {
    match (dark, hovered) {
        (true, false) => Color32::from_gray(33),
        (true, true) => Color32::from_gray(40),
        (false, false) => Color32::from_gray(252),
        (false, true) => Color32::WHITE,
    }
}

/// Subtle resting card / box outline stroke.
pub fn card_stroke(dark: bool) -> Color32 {
    if dark { Color32::from_gray(56) } else { Color32::from_gray(208) }
}

/// Plot line color for series index `i` (high contrast on dark or light plot canvas).
pub fn series_line(i: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(86, 156, 236),
        Color32::from_rgb(236, 128, 72),
        Color32::from_rgb(110, 200, 110),
        Color32::from_rgb(214, 108, 210),
        Color32::from_rgb(232, 198, 72),
        Color32::from_rgb(80, 204, 204),
        Color32::from_rgb(232, 98, 108),
        Color32::from_rgb(164, 156, 240),
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(26, 102, 196),
        Color32::from_rgb(196, 78, 24),
        Color32::from_rgb(28, 132, 54),
        Color32::from_rgb(148, 42, 152),
        Color32::from_rgb(154, 112, 0),
        Color32::from_rgb(14, 128, 138),
        Color32::from_rgb(184, 38, 52),
        Color32::from_rgb(88, 74, 178),
    ];
    if dark { DARK[i % DARK.len()] } else { LIGHT[i % LIGHT.len()] }
}

/// Series label text color for index `i` (>= 4.5:1 on panels and cards).
pub fn series_text(i: usize, dark: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(118, 178, 246),
        Color32::from_rgb(245, 148, 96),
        Color32::from_rgb(120, 210, 124),
        Color32::from_rgb(228, 134, 224),
        Color32::from_rgb(236, 204, 84),
        Color32::from_rgb(96, 212, 212),
        Color32::from_rgb(244, 122, 130),
        Color32::from_rgb(180, 174, 248),
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(22, 86, 168),
        Color32::from_rgb(166, 62, 16),
        Color32::from_rgb(20, 112, 44),
        Color32::from_rgb(130, 34, 134),
        Color32::from_rgb(126, 90, 0),
        Color32::from_rgb(12, 108, 118),
        Color32::from_rgb(164, 28, 40),
        Color32::from_rgb(76, 62, 156),
    ];
    if dark { DARK[i % DARK.len()] } else { LIGHT[i % LIGHT.len()] }
}

// ------------------------------------------------------------------ visuals & setup

fn visuals(dark: bool) -> Visuals {
    let mut v = if dark { Visuals::dark() } else { Visuals::light() };
    if dark {
        // Pure neutral greys (R == G == B); body text ~10.8:1, weak text >= 4.8:1 on panels & cards.
        v.panel_fill = Color32::from_gray(27);
        v.window_fill = Color32::from_gray(27);
        v.extreme_bg_color = Color32::from_gray(15);
        v.faint_bg_color = Color32::from_gray(32);
        v.code_bg_color = Color32::from_gray(44);

        v.widgets.noninteractive.bg_fill = Color32::from_gray(27);
        v.widgets.noninteractive.weak_bg_fill = Color32::from_gray(27);
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(205);
        v.widgets.noninteractive.bg_stroke.color = Color32::from_gray(56);

        v.widgets.inactive.bg_fill = Color32::from_gray(44);
        v.widgets.inactive.weak_bg_fill = Color32::from_gray(44);
        v.widgets.inactive.fg_stroke.color = Color32::from_gray(195);

        v.widgets.hovered.bg_fill = Color32::from_gray(62);
        v.widgets.hovered.weak_bg_fill = Color32::from_gray(62);
        v.widgets.hovered.fg_stroke.color = Color32::from_gray(235);

        v.widgets.active.bg_fill = Color32::from_gray(74);
        v.widgets.active.weak_bg_fill = Color32::from_gray(74);
        v.widgets.active.fg_stroke.color = Color32::from_gray(250);

        v.widgets.open.bg_fill = Color32::from_gray(40);
        v.widgets.open.weak_bg_fill = Color32::from_gray(40);
        v.widgets.open.fg_stroke.color = Color32::from_gray(220);

        v.weak_text_color = Some(Color32::from_gray(148));
        v.selection.bg_fill = Color32::from_rgb(38, 96, 175);
        v.selection.stroke.color = Color32::from_gray(240);
    } else {
        // Pure neutral greys (R == G == B); body text ~14:1, weak text >= 5.1:1 on panels & cards.
        v.panel_fill = Color32::from_gray(242);
        v.window_fill = Color32::from_gray(242);
        v.extreme_bg_color = Color32::from_gray(255);
        v.faint_bg_color = Color32::from_gray(236);
        v.code_bg_color = Color32::from_gray(230);

        v.widgets.noninteractive.bg_fill = Color32::from_gray(242);
        v.widgets.noninteractive.weak_bg_fill = Color32::from_gray(242);
        v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(35);
        v.widgets.noninteractive.bg_stroke.color = Color32::from_gray(208);

        v.widgets.inactive.bg_fill = Color32::from_gray(228);
        v.widgets.inactive.weak_bg_fill = Color32::from_gray(228);
        v.widgets.inactive.fg_stroke.color = Color32::from_gray(35);

        v.widgets.hovered.bg_fill = Color32::from_gray(216);
        v.widgets.hovered.weak_bg_fill = Color32::from_gray(216);
        v.widgets.hovered.fg_stroke.color = Color32::from_gray(20);

        v.widgets.active.bg_fill = Color32::from_gray(204);
        v.widgets.active.weak_bg_fill = Color32::from_gray(204);
        v.widgets.active.fg_stroke.color = Color32::from_gray(15);

        v.widgets.open.bg_fill = Color32::from_gray(224);
        v.widgets.open.weak_bg_fill = Color32::from_gray(224);
        v.widgets.open.fg_stroke.color = Color32::from_gray(25);

        v.weak_text_color = Some(Color32::from_gray(95));
        v.selection.bg_fill = Color32::from_rgb(200, 224, 252);
        v.selection.stroke.color = Color32::from_rgb(20, 60, 125);
    }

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
            s.interaction.tooltip_delay = 0.15;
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
    egui::ComboBox::from_id_salt("web_theme_picker")
        .selected_text(label)
        .width(104.0)
        .show_ui(ui, |ui| {
            for (pref, text) in [
                (ThemePreference::System, "System"),
                (ThemePreference::Light, "Light"),
                (ThemePreference::Dark, "Dark"),
            ] {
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
