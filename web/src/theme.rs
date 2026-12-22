//! Desktop-parity light and dark theme, WCAG AA status colors, series palette,
//! and scientific number formatting for `omp-web`, re-exported from `omp-ui`.

pub use omp_ui::num::{fmt_sci, fmt_tick, fmt2, log_tick, parse_sci};
pub use omp_ui::theme::{
    accent, bar_fill, card_fill, card_stroke, error, info, install, page_fill, panel_alt_fill, panel_fill,
    series_line, series_text, solid_accent_bg, success, warn, well_fill,
};

/// Compact Light / Dark / System theme picker for the top bar.
pub fn picker(ui: &mut eframe::egui::Ui) {
    omp_ui::theme::picker_combo(ui, "web_theme_picker");
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp_ui::theme::{contrast_ratio, visuals};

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
                    let cr = contrast_ratio(fg, bg);
                    assert!(cr >= 4.5, "web {name} dark={dark} contrast {cr:.2} < 4.5");
                }
            }
            for i in 0..8 {
                let cr_line = contrast_ratio(series_line(i, dark), v.extreme_bg_color);
                assert!(cr_line >= 3.0, "web series_line({i}, dark={dark}) contrast {cr_line:.2} < 3.0");
                let cr_txt = contrast_ratio(series_text(i, dark), v.panel_fill);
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
