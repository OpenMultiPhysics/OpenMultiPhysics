//! Desktop-parity light and dark theme, WCAG AA status colors, series palette,
//! and scientific number formatting for `omp-web`, re-exported from `omp-ui`.

pub use omp_ui::num::{fmt_sci, fmt_tick, fmt2, log_tick, parse_sci};
pub use omp_ui::theme::{accent, card_fill, card_stroke, error, info, series_line, series_text, success, warn};

use eframe::egui::{self, FontData, FontDefinitions, FontFamily};

/// The shared theme and the typefaces of the desktop application.
pub fn install(ctx: &egui::Context) {
    install_fonts(ctx);
    omp_ui::theme::install(ctx);
}

/// Puts Ubuntu and IBM Plex Mono in front of the egui fallback fonts.
fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    for (family, name, bytes) in [
        (
            FontFamily::Proportional,
            "ubuntu_regular",
            include_bytes!("../../omp/assets/fonts/Ubuntu-Regular.ttf").as_slice(),
        ),
        (
            FontFamily::Monospace,
            "plex_mono",
            include_bytes!("../../omp/assets/fonts/IBMPlexMono-Regular.ttf").as_slice(),
        ),
    ] {
        fonts.font_data.insert(name.into(), FontData::from_static(bytes).into());
        fonts.families.entry(family).or_default().insert(0, name.into());
    }
    ctx.set_fonts(fonts);
}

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
