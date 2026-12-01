//! Light and dark styles of the application, and the status colors that go with them.
//!
//! Both theme slots of the egui context are configured once at start-up; the active one follows the
//! system appearance unless the person picks Light or Dark in the settings menu. Text colors are
//! chosen for at least 4.5:1 contrast on the panel and title bar fills (WCAG AA), and the smallest
//! text style is 11 pt (egui's default of 9 pt is below the 10 pt desktop minimum).

use eframe::egui::{self, Color32, FontId, TextStyle, Theme, Visuals};

/// Fill of the title bar (tabs, menus and run controls).
pub fn bar_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(19) } else { Color32::from_gray(220) }
}

/// Error text and icons: 5.7:1 (dark) / 5.1:1 (light) on the title bar.
pub fn error(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 100, 80) } else { Color32::from_rgb(175, 30, 25) }
}

/// Warning text and icons: 9.0:1 (dark) / 4.8:1 (light) on the title bar.
pub fn warn(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(230, 170, 70) } else { Color32::from_rgb(135, 80, 0) }
}

/// Unsaved-changes marker (non-text, needs 3:1): 9.2:1 (dark) / 3.9:1 (light) on the title bar.
pub fn unsaved(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 170, 60) } else { Color32::from_rgb(160, 90, 0) }
}

/// Fill of the home page's navigation sidebar (a slightly blue tint of the title bar).
pub fn sidebar_fill(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(22, 28, 40) } else { Color32::from_rgb(226, 231, 240) }
}

/// Fill of cards and tables on the home page, and when hovered.
pub fn card_fill(dark: bool, hovered: bool) -> Color32 {
    match (dark, hovered) {
        (true, false) => Color32::from_gray(33),
        (true, true) => Color32::from_gray(40),
        (false, false) => Color32::from_gray(253),
        (false, true) => Color32::WHITE,
    }
}

/// Outline of cards and tables on the home page.
pub fn card_stroke(dark: bool) -> Color32 {
    if dark { Color32::from_gray(52) } else { Color32::from_gray(212) }
}

/// Accent of selected / primary items on the home page (non-text: 3:1 on the panel fill).
pub fn accent(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(80, 145, 235) } else { Color32::from_rgb(35, 100, 200) }
}

fn visuals(dark: bool) -> Visuals {
    let mut v = if dark { Visuals::dark() } else { Visuals::light() };
    // body text 8.8:1 / 13:1, weak text 4.8:1 / 5.9:1 on the panel fill (egui's defaults give weak
    // text 2.7:1 / 2.9:1)
    let (text, weak) = if dark { (185, 135) } else { (45, 96) };
    v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(text);
    v.weak_text_color = Some(Color32::from_gray(weak));
    v
}

/// Configures the dark and light styles; call once when the app starts.
pub fn install(ctx: &egui::Context) {
    for theme in [Theme::Dark, Theme::Light] {
        ctx.set_visuals_of(theme, visuals(theme == Theme::Dark));
        ctx.style_mut_of(theme, |s| {
            s.text_styles.insert(TextStyle::Small, FontId::proportional(11.0));
            // tooltips (the info buttons next to inputs) appear after 0.15 s instead of egui's 0.5 s
            s.interaction.tooltip_delay = 0.15;
        });
    }
}

/// Theme picker for the settings menu: System (default), Light or Dark.
pub fn picker(ui: &mut egui::Ui) {
    let current = ui.ctx().options(|o| o.theme_preference);
    for (pref, label) in [(egui::ThemePreference::System, "System"), (egui::ThemePreference::Light, "Light"), (egui::ThemePreference::Dark, "Dark")] {
        if ui.selectable_label(current == pref, label).clicked() {
            ui.ctx().set_theme(pref);
        }
    }
}
