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

/// Fill of the home page's navigation sidebar (a neutral grey in dark mode, a slightly blue tint of the title bar in light mode).
pub fn sidebar_fill(dark: bool) -> Color32 {
    if dark { Color32::from_gray(24) } else { Color32::from_rgb(226, 231, 240) }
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

/// Informational / status text color (geometry editor status bar, hints).
pub fn info(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(160, 200, 250) } else { Color32::from_rgb(30, 85, 170) }
}

/// Positive / success / "+ Add" color.
pub fn success(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 210, 120) } else { Color32::from_rgb(25, 130, 55) }
}

/// Subassembly accent color.
pub fn subassembly(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(165, 125, 230) } else { Color32::from_rgb(120, 75, 185) }
}

/// Spatial dimension badge label (`"1D"`, `"2D"`, `"3D"`) and theme-aware color.
pub fn dim_badge(dim: omp::geom::GeomDim, dark: bool) -> (&'static str, Color32) {
    match (dim, dark) {
        (omp::geom::GeomDim::D1, true) => ("1D", Color32::from_rgb(95, 175, 240)),
        (omp::geom::GeomDim::D1, false) => ("1D", Color32::from_rgb(25, 105, 195)),
        (omp::geom::GeomDim::D2, true) => ("2D", Color32::from_rgb(100, 200, 140)),
        (omp::geom::GeomDim::D2, false) => ("2D", Color32::from_rgb(25, 130, 65)),
        (omp::geom::GeomDim::D3, true) => ("3D", Color32::from_rgb(230, 165, 85)),
        (omp::geom::GeomDim::D3, false) => ("3D", Color32::from_rgb(170, 95, 10)),
    }
}

/// Geometry preview base colors (1D curve, 2D open curve, 3D shaded solid).
pub fn geom_line_preview(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 175, 240) } else { Color32::from_rgb(25, 105, 195) }
}

pub fn geom_open_curve(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(235, 150, 40) } else { Color32::from_rgb(185, 100, 0) }
}

pub fn geom_solid_preview(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(165, 178, 196) } else { Color32::from_rgb(148, 162, 182) }
}

/// Interface node / selector highlight colors.
pub fn iface_active(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(255, 215, 70) } else { Color32::from_rgb(215, 130, 0) }
}

pub fn iface_palette(index: usize, dark: bool) -> Color32 {
    const DARK_PALETTE: [Color32; 6] = [
        Color32::from_rgb(255, 120, 80),
        Color32::from_rgb(90, 220, 120),
        Color32::from_rgb(110, 160, 255),
        Color32::from_rgb(240, 210, 70),
        Color32::from_rgb(220, 110, 220),
        Color32::from_rgb(80, 220, 220),
    ];
    const LIGHT_PALETTE: [Color32; 6] = [
        Color32::from_rgb(205, 70, 35),
        Color32::from_rgb(25, 145, 65),
        Color32::from_rgb(35, 100, 210),
        Color32::from_rgb(175, 125, 0),
        Color32::from_rgb(155, 45, 165),
        Color32::from_rgb(15, 145, 155),
    ];
    if dark {
        DARK_PALETTE[index % DARK_PALETTE.len()]
    } else {
        LIGHT_PALETTE[index % LIGHT_PALETTE.len()]
    }
}

/// Box-select overlay fill and stroke.
pub fn sel_box_fill() -> Color32 {
    Color32::from_rgba_unmultiplied(90, 165, 255, 45)
}

pub fn sel_box_stroke() -> Color32 {
    Color32::from_rgb(90, 165, 255)
}

/// Step 1 selector gizmo colors (Plane, Box, Sphere, Nearest/Tangent).
pub fn gizmo_plane(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(90, 200, 255) } else { Color32::from_rgb(20, 120, 205) }
}

pub fn gizmo_box(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(110, 225, 145) } else { Color32::from_rgb(25, 140, 70) }
}

pub fn gizmo_sphere(dark: bool) -> Color32 {
    if dark { Color32::from_rgb(225, 140, 240) } else { Color32::from_rgb(150, 45, 175) }
}

/// Model Tree selection and accent colors.
pub fn tree_sel_bg() -> Color32 {
    Color32::from_rgb(38, 128, 235)
}

pub fn tree_accent() -> Color32 {
    Color32::from_rgb(56, 152, 255)
}

fn visuals(dark: bool) -> Visuals {
    let mut v = if dark { Visuals::dark() } else { Visuals::light() };
    // body text 8.8:1 / 13:1, weak text 4.8:1 / 5.9:1 on the panel fill (egui's defaults give weak
    // text 2.7:1 / 2.9:1)
    let (text, weak) = if dark { (185, 135) } else { (45, 96) };
    v.widgets.noninteractive.fg_stroke.color = Color32::from_gray(text);
    v.weak_text_color = Some(Color32::from_gray(weak));
    if dark {
        // neutral greys (R = G = B) for every background, no blue hue
        v.panel_fill = Color32::from_gray(27);
        v.window_fill = Color32::from_gray(27);
        v.extreme_bg_color = Color32::from_gray(15);
        v.faint_bg_color = Color32::from_gray(32);
        v.code_bg_color = Color32::from_gray(48);
        v.widgets.noninteractive.bg_fill = Color32::from_gray(27);
        v.widgets.noninteractive.weak_bg_fill = Color32::from_gray(27);
        v.widgets.inactive.bg_fill = Color32::from_gray(48);
        v.widgets.inactive.weak_bg_fill = Color32::from_gray(48);
        v.widgets.hovered.bg_fill = Color32::from_gray(66);
        v.widgets.hovered.weak_bg_fill = Color32::from_gray(66);
        v.widgets.active.bg_fill = Color32::from_gray(75);
        v.widgets.active.weak_bg_fill = Color32::from_gray(75);
        v.widgets.open.bg_fill = Color32::from_gray(40);
        v.widgets.open.weak_bg_fill = Color32::from_gray(40);
    }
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
